#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Phase 5 M5 bounded runtime scheduler / BO contract suite.

The suite compiles a freestanding C99 probe under
``build/refactor/P5/TEST_SCHEDULER/`` against the real ``driver/common/``
scheduler/BO sources and the ``mock://`` backend (plus a thin CSR-holding
wrapper for deterministic async/in-flight/deferred scenarios), then executes
each scheduler contract case in its own subprocess.

Covered at the scheduler/BO API level:
  * Direct CommandRing FIFO ordering, per-job fences, BO binding SET_BASE
    emission, truthful scheduler/device stats and stats reset;
  * Deferred priority admission ``HIGH > NORMAL > LOW`` with equal-priority
    FIFO by job_id, bounded aging/anti-starvation, and saturation threshold;
  * Queue / deferred-descriptor / job-slot / BO metadata pool capacity
    backpressure with deterministic error codes and rollback (no partial
    ring/job/deferred/pin state or fence mutation);
  * Core placement: explicit ``preferred_core``, ``CORE_ANY`` load-balanced
    multi-core selection with deterministic round-robin tie break,
    required-feature filtering, and ``max_inflight_dma_cores`` caps;
  * On-chip BO allocation per core/ownership/capacity/pin/reset behavior at the
    BO API; scheduler ``(space 7, ONCHIP BO)`` binding with owner-core/generation
    validation, pinning, affinity coercion/rejection, and deterministic
    rejection of raw-address space-7 bindings and ONCHIP BOs in spaces ``0..6``
    (end-to-end per-core reservation/affinity coverage lives in
    ``test_onchip_reservation.py`` and ``test_model_residency.py``);
  * Deferred cancellation (queued only) vs ring-committed/streaming BUSY,
    timeout retaining pending job/fence/pins followed by completion, explicit
    core reset propagation to co-resident jobs/pins/deferred queue, watchdog
    timeout reset isolation/telemetry, and hardware fault propagation/error
    mapping (DMA/CFG/TIMEOUT);
  * Fence outcome retention for cancelled/faulted jobs across unrelated slot
    activity until observed, deterministic ``JOB_NOT_FOUND`` for stale/unknown
    handles after forced slot reuse, preserved BO pin/free semantics, and
    forward slot allocation progress under bounded static pools;
  * ``max_inflight_dma_cores`` cap enforcement for explicit ``preferred_core``
    activation and active-incompatible-core scenarios with deterministic
    ``LITENPU_ERR_BUSY`` backpressure and no partial state mutation;
  * Static bounded pool configuration (device/BO/job-slot/ring pools) compile
    check under ``LITENPU_PROFILE_BAREMETAL=1`` + ``LITENPU_SCHED_PIN_SETS=2``
    and runtime pool-exhaustion rollback.

Explicit coverage gaps / non-claims (not silently skipped):
  * ``LITENPU_ERR_JOB_QUEUE_FULL`` does not exist in the driver; the implemented
    deterministic queue-full code is ``LITENPU_ERR_JOB_TABLE_FULL`` and deferred
    descriptor/BO metadata exhaustion is ``LITENPU_ERR_POOL_EXHAUSTED``.  Tests
    assert the implemented codes.
  * Scheduler ONCHIP binding accepts only an owned ``SPACE_ONCHIP`` BO in
    space ``7`` (capturing its generation); raw-address space-7 bindings and
    ONCHIP BOs in spaces ``0..6`` are rejected deterministically.  Submit-time
    validation enforces BO liveness/generation, owner-core range affinity, and
    forces/checks the ONCHIP owner core.  Model/context-level per-core
    reservation and workspace affinity selection are covered by
    ``test_onchip_reservation.py`` / ``test_model_residency.py`` and are not
    synthesized in this suite.
  * Multi-context/session execution, context batch-flag mapping/rejection
    (``SPREAD``/``GROUP_WAIT``), and kernel/user scheduler consistency require
    the context/kernel layers (owned by ``test_context_concurrency.py`` /
    kernel tests) and are not synthesised here.  Fairness/ownership at this
    layer is exercised with multiple scheduler jobs and distinct BO pin sets.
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

_WORK_DIR = Path(get_build_dir("refactor", "P5", "TEST_SCHEDULER"))
_PROBE_SRC = _WORK_DIR / "scheduler_probe.c"
_STATIC_CFG_SRC = _WORK_DIR / "static_cfg_check.c"
_PROBE_BIN: Path | None = None
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DRIVER_DIR = _REPO_ROOT / "driver"
_SOURCES_MK = _DRIVER_DIR / "sources.mk"


def _manifest_sources(var_name: str) -> list[Path]:
    """Resolve explicit make variables from canonical ``driver/sources.mk``.

    Using the canonical source manifest keeps this probe aligned with scheduler source splits
    (for example ``litenpu_scheduler_wait.c``) without duplicating hardcoded C source lists.
    """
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
            path = _REPO_ROOT / path
        if path in sources:
            continue
        if not path.is_file():
            raise AssertionError(f"{_SOURCES_MK} source does not exist: {path}")
        sources.append(path)
    return sources


def _require_manifest_source(sources: list[Path], filename: str) -> None:
    if not any(path.name == filename for path in sources):
        raise AssertionError(f"canonical driver/sources.mk missing required source {filename}")


_SHARED_SOURCES = _manifest_sources("LITENPU_DRIVER_KERNEL_SHARED_SRCS")
_SHARED_SOURCES.append(Path(get_driver_common_dir()) / "litenpu_pool.c")
_MOCK_BACKEND_SOURCES = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
_require_manifest_source(_SHARED_SOURCES, "litenpu_bo.c")
_require_manifest_source(_SHARED_SOURCES, "litenpu_scheduler.c")
_require_manifest_source(_SHARED_SOURCES, "litenpu_scheduler_wait.c")
_require_manifest_source(_MOCK_BACKEND_SOURCES, "backend_mock.c")
_require_manifest_source(_MOCK_BACKEND_SOURCES, "mock_tile_exec.c")


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc")
        if not gcc:
            raise AssertionError("host gcc is required for scheduler probe (no silent skip)")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def _compile_flags() -> list[str]:
    return [
        "-O1",
        "-g",
        "-fno-omit-frame-pointer",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{get_driver_include_dir()}",
        f"-I{get_driver_internal_include_dir()}",
        f"-I{get_driver_common_dir()}",
        f"-I{get_driver_backends_dir()}",
    ]


def _run_compile_jobs(
    cc: list[str],
    jobs: list[tuple[Path, Path, list[str]]],
) -> list[tuple[Path, subprocess.CompletedProcess[str]]]:
    def _one(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        src, obj, flags = job
        obj.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [*cc, *flags, "-c", str(src), "-o", str(obj)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return obj, proc

    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        return list(pool.map(_one, jobs))


def _compile_main_probe() -> Path:
    global _PROBE_BIN
    if _PROBE_BIN is not None and _PROBE_BIN.exists():
        return _PROBE_BIN
    cc = _find_cc()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _PROBE_SRC.write_text(_PROBE_C, encoding="utf-8")

    inc_common = _compile_flags()
    strict_c99 = [*inc_common, "-std=c99", "-fsanitize=address,undefined", "-pthread"]
    gnu_backend = [
        *inc_common,
        "-std=gnu99",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-fsanitize=address,undefined",
        "-pthread",
    ]
    obj_dir = _WORK_DIR / "objs"
    jobs = [(_PROBE_SRC, obj_dir / "probe.o", strict_c99)]
    for src in _SHARED_SOURCES:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", strict_c99))
    for src in _MOCK_BACKEND_SOURCES:
        jobs.append((src, obj_dir / f"backend_{src.stem}.o", gnu_backend))

    last_error = ""
    for attempt in range(2):
        results = _run_compile_jobs(cc, jobs)
        failures = [
            f"compile failed for {obj.name}:\n{proc.stdout}{proc.stderr}"
            for obj, proc in results
            if proc.returncode != 0
        ]
        if not failures:
            probe_bin = _WORK_DIR / "scheduler_probe"
            link = [
                *cc,
                "-fsanitize=address,undefined",
                "-pthread",
                *[str(obj) for obj, _ in results],
                "-lm",
                "-o",
                str(probe_bin),
            ]
            proc = subprocess.run(link, capture_output=True, text=True, timeout=120, check=False)
            if proc.returncode == 0:
                _PROBE_BIN = probe_bin
                return probe_bin
            last_error = f"probe link failed:\n{proc.stdout}{proc.stderr}"
        else:
            last_error = "\n".join(failures)
        # Other work packages may be editing shared driver files concurrently:
        # retry the compile once before reporting a failure.
        if attempt == 0:
            continue
    raise AssertionError(last_error)


def _compile_static_config_check() -> None:
    cc = _find_cc()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _STATIC_CFG_SRC.write_text(_STATIC_CFG_C, encoding="utf-8")
    flags = [
        *_compile_flags(),
        "-std=c99",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        "-DLITENPU_SCHED_PIN_SETS=2",
    ]
    obj_dir = _WORK_DIR / "baremetal_check"
    jobs = [(_STATIC_CFG_SRC, obj_dir / "static_cfg_check.o", flags)]
    for src in _SHARED_SOURCES:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", flags))
    results = _run_compile_jobs(cc, jobs)
    failures = [
        f"baremetal static config compile failed for {obj.name}:\n{proc.stdout}{proc.stderr}"
        for obj, proc in results
        if proc.returncode != 0
    ]
    if failures:
        raise AssertionError("\n".join(failures))


def _run_probe_case(name: str) -> str:
    probe_bin = _compile_main_probe()
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    run = subprocess.run(
        [str(probe_bin), name],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if run.returncode != 0:
        raise AssertionError(
            f"scheduler probe case {name!r} failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        )
    if f"PASS {name}" not in run.stdout:
        raise AssertionError(
            f"scheduler probe case {name!r} missing PASS marker:\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        )
    return run.stdout


_STATIC_CFG_C = r"""
#include "litenpu_internal.h"

#define PROBE_STATIC_POOL_BUDGET_BYTES 16384u

LITENPU_STATIC_ASSERT(sizeof(litenpu_sched_job_slot_t) == 48u, probe_slot_48);
LITENPU_STATIC_ASSERT(sizeof(litenpu_hw_tile_desc_t) == 64u, probe_desc_64);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_MAX_DEVICES == 1u, probe_bm_devices);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_BO_SLOTS == 64u, probe_bm_bo_slots);
LITENPU_STATIC_ASSERT(LITENPU_DEFAULT_JOB_SLOTS == 32u, probe_bm_job_slots);
LITENPU_STATIC_ASSERT(LITENPU_DEFERRED_QUEUE_CAP == 4u, probe_bm_def_queue);
LITENPU_STATIC_ASSERT(LITENPU_DEFERRED_DESC_CAP == 0u, probe_bm_def_desc);
LITENPU_STATIC_ASSERT(LITENPU_SCHED_PIN_SETS == 2u, probe_bm_pin_sets);
LITENPU_STATIC_ASSERT(
    sizeof(struct litenpu_device) +
        (size_t)LITENPU_DEFAULT_BO_SLOTS * sizeof(litenpu_bo_t) +
        (size_t)LITENPU_DEFAULT_JOB_SLOTS * sizeof(litenpu_sched_job_slot_t) <=
        PROBE_STATIC_POOL_BUDGET_BYTES,
    probe_bm_static_budget
);

static uint64_t g_probe_dev_storage[(sizeof(struct litenpu_device) + 7u) / 8u + 2u];
static litenpu_bo_t g_probe_bo_slots[LITENPU_DEFAULT_BO_SLOTS];
static litenpu_sched_job_slot_t g_probe_job_slots[LITENPU_DEFAULT_JOB_SLOTS];
static litenpu_hw_tile_desc_t g_probe_ring[1u << LITENPU_CMDQ_MIN_RING_ORDER]
    __attribute__((aligned(LITENPU_ALIGN_BYTES)));

int litenpu_probe_static_cfg_check(void)
{
    litenpu_device_cfg_t cfg;
    litenpu_device_cfg_init_default(&cfg);
    cfg.pools.device_storage = (void *)g_probe_dev_storage;
    cfg.pools.device_storage_bytes = sizeof(g_probe_dev_storage);
    cfg.pools.bo_slots = g_probe_bo_slots;
    cfg.pools.bo_slot_cap = LITENPU_DEFAULT_BO_SLOTS;
    cfg.pools.job_slots = g_probe_job_slots;
    cfg.pools.job_slot_cap = LITENPU_DEFAULT_JOB_SLOTS;
    cfg.pools.cmdq_ring_host[0] = g_probe_ring;
    cfg.pools.cmdq_ring_dev_addrs[0] = 0x30000000ULL;
    cfg.pools.cmdq_ring_order = (uint8_t)LITENPU_CMDQ_MIN_RING_ORDER;
    return (cfg.pools.device_storage != NULL && cfg.pools.bo_slot_cap != 0u) ? 0 : 1;
}
"""

_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_types.h"
#include "litenpu_driver.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_scheduler.h"
#include "litenpu_internal.h"

LITENPU_STATIC_ASSERT(sizeof(litenpu_sched_job_slot_t) == 48u, probe_slot_48);
LITENPU_STATIC_ASSERT(sizeof(litenpu_hw_tile_desc_t) == 64u, probe_desc_64);

/* Named Probe Constants (avoid raw magic values in test cases) -------------------------------- */

#define PROBE_CORES_ONE                     1u
#define PROBE_CORES_TWO                     2u
#define PROBE_CORES_THREE                   3u
#define PROBE_RING_ORDER_PROBE              5u
#define PROBE_RING_SIZE_PROBE               (1u << PROBE_RING_ORDER_PROBE)
#define PROBE_RING_USABLE_PROBE             (PROBE_RING_SIZE_PROBE - 1u)
#define PROBE_MOCK_URI_FMT                  "mock://?cores=%u&features=0x%x&onchip_kb=%u"
#define PROBE_URI_BUF_BYTES                 128u
#define PROBE_ONCHIP_KB                     64u
#define PROBE_ONCHIP_BYTES                  ((uint64_t)PROBE_ONCHIP_KB * 1024ULL)
#define PROBE_ONCHIP_HALF_BYTES             (PROBE_ONCHIP_BYTES / 2ULL)
#define PROBE_BO_BYTES                      4096u
#define PROBE_FAKE_TIME_STEP_US             1000ULL
#define PROBE_FAKE_PERF_STEP                10u
#define PROBE_WAIT_SHORT_MS                 5u
#define PROBE_WAIT_LONG_MS                  50u
#define PROBE_WATCHDOG_STALL_MS             3u
#define PROBE_WATCHDOG_TIMEOUT_MS           15u
#define PROBE_FEAT_UNSUPPORTED_BIT          (1u << 31)
#define PROBE_FAULT_TRIGGER_AFTER_TWO_DESCS 2u
#define PROBE_FAULT_TRIGGER_ZERO_DESCS      0u
#define PROBE_BOUND_DESCS_PER_JOB           2u
#define PROBE_DIRECT_FIFO_JOBS              3u
#define PROBE_MAX_DEFERRED_TEST_CAP         64u
#define PROBE_UNKNOWN_JOB_ID_OFFSET         1000ULL
#define PROBE_INVALID_PRIORITY              7u
#define PROBE_INVALID_BINDING_VALID_MASK    0x80u
#define PROBE_INVALID_RELOC_DESC_INDEX      5u
#define PROBE_INVALID_PREFERRED_CORE_OFFSET 1u
#define PROBE_STATIC_BO_SLOTS               8u
#define PROBE_STATIC_JOB_SLOTS              4u
#define PROBE_STATIC_DEVICE_PAD_WORDS       2u
#define PROBE_STATIC_RING_DMA_BASE          0x30000000ULL
#define PROBE_TOO_SMALL_STORAGE_BYTES       8u
#define PROBE_PRIORITY_JOB_COUNT            6u
#define PROBE_RETENTION_POOL_SLOTS          (PROBE_RING_USABLE_PROBE + 1u)
#define PROBE_FAULT_RETENTION_SLOTS         2u
#define PROBE_PROGRESS_POOL_SLOTS           2u
#define PROBE_PROGRESS_JOBS                 10u

/* Synthetic Marker Values --------------------------------------------------------------------- */

#define PROBE_MARKER_FILLER_BASE            1u
#define PROBE_MARKER_FIFO_0                 11u
#define PROBE_MARKER_FIFO_1                 12u
#define PROBE_MARKER_FIFO_2                 13u
#define PROBE_MARKER_BINDING                21u
#define PROBE_MARKER_PRIO_LOW_0             201u
#define PROBE_MARKER_PRIO_NORMAL_0          202u
#define PROBE_MARKER_PRIO_HIGH_0            203u
#define PROBE_MARKER_PRIO_NORMAL_1          204u
#define PROBE_MARKER_PRIO_HIGH_1            205u
#define PROBE_MARKER_PRIO_LOW_1             206u
#define PROBE_MARKER_AGING_LOW              301u
#define PROBE_MARKER_AGING_HIGH_0           302u
#define PROBE_AGING_HIGH_COUNT              (LITENPU_SCHED_DEFERRED_AGING_THRESHOLD + 2u)
#define PROBE_AGING_TOTAL_JOBS              (PROBE_AGING_HIGH_COUNT + 1u)
#define PROBE_MARKER_QUEUE_FILL_BASE        600u
#define PROBE_MARKER_QUEUE_EXTRA            700u
#define PROBE_MARKER_QUEUE_REPLACE          701u
#define PROBE_MARKER_DESC_OVERFLOW          710u
#define PROBE_MARKER_PLACEMENT_BASE         400u
#define PROBE_MARKER_FEATURE_BASE           420u
#define PROBE_MARKER_INFLIGHT_BASE          440u
#define PROBE_MARKER_CANCEL_0               501u
#define PROBE_MARKER_CANCEL_1               502u
#define PROBE_MARKER_CANCEL_2               503u
#define PROBE_MARKER_CANCEL_DIRECT          504u
#define PROBE_MARKER_STREAM_BASE            520u
#define PROBE_STREAM_DESC_COUNT             (PROBE_RING_USABLE_PROBE + 9u)
#define PROBE_MARKER_TIMEOUT                540u
#define PROBE_MARKER_WATCHDOG_0             560u
#define PROBE_MARKER_WATCHDOG_1             561u
#define PROBE_MARKER_WATCHDOG_2             562u
#define PROBE_MARKER_RESET_BASE             580u
#define PROBE_MARKER_DEFERRED_RESET         590u
#define PROBE_MARKER_FAULT_BASE             800u
#define PROBE_MARKER_STATIC_JOB_BASE        900u
#define PROBE_MARKER_STATIC_FAIL            910u
#define PROBE_MARKER_VALIDATION_BASE        1000u
#define PROBE_MARKER_RETENTION_BASE         1100u
#define PROBE_MARKER_CAP_EDGE_BASE          1200u

/* Global Static Pools for Runtime Static-Pool Case --------------------------------------------- */

static uint64_t g_probe_dev_storage[
    (sizeof(struct litenpu_device) + sizeof(uint64_t) - 1u) / sizeof(uint64_t) +
    PROBE_STATIC_DEVICE_PAD_WORDS
];
static litenpu_bo_t g_probe_bo_slots[PROBE_STATIC_BO_SLOTS];
static litenpu_sched_job_slot_t g_probe_job_slots[PROBE_STATIC_JOB_SLOTS];
static litenpu_hw_tile_desc_t g_probe_ring[PROBE_RING_SIZE_PROBE]
    __attribute__((aligned(LITENPU_ALIGN_BYTES)));

static const char *g_current_test = "init";

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s line %d: %s\n", g_current_test, __LINE__, (msg)); \
            return 1; \
        } \
    } while (0)

#define CHECK_EQ_U32(actual, expected, msg) \
    do { \
        uint32_t _a = (uint32_t)(actual); \
        uint32_t _e = (uint32_t)(expected); \
        if (_a != _e) { \
            fprintf(stderr, "FAIL %s line %d: %s (got %u expected %u)\n", \
                    g_current_test, __LINE__, (msg), (unsigned)_a, (unsigned)_e); \
            return 1; \
        } \
    } while (0)

#define CHECK_EQ_I32(actual, expected, msg) \
    do { \
        int32_t _a = (int32_t)(actual); \
        int32_t _e = (int32_t)(expected); \
        if (_a != _e) { \
            fprintf(stderr, "FAIL %s line %d: %s (got %d expected %d)\n", \
                    g_current_test, __LINE__, (msg), (int)_a, (int)_e); \
            return 1; \
        } \
    } while (0)

#define CHECK_EQ_U64(actual, expected, msg) \
    do { \
        uint64_t _a = (uint64_t)(actual); \
        uint64_t _e = (uint64_t)(expected); \
        if (_a != _e) { \
            fprintf(stderr, "FAIL %s line %d: %s (got %llu expected %llu)\n", \
                    g_current_test, __LINE__, (msg), \
                    (unsigned long long)_a, (unsigned long long)_e); \
            return 1; \
        } \
    } while (0)

/* Descriptor / Fence / Accounting Helper Functions -------------------------------------------- */

static uint8_t probe_desc_opcode(const litenpu_hw_tile_desc_t *d)
{
    return (uint8_t)((d->addr_space_cfg >> LITENPU_W15_DESC_OPCODE_SHIFT) &
                     LITENPU_W15_DESC_OPCODE_MASK);
}

static uint8_t probe_desc_space(const litenpu_hw_tile_desc_t *d)
{
    return (uint8_t)((d->addr_space_cfg >> LITENPU_W15_OP_SPACE_ID_SHIFT) &
                     LITENPU_W15_SPACE_MASK);
}

static void probe_make_marker_nop(litenpu_hw_tile_desc_t *d, uint32_t marker)
{
    litenpu_hw_desc_make_nop_fence(d, false);
    d->in_base = marker;
}

static void probe_make_graph_single(
    litenpu_cmd_graph_t    *graph,
    litenpu_hw_tile_desc_t *desc,
    uint32_t                marker,
    uint32_t                required_features,
    uint32_t                used_space_mask,
    bool                    finalized)
{
    memset(graph, 0, sizeof(*graph));
    probe_make_marker_nop(desc, marker);
    graph->descs = desc;
    graph->num_descs = 1u;
    graph->max_descs = 1u;
    graph->required_features = required_features;
    graph->used_space_mask = used_space_mask;
    graph->finalized = finalized;
}

static bool probe_fence_all_zero(const litenpu_fence_t *f)
{
    litenpu_fence_t z;
    memset(&z, 0, sizeof(z));
    return memcmp(f, &z, sizeof(z)) == 0;
}

static uint32_t probe_count_in_use_job_slots(const litenpu_device_t *dev)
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

static uint32_t probe_count_used_pin_sets(const litenpu_device_t *dev)
{
    uint32_t i;
    uint32_t count = 0u;
    for (i = 0u; i < (uint32_t)LITENPU_SCHED_PIN_SETS; ++i) {
        if ((dev->pin_set_free_bitmap[i >> 5] & (1u << (i & 31u))) == 0u) {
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
    uint32_t  wait_irq_calls;
    uint32_t  wait_irq_last_slice_ms;
    uint32_t  wait_irq_release_mask;
    uint32_t  feature_override_valid_mask;
    uint32_t  feature_override_mask[LITENPU_MAX_CORES];
} wrap_ctx_t;

static const litenpu_backend_ops_t *g_inner_ops = NULL;

static uint32_t wrap_get_num_cores(void *bctx)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    return g_inner_ops->get_num_cores(w->inner_bctx);
}

static int wrap_get_core_topology(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    int rc = g_inner_ops->get_core_topology(w->inner_bctx, core_id, out);
    if (rc == LITENPU_OK && out != NULL && core_id < LITENPU_MAX_CORES &&
        (w->feature_override_valid_mask & (1u << core_id)) != 0u) {
        out->feature_mask = w->feature_override_mask[core_id];
    }
    return rc;
}

static uint32_t wrap_reg_read32(void *bctx, uint32_t core_id, uint32_t reg_offset)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    if (core_id < LITENPU_MAX_CORES && (w->hold_mask & (1u << core_id)) != 0u) {
        if (reg_offset == LITENPU_REG_CMDQ_RPTR) {
            return w->hold_rptr[core_id];
        }
        if (reg_offset == LITENPU_REG_CMDQ_COMPLETED_SEQ) {
            return w->hold_seq[core_id];
        }
        if (reg_offset == LITENPU_REG_PERF_CYCLES) {
            if ((w->progressing_mask & (1u << core_id)) != 0u) {
                w->fake_perf[core_id] += PROBE_FAKE_PERF_STEP;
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
    return g_inner_ops->reg_read32(w->inner_bctx, core_id, reg_offset);
}

static void wrap_reg_write32(void *bctx, uint32_t core_id, uint32_t reg_offset, uint32_t val)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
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
    g_inner_ops->reg_write32(w->inner_bctx, core_id, reg_offset, val);
}

static int wrap_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                            litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    return g_inner_ops->mem_alloc64(w->inner_bctx, size, align, dev_addr_out, host_ptr_out);
}

static void wrap_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr, uint64_t size)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    g_inner_ops->mem_free64(w->inner_bctx, dev_addr, host_ptr, size);
}

static int wrap_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr, void *host_ptr,
                           uint64_t size, uint32_t dir)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    return g_inner_ops->mem_sync64(w->inner_bctx, dev_addr, host_ptr, size, dir);
}

static void wrap_release_core(wrap_ctx_t *w, uint32_t core_id);

static int wrap_wait_irq(void *bctx, uint32_t core_mask, uint32_t *ready_mask_out,
                         uint32_t timeout_ms)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    uint32_t rel;
    uint32_t c;

    if (w == NULL || ready_mask_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    w->wait_irq_calls += 1u;
    w->wait_irq_last_slice_ms = timeout_ms;
    rel = w->wait_irq_release_mask & core_mask;
    if (rel != 0u) {
        for (c = 0u; c < LITENPU_MAX_CORES; ++c) {
            if ((rel & (1u << c)) != 0u) {
                wrap_release_core(w, c);
            }
        }
        w->wait_irq_release_mask &= ~rel;
        *ready_mask_out = rel;
        return LITENPU_OK;
    }
    *ready_mask_out = 0u;
    w->fake_now_us += (uint64_t)timeout_ms * 1000ULL;
    return LITENPU_ERR_HAL_TIMEOUT;
}

static uint64_t wrap_now_us(void *bctx)
{
    wrap_ctx_t *w = (wrap_ctx_t *)bctx;
    w->fake_now_us += PROBE_FAKE_TIME_STEP_US;
    return w->fake_now_us;
}

static const litenpu_backend_ops_t g_wrap_ops = {
    "wrap_mock",
    NULL,
    NULL,
    wrap_get_num_cores,
    wrap_get_core_topology,
    wrap_reg_read32,
    wrap_reg_write32,
    wrap_mem_alloc64,
    wrap_mem_free64,
    wrap_mem_sync64,
    wrap_wait_irq,
    wrap_now_us
};

static void wrap_hold_core(wrap_ctx_t *w, uint32_t core_id, bool progressing)
{
    uint32_t bit = 1u << core_id;
    w->hold_rptr[core_id] = g_inner_ops->reg_read32(
        w->inner_bctx, core_id, LITENPU_REG_CMDQ_RPTR);
    w->hold_seq[core_id] = g_inner_ops->reg_read32(
        w->inner_bctx, core_id, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    w->fake_perf[core_id] = g_inner_ops->reg_read32(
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

static void wrap_release_core(wrap_ctx_t *w, uint32_t core_id)
{
    uint32_t bit = 1u << core_id;
    uint32_t held = w->held_wptr[core_id];
    bool had = (w->has_held_wptr[core_id] != 0u);
    w->hold_mask &= ~bit;
    w->progressing_mask &= ~bit;
    w->has_held_wptr[core_id] = 0u;
    w->held_wptr[core_id] = 0u;
    if (had) {
        g_inner_ops->reg_write32(w->inner_bctx, core_id, LITENPU_REG_CMDQ_WPTR, held);
    }
}

static int open_wrap_device_ex(
    litenpu_device_t              **dev_out,
    wrap_ctx_t                     *w,
    void                          **inner_out,
    uint32_t                        num_cores,
    uint8_t                         ring_order,
    const litenpu_device_cfg_t     *cfg_override,
    uint32_t                        feature_override_valid_mask,
    const uint32_t                 *feature_override_masks)
{
    char uri[PROBE_URI_BUF_BYTES];
    litenpu_device_cfg_t cfg;
    int rc;

    memset(w, 0, sizeof(*w));
    *dev_out = NULL;
    *inner_out = NULL;
    if (feature_override_valid_mask != 0u && feature_override_masks != NULL) {
        uint32_t i;
        w->feature_override_valid_mask = feature_override_valid_mask;
        for (i = 0u; i < LITENPU_MAX_CORES; ++i) {
            w->feature_override_mask[i] = feature_override_masks[i];
        }
    }
    g_inner_ops = litenpu_backend_mock_ops();
    if (g_inner_ops == NULL) {
        return LITENPU_ERR_BACKEND;
    }
    (void)snprintf(
        uri,
        sizeof(uri),
        PROBE_MOCK_URI_FMT,
        (unsigned)num_cores,
        (unsigned)LITENPU_FEAT_FULL,
        (unsigned)PROBE_ONCHIP_KB
    );
    rc = g_inner_ops->open(uri, NULL, inner_out);
    if (rc != LITENPU_OK) {
        return rc;
    }
    w->inner_bctx = *inner_out;
    if (cfg_override != NULL) {
        memcpy(&cfg, cfg_override, sizeof(cfg));
    } else {
        litenpu_device_cfg_init_default(&cfg);
    }
    cfg.cmdq_ring_order = ring_order;
    rc = litenpu_open_with_backend(&g_wrap_ops, w, false, &cfg, dev_out);
    if (rc != LITENPU_OK) {
        g_inner_ops->close(*inner_out);
        *inner_out = NULL;
        *dev_out = NULL;
    }
    return rc;
}

static int open_wrap_device(
    litenpu_device_t           **dev_out,
    wrap_ctx_t                  *w,
    void                       **inner_out,
    uint32_t                     num_cores,
    uint8_t                      ring_order,
    const litenpu_device_cfg_t  *cfg_override)
{
    return open_wrap_device_ex(
        dev_out, w, inner_out, num_cores, ring_order, cfg_override, 0u, NULL);
}

static void close_wrap_device(litenpu_device_t *dev, void *inner_bctx)
{
    if (dev != NULL) {
        litenpu_close(dev);
    }
    if (inner_bctx != NULL && g_inner_ops != NULL) {
        g_inner_ops->close(inner_bctx);
    }
}

static int open_direct_mock_device(litenpu_device_t **dev_out, uint32_t num_cores)
{
    char uri[PROBE_URI_BUF_BYTES];
    (void)snprintf(
        uri,
        sizeof(uri),
        PROBE_MOCK_URI_FMT,
        (unsigned)num_cores,
        (unsigned)LITENPU_FEAT_FULL,
        (unsigned)PROBE_ONCHIP_KB
    );
    return litenpu_open_uri(uri, NULL, dev_out);
}

static int probe_fill_ring_held(
    litenpu_device_t  *dev,
    wrap_ctx_t        *w,
    uint32_t           core_id,
    litenpu_fence_t   *first_fence_out,
    uint32_t           marker_base)
{
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fence;
    uint32_t i;
    int rc;

    wrap_hold_core(w, core_id, true);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = core_id;
    for (i = 0u; i < PROBE_RING_USABLE_PROBE; ++i) {
        probe_make_marker_nop(&desc, marker_base + i);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
        CHECK(rc == LITENPU_OK, "fill ring submit failed");
        if (i == 0u && first_fence_out != NULL) {
            *first_fence_out = fence;
        }
    }
    CHECK_EQ_U32(dev->cores[core_id].sw_wptr, PROBE_RING_USABLE_PROBE, "ring filled to usable");
    return 0;
}

static int probe_drain_one_deferred_step(
    litenpu_device_t *dev,
    litenpu_fence_t   filler_fence,
    wrap_ctx_t       *w,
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
    CHECK_EQ_I32(prc, LITENPU_POLL_PENDING, "deferred drain poll trigger");
    CHECK_EQ_U32(core->sw_wptr, old_swptr + 1u, "deferred drain emits exactly one job");
    emitted_marker = core->ring_host[old_swptr & core->ring_mask].in_base;
    if (emitted_marker != expected_marker) {
        fprintf(stderr, "FAIL %s line %d: deferred marker got %u expected %u\n",
                g_current_test, __LINE__, (unsigned)emitted_marker, (unsigned)expected_marker);
        return 1;
    }
    CHECK((core->ring_host[old_swptr & core->ring_mask].addr_space_cfg &
           LITENPU_W15_IRQ_FENCE) != 0u, "deferred emitted final descriptor has fence");
    return 0;
}

/* Case 1: Direct Ring FIFO Ordering & Per-Job Fence Semantics --------------------------------- */

static int test_direct_fifo_order(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fences[PROBE_DIRECT_FIFO_JOBS];
    litenpu_sched_stats_t ss;
    litenpu_device_stats_t ds;
    const uint32_t markers[PROBE_DIRECT_FIFO_JOBS] = {
        PROBE_MARKER_FIFO_0,
        PROBE_MARKER_FIFO_1,
        PROBE_MARKER_FIFO_2
    };
    uint32_t i;
    int rc;

    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
          "open direct fifo device");
    wrap_hold_core(&w, 0u, true);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    for (i = 0u; i < PROBE_DIRECT_FIFO_JOBS; ++i) {
        probe_make_marker_nop(&desc, markers[i]);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fences[i]);
        CHECK(rc == LITENPU_OK, "direct fifo submit");
    }
    CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_DIRECT_FIFO_JOBS, "direct fifo wptr");
    for (i = 0u; i < PROBE_DIRECT_FIFO_JOBS; ++i) {
        const litenpu_hw_tile_desc_t *ring = &dev->cores[0].ring_host[i];
        CHECK_EQ_U32(probe_desc_opcode(ring), LITENPU_DESC_OP_NOP_FENCE, "direct fifo ring opcode");
        CHECK_EQ_U32(ring->in_base, markers[i], "direct fifo ring marker order");
        CHECK((ring->addr_space_cfg & LITENPU_W15_IRQ_FENCE) != 0u,
              "direct fifo final descriptor fence bit");
        CHECK_EQ_U32(fences[i].core_id, 0u, "direct fifo fence core");
        CHECK_EQ_U32(fences[i].target_seq, i + 1u, "direct fifo fence target seq");
        CHECK(fences[i].job_id != 0ULL, "direct fifo job id non-zero");
        if (i > 0u) {
            CHECK(fences[i].job_id > fences[i - 1u].job_id,
                  "direct fifo fence job id monotonic");
        }
    }
    wrap_release_core(&w, 0u);
    for (i = 0u; i < PROBE_DIRECT_FIFO_JOBS; ++i) {
        CHECK(litenpu_wait(dev, fences[i], PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "direct fifo wait done");
    }
    CHECK(litenpu_wait_idle(dev, 0u, PROBE_WAIT_LONG_MS) == LITENPU_OK, "direct fifo wait idle");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "direct fifo sched stats");
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "direct fifo device stats");
    CHECK_EQ_U64(ss.total_submitted_jobs, PROBE_DIRECT_FIFO_JOBS, "direct fifo submitted jobs");
    CHECK_EQ_U64(ss.total_completed_jobs, PROBE_DIRECT_FIFO_JOBS, "direct fifo completed jobs");
    CHECK_EQ_U64(ss.total_failed_jobs, 0u, "direct fifo failed jobs");
    CHECK_EQ_U64(ss.cores[0].submitted_descs, PROBE_DIRECT_FIFO_JOBS,
                 "direct fifo submitted descs");
    CHECK_EQ_U32(ss.cores[0].in_flight_descs, 0u, "direct fifo inflight drained");
    CHECK_EQ_U32(ss.cores[0].peak_in_flight_descs, PROBE_DIRECT_FIFO_JOBS,
                 "direct fifo peak inflight descs");
    CHECK_EQ_U32(ss.cores[0].peak_active_jobs, PROBE_DIRECT_FIFO_JOBS,
                 "direct fifo peak active jobs");
    CHECK_EQ_U32(ds.active_jobs, 0u, "direct fifo device active jobs");

    close_wrap_device(dev, inner);
    return 0;
}

/* Case 2: BO Binding SET_BASE Emission, Pin Ownership & Truthful Stats Reset ------------------ */

static int test_binding_emission_and_stats(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fence;
    litenpu_sched_stats_t ss;
    litenpu_device_stats_t ds;
    uint64_t emitted_base;
    int rc;

    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
          "open binding stats device");
    wrap_hold_core(&w, 0u, true);
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo);
    CHECK(rc == LITENPU_OK && bo != NULL, "binding stats bo alloc");
    litenpu_binding_init(&bt);
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
          "binding set bo");
    CHECK_EQ_U32(bt.valid_mask, (uint8_t)(1u << LITENPU_SPACE_ARENA), "binding valid mask");
    CHECK(bt.bo_refs[LITENPU_SPACE_ARENA] == bo, "binding stores bo ref");
    CHECK_EQ_U64(bt.base_addrs[LITENPU_SPACE_ARENA], bo->dev_addr, "binding stores bo address");

    probe_make_marker_nop(&desc, PROBE_MARKER_BINDING);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence);
    CHECK(rc == LITENPU_OK, "bound job submit");
    CHECK_EQ_U32(bo->pin_count, 1u, "bound submit pins bo");
    CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_BOUND_DESCS_PER_JOB,
                 "bound job emits set_base+payload");
    {
        const litenpu_hw_tile_desc_t *d0 = &dev->cores[0].ring_host[0];
        const litenpu_hw_tile_desc_t *d1 = &dev->cores[0].ring_host[1];
        CHECK_EQ_U32(probe_desc_opcode(d0), LITENPU_DESC_OP_SET_BASE, "bound set_base opcode");
        CHECK_EQ_U32(probe_desc_space(d0), LITENPU_SPACE_ARENA, "bound set_base space");
        CHECK((d0->addr_space_cfg & LITENPU_W15_IRQ_FENCE) == 0u,
              "bound set_base is not fence carrier");
        emitted_base = ((uint64_t)d0->weight_base << 32) | (uint64_t)d0->in_base;
        CHECK_EQ_U64(emitted_base, bo->dev_addr, "bound set_base address");
        CHECK_EQ_U32(probe_desc_opcode(d1), LITENPU_DESC_OP_NOP_FENCE, "bound payload opcode");
        CHECK_EQ_U32(d1->in_base, PROBE_MARKER_BINDING, "bound payload marker");
        CHECK((d1->addr_space_cfg & LITENPU_W15_IRQ_FENCE) != 0u,
              "bound payload carries irq fence");
    }
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "binding initial stats");
    CHECK_EQ_U64(ss.total_submitted_jobs, 1u, "binding submitted jobs");
    CHECK_EQ_U64(ss.cores[0].submitted_descs, PROBE_BOUND_DESCS_PER_JOB,
                 "binding submitted descs");
    CHECK_EQ_U32(ss.cores[0].in_flight_descs, PROBE_BOUND_DESCS_PER_JOB,
                 "binding in-flight descs");
    CHECK_EQ_U32(ss.cores[0].peak_in_flight_descs, PROBE_BOUND_DESCS_PER_JOB,
                 "binding peak in-flight descs");
    CHECK_EQ_U32(ss.cores[0].peak_active_jobs, 1u, "binding peak active jobs");
    CHECK_EQ_U64(ss.cores[0].poll_checks, 0u, "binding poll checks initially zero");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY, "pinned bo free returns busy");
    CHECK_EQ_I32(litenpu_poll(dev, fence), LITENPU_POLL_PENDING, "binding held poll pending");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "binding poll stats");
    CHECK_EQ_U64(ss.cores[0].poll_checks, 1u, "binding poll checks increments once");

    wrap_release_core(&w, 0u);
    CHECK(litenpu_wait(dev, fence, PROBE_WAIT_LONG_MS) == LITENPU_OK, "binding wait completes");
    CHECK_EQ_U32(bo->pin_count, 0u, "completion releases pin");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "unpinned bo free succeeds");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "binding completed stats");
    CHECK_EQ_U64(ss.total_completed_jobs, 1u, "binding completed jobs");
    CHECK_EQ_U64(ss.total_failed_jobs, 0u, "binding failed jobs zero");
    CHECK_EQ_U32(ss.cores[0].in_flight_descs, 0u, "binding inflight drained");
    CHECK_EQ_U32(ss.cores[0].peak_in_flight_descs, PROBE_BOUND_DESCS_PER_JOB,
                 "binding peak retained");
    CHECK(litenpu_wait_idle(dev, 0u, PROBE_WAIT_LONG_MS) == LITENPU_OK, "binding wait idle");

    litenpu_reset_sched_stats(dev);
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "binding reset stats get");
    CHECK_EQ_U64(ss.total_submitted_jobs, 0u, "reset total submitted");
    CHECK_EQ_U64(ss.total_completed_jobs, 0u, "reset total completed");
    CHECK_EQ_U64(ss.total_failed_jobs, 0u, "reset total failed");
    CHECK_EQ_U64(ss.cores[0].submitted_jobs, 0u, "reset core submitted");
    CHECK_EQ_U64(ss.cores[0].completed_jobs, 0u, "reset core completed");
    CHECK_EQ_U64(ss.cores[0].failed_jobs, 0u, "reset core failed");
    CHECK_EQ_U64(ss.cores[0].submitted_descs, 0u, "reset core submitted descs");
    CHECK_EQ_U64(ss.cores[0].poll_checks, 0u, "reset core poll checks");
    CHECK_EQ_U32(ss.cores[0].in_flight_descs, 0u, "reset core inflight");
    CHECK_EQ_U32(ss.cores[0].peak_in_flight_descs, 0u, "reset core peak inflight");
    CHECK_EQ_U32(ss.cores[0].peak_active_jobs, 0u, "reset core peak active");
    CHECK_EQ_U32(ss.cores[0].reset_epoch, 0u, "reset core epoch preserved");
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "binding reset device stats");
    CHECK_EQ_U64(ds.submitted_jobs, 0u, "reset device submitted");
    CHECK_EQ_U64(ds.completed_jobs, 0u, "reset device completed");
    CHECK_EQ_U64(ds.failed_jobs, 0u, "reset device failed");
    CHECK_EQ_U32(ds.active_jobs, 0u, "reset device active");
    CHECK_EQ_U32(ds.watchdog_resets, 0u, "reset device watchdog");
    CHECK_EQ_I32(litenpu_get_sched_stats(NULL, &ss), LITENPU_ERR_NULL_PTR,
                 "sched stats null dev");
    CHECK_EQ_I32(litenpu_get_sched_stats(dev, NULL), LITENPU_ERR_NULL_PTR,
                 "sched stats null out");
    litenpu_reset_sched_stats(NULL);

    close_wrap_device(dev, inner);
    return 0;
}

/* Case 3: Deferred Priority Admission FIFO Ordering & Bounded Aging Fairness ------------------ */

static int test_deferred_priority_and_aging(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_fence_t filler_fence;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fence;
    litenpu_sched_stats_t ss;
    uint32_t i;
    int rc;

    {
        typedef struct {
            uint32_t             marker;
            litenpu_sched_prio_t prio;
        } probe_prio_job_t;
        const probe_prio_job_t jobs[PROBE_PRIORITY_JOB_COUNT] = {
            { PROBE_MARKER_PRIO_LOW_0,    LITENPU_PRIO_LOW },
            { PROBE_MARKER_PRIO_NORMAL_0, LITENPU_PRIO_NORMAL },
            { PROBE_MARKER_PRIO_HIGH_0,   LITENPU_PRIO_HIGH },
            { PROBE_MARKER_PRIO_NORMAL_1, LITENPU_PRIO_NORMAL },
            { PROBE_MARKER_PRIO_HIGH_1,   LITENPU_PRIO_HIGH },
            { PROBE_MARKER_PRIO_LOW_1,    LITENPU_PRIO_LOW }
        };
        const uint32_t expected[PROBE_PRIORITY_JOB_COUNT] = {
            PROBE_MARKER_PRIO_HIGH_0,
            PROBE_MARKER_PRIO_HIGH_1,
            PROBE_MARKER_PRIO_NORMAL_0,
            PROBE_MARKER_PRIO_NORMAL_1,
            PROBE_MARKER_PRIO_LOW_0,
            PROBE_MARKER_PRIO_LOW_1
        };

        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open priority device");
        CHECK(probe_fill_ring_held(dev, &w, 0u, &filler_fence,
                                   PROBE_MARKER_FILLER_BASE) == 0,
              "priority fill ring");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        for (i = 0u; i < PROBE_PRIORITY_JOB_COUNT; ++i) {
            probe_make_marker_nop(&desc, jobs[i].marker);
            opts.priority = jobs[i].prio;
            rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
            CHECK(rc == LITENPU_OK, "priority queue submit");
            CHECK_EQ_U32(dev->deferred_job_count, i + 1u, "priority deferred count");
            CHECK_EQ_U32(dev->cores[0].queued_descs, i + 1u, "priority queued descs");
            CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_RING_USABLE_PROBE,
                         "priority ring remains full while queued");
        }
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "priority queued stats");
        CHECK_EQ_U64(ss.total_submitted_jobs,
                     PROBE_RING_USABLE_PROBE + PROBE_PRIORITY_JOB_COUNT,
                     "priority queued submitted jobs");
        CHECK_EQ_U64(ss.cores[0].submitted_descs, PROBE_RING_USABLE_PROBE,
                     "priority queued ring descs only");
        CHECK_EQ_U32(dev->cores[0].active_jobs,
                     PROBE_RING_USABLE_PROBE + PROBE_PRIORITY_JOB_COUNT,
                     "priority active jobs includes queued");
        for (i = 0u; i < PROBE_PRIORITY_JOB_COUNT; ++i) {
            CHECK(probe_drain_one_deferred_step(
                      dev, filler_fence, &w, 0u, i + 1u, expected[i]) == 0,
                  "priority drain step");
            CHECK_EQ_U32(dev->deferred_job_count, PROBE_PRIORITY_JOB_COUNT - i - 1u,
                         "priority deferred count decrements");
            CHECK_EQ_U32(dev->cores[0].queued_descs, PROBE_PRIORITY_JOB_COUNT - i - 1u,
                         "priority queued descs decrements");
            CHECK_EQ_U64(dev->cores[0].stats.submitted_descs,
                         PROBE_RING_USABLE_PROBE + i + 1u,
                         "priority emitted descs increments");
        }
        CHECK_EQ_U32(dev->deferred_job_count, 0u, "priority queue drained");
        CHECK(litenpu_device_reset(dev) == LITENPU_OK, "priority reset cleanup");
        close_wrap_device(dev, inner);
    }

    dev = NULL;
    inner = NULL;
    {
        uint32_t step;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open aging device");
        CHECK(probe_fill_ring_held(dev, &w, 0u, &filler_fence,
                                   PROBE_MARKER_FILLER_BASE) == 0,
              "aging fill ring");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        opts.priority = LITENPU_PRIO_LOW;
        probe_make_marker_nop(&desc, PROBE_MARKER_AGING_LOW);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
        CHECK(rc == LITENPU_OK, "aging submit low");
        opts.priority = LITENPU_PRIO_HIGH;
        for (i = 0u; i < PROBE_AGING_HIGH_COUNT; ++i) {
            probe_make_marker_nop(&desc, PROBE_MARKER_AGING_HIGH_0 + i);
            rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
            CHECK(rc == LITENPU_OK, "aging submit high");
        }
        CHECK_EQ_U32(dev->deferred_job_count, PROBE_AGING_TOTAL_JOBS,
                     "aging deferred jobs queued");
        for (step = 0u; step < PROBE_AGING_TOTAL_JOBS; ++step) {
            uint32_t expected_marker;
            if (step < LITENPU_SCHED_DEFERRED_AGING_THRESHOLD) {
                expected_marker = PROBE_MARKER_AGING_HIGH_0 + step;
            } else if (step == LITENPU_SCHED_DEFERRED_AGING_THRESHOLD) {
                expected_marker = PROBE_MARKER_AGING_LOW;
            } else {
                expected_marker = PROBE_MARKER_AGING_HIGH_0 + (step - 1u);
            }
            if (step == LITENPU_SCHED_DEFERRED_AGING_THRESHOLD) {
                uint32_t qi;
                uint32_t low_seen = 0u;
                uint32_t skip_count = 0u;
                for (qi = 0u; qi < dev->deferred_queue_cap; ++qi) {
                    const litenpu_deferred_job_t *dj = &dev->deferred_queue[qi];
                    if (dj->in_use == 1u &&
                        dj->priority == (uint8_t)LITENPU_PRIO_LOW) {
                        low_seen += 1u;
                        skip_count = dj->aging_skips;
                    }
                }
                CHECK_EQ_U32(low_seen, 1u, "aging exactly one queued low");
                CHECK_EQ_U32(skip_count, LITENPU_SCHED_DEFERRED_AGING_THRESHOLD,
                             "aging skip saturates threshold");
            }
            CHECK(probe_drain_one_deferred_step(
                      dev, filler_fence, &w, 0u, step + 1u, expected_marker) == 0,
                  "aging drain step");
        }
        CHECK_EQ_U32(dev->deferred_job_count, 0u, "aging queue drained");
        CHECK(litenpu_device_reset(dev) == LITENPU_OK, "aging reset cleanup");
        close_wrap_device(dev, inner);
    }
    return 0;
}

/* Case 4: Queue/Descriptor Exhaustion Deterministic Backpressure & Rollback -------------------- */

static int test_queue_and_desc_exhaustion_rollback(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_fence_t filler_fence;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    int rc;

    {
        litenpu_fence_t q_fences[PROBE_MAX_DEFERRED_TEST_CAP];
        litenpu_fence_t fail_fence;
        litenpu_fence_t new_fence;
        litenpu_bo_t *fail_bo = NULL;
        litenpu_binding_table_t bt;
        litenpu_sched_stats_t before_ss;
        litenpu_sched_stats_t after_ss;
        litenpu_device_stats_t before_ds;
        litenpu_device_stats_t after_ds;
        uint32_t qcap;
        uint32_t slots_before;
        uint32_t pin_sets_before;
        uint32_t i;

        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open queue exhaustion device");
        CHECK(probe_fill_ring_held(dev, &w, 0u, &filler_fence,
                                   PROBE_MARKER_FILLER_BASE) == 0,
              "queue exhaustion fill ring");
        qcap = dev->deferred_queue_cap;
        CHECK(qcap > 0u && qcap <= PROBE_MAX_DEFERRED_TEST_CAP,
              "deferred queue cap testable bound");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        opts.priority = LITENPU_PRIO_NORMAL;
        for (i = 0u; i < qcap; ++i) {
            probe_make_marker_nop(&desc, PROBE_MARKER_QUEUE_FILL_BASE + i);
            rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &q_fences[i]);
            CHECK(rc == LITENPU_OK, "queue fill submit");
        }
        CHECK_EQ_U32(dev->deferred_job_count, qcap, "queue filled deferred count");
        CHECK_EQ_U32(dev->cores[0].queued_descs, qcap, "queue filled queued descs");
        CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_RING_USABLE_PROBE,
                     "queue filled ring wptr unchanged");
        rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &fail_bo);
        CHECK(rc == LITENPU_OK && fail_bo != NULL, "queue fail bo alloc");
        litenpu_binding_init(&bt);
        CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, fail_bo) == LITENPU_OK,
              "queue fail binding set bo");
        CHECK(litenpu_get_sched_stats(dev, &before_ss) == LITENPU_OK,
              "queue before sched stats");
        CHECK(litenpu_get_device_stats(dev, &before_ds) == LITENPU_OK,
              "queue before device stats");
        slots_before = probe_count_in_use_job_slots(dev);
        pin_sets_before = probe_count_used_pin_sets(dev);
        memset(&fail_fence, 0, sizeof(fail_fence));
        probe_make_marker_nop(&desc, PROBE_MARKER_QUEUE_EXTRA);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fail_fence);
        CHECK_EQ_I32(rc, LITENPU_ERR_JOB_TABLE_FULL,
                     "queue full deterministic backpressure error");
        CHECK(probe_fence_all_zero(&fail_fence), "queue full leaves fence untouched");
        CHECK_EQ_U32(fail_bo->pin_count, 0u, "queue full rollback unpins bo");
        CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_RING_USABLE_PROBE,
                     "queue full no ring mutation");
        CHECK_EQ_U32(dev->deferred_job_count, qcap, "queue full deferred count unchanged");
        CHECK_EQ_U32(dev->cores[0].queued_descs, qcap, "queue full queued descs unchanged");
        CHECK(litenpu_get_sched_stats(dev, &after_ss) == LITENPU_OK,
              "queue after sched stats");
        CHECK(litenpu_get_device_stats(dev, &after_ds) == LITENPU_OK,
              "queue after device stats");
        CHECK_EQ_U64(after_ss.total_submitted_jobs, before_ss.total_submitted_jobs,
                     "queue full submitted jobs unchanged");
        CHECK_EQ_U64(after_ss.total_failed_jobs, before_ss.total_failed_jobs,
                     "queue full failed jobs unchanged");
        CHECK_EQ_U64(after_ss.cores[0].submitted_jobs, before_ss.cores[0].submitted_jobs,
                     "queue full core submitted unchanged");
        CHECK_EQ_U64(after_ss.cores[0].submitted_descs, before_ss.cores[0].submitted_descs,
                     "queue full core descs unchanged");
        CHECK_EQ_U32(after_ds.active_jobs, before_ds.active_jobs,
                     "queue full active jobs unchanged");
        CHECK_EQ_U32(probe_count_in_use_job_slots(dev), slots_before,
                     "queue full job slot rollback");
        CHECK_EQ_U32(probe_count_used_pin_sets(dev), pin_sets_before,
                     "queue full pin set rollback");

        CHECK(litenpu_sched_cancel(dev, q_fences[0]) == LITENPU_OK,
              "cancel queued frees capacity");
        CHECK_EQ_U32(dev->deferred_job_count, qcap - 1u, "cancel decrements deferred count");
        CHECK_EQ_U32(dev->cores[0].queued_descs, qcap - 1u, "cancel decrements queued descs");
        probe_make_marker_nop(&desc, PROBE_MARKER_QUEUE_REPLACE);
        memset(&new_fence, 0, sizeof(new_fence));
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &new_fence);
        CHECK(rc == LITENPU_OK, "resubmit after queue capacity freed");
        CHECK_EQ_U32(fail_bo->pin_count, 1u, "queued replacement pins bo");
        CHECK(!probe_fence_all_zero(&new_fence), "queued replacement fence populated");
        CHECK_EQ_U32(dev->deferred_job_count, qcap, "replacement restores deferred queue");
        CHECK(litenpu_device_reset(dev) == LITENPU_OK, "queue exhaustion reset cleanup");
        CHECK_EQ_U32(fail_bo->pin_count, 0u, "reset releases queued pin");
        CHECK_EQ_U32(dev->deferred_job_count, 0u, "reset clears deferred queue");
        CHECK_EQ_U32(dev->cores[0].queued_descs, 0u, "reset clears queued descs");
        CHECK(litenpu_bo_free(dev, fail_bo) == LITENPU_OK, "free queue fail bo");
        close_wrap_device(dev, inner);
    }

    dev = NULL;
    inner = NULL;
    {
        litenpu_fence_t fail_fence;
        litenpu_bo_t *desc_bo = NULL;
        litenpu_binding_table_t bt;
        litenpu_hw_tile_desc_t *big_descs;
        litenpu_sched_stats_t before_ss;
        litenpu_sched_stats_t after_ss;
        litenpu_device_stats_t before_ds;
        litenpu_device_stats_t after_ds;
        uint32_t dcap;
        uint32_t count;
        uint32_t slots_before;
        uint32_t pin_sets_before;
        uint32_t i;

        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open desc exhaustion device");
        CHECK(probe_fill_ring_held(dev, &w, 0u, &filler_fence,
                                   PROBE_MARKER_FILLER_BASE) == 0,
              "desc exhaustion fill ring");
        dcap = dev->deferred_desc_cap;
        count = (dcap > 0u) ? (dcap + 1u) : 1u;
        big_descs = (litenpu_hw_tile_desc_t *)calloc(
            (size_t)count, sizeof(litenpu_hw_tile_desc_t));
        CHECK(big_descs != NULL, "desc exhaustion calloc");
        for (i = 0u; i < count; ++i) {
            probe_make_marker_nop(&big_descs[i], PROBE_MARKER_DESC_OVERFLOW);
        }
        rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &desc_bo);
        CHECK(rc == LITENPU_OK && desc_bo != NULL, "desc fail bo alloc");
        litenpu_binding_init(&bt);
        CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, desc_bo) == LITENPU_OK,
              "desc fail binding set bo");
        CHECK(litenpu_get_sched_stats(dev, &before_ss) == LITENPU_OK,
              "desc before sched stats");
        CHECK(litenpu_get_device_stats(dev, &before_ds) == LITENPU_OK,
              "desc before device stats");
        slots_before = probe_count_in_use_job_slots(dev);
        pin_sets_before = probe_count_used_pin_sets(dev);
        memset(&fail_fence, 0, sizeof(fail_fence));
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        rc = litenpu_submit_descs(dev, big_descs, count, &bt, &opts, &fail_fence);
        CHECK_EQ_I32(rc, LITENPU_ERR_POOL_EXHAUSTED,
                     "deferred desc pool exhaustion deterministic error");
        CHECK(probe_fence_all_zero(&fail_fence), "desc exhaustion leaves fence untouched");
        CHECK_EQ_U32(desc_bo->pin_count, 0u, "desc exhaustion rollback unpins bo");
        CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_RING_USABLE_PROBE,
                     "desc exhaustion no ring mutation");
        CHECK_EQ_U32(dev->deferred_job_count, 0u, "desc exhaustion no deferred entry");
        CHECK_EQ_U32(dev->deferred_desc_used, 0u, "desc exhaustion no desc staging");
        CHECK_EQ_U32(dev->cores[0].queued_descs, 0u, "desc exhaustion no queued descs");
        CHECK(litenpu_get_sched_stats(dev, &after_ss) == LITENPU_OK,
              "desc after sched stats");
        CHECK(litenpu_get_device_stats(dev, &after_ds) == LITENPU_OK,
              "desc after device stats");
        CHECK_EQ_U64(after_ss.total_submitted_jobs, before_ss.total_submitted_jobs,
                     "desc exhaustion submitted jobs unchanged");
        CHECK_EQ_U64(after_ss.total_failed_jobs, before_ss.total_failed_jobs,
                     "desc exhaustion failed jobs unchanged");
        CHECK_EQ_U64(after_ss.cores[0].submitted_jobs, before_ss.cores[0].submitted_jobs,
                     "desc exhaustion core submitted unchanged");
        CHECK_EQ_U64(after_ss.cores[0].submitted_descs, before_ss.cores[0].submitted_descs,
                     "desc exhaustion core descs unchanged");
        CHECK_EQ_U32(after_ds.active_jobs, before_ds.active_jobs,
                     "desc exhaustion active jobs unchanged");
        CHECK_EQ_U32(probe_count_in_use_job_slots(dev), slots_before,
                     "desc exhaustion job slot rollback");
        CHECK_EQ_U32(probe_count_used_pin_sets(dev), pin_sets_before,
                     "desc exhaustion pin set rollback");
        CHECK(litenpu_bo_free(dev, desc_bo) == LITENPU_OK, "free desc fail bo");
        free(big_descs);
        CHECK(litenpu_device_reset(dev) == LITENPU_OK, "desc exhaustion reset cleanup");
        close_wrap_device(dev, inner);
    }
    return 0;
}

/* Case 5: Core Placement, Feature Filtering, CORE_ANY & max_inflight_dma_cores ---------------- */

static int test_core_placement_and_inflight_cap(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fences[PROBE_PRIORITY_JOB_COUNT];
    litenpu_fence_t fail_fence;
    litenpu_sched_stats_t before_ss;
    litenpu_sched_stats_t after_ss;
    litenpu_device_stats_t before_ds;
    litenpu_device_stats_t after_ds;
    litenpu_device_cfg_t cfg;
    uint32_t i;
    int rc;

    /* A. Explicit preferred_core placement + invalid preferred_core rejection. */
    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_THREE,
                           PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
          "open explicit placement device");
    for (i = 0u; i < PROBE_CORES_THREE; ++i) {
        wrap_hold_core(&w, i, true);
    }
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = PROBE_CORES_TWO;
    for (i = 0u; i < 2u; ++i) {
        probe_make_marker_nop(&desc, PROBE_MARKER_PLACEMENT_BASE + i);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fences[i]);
        CHECK(rc == LITENPU_OK, "explicit placement submit");
        CHECK_EQ_U32(fences[i].core_id, PROBE_CORES_TWO, "explicit preferred core selected");
    }
    CHECK_EQ_U32(dev->cores[2].active_jobs, 2u, "explicit core active jobs");
    CHECK_EQ_U32(dev->cores[2].sw_wptr, 2u, "explicit core wptr");
    CHECK_EQ_U32(dev->cores[0].active_jobs, 0u, "explicit core0 untouched");
    CHECK_EQ_U32(dev->cores[1].active_jobs, 0u, "explicit core1 untouched");
    CHECK(litenpu_get_sched_stats(dev, &before_ss) == LITENPU_OK, "explicit before sched stats");
    CHECK(litenpu_get_device_stats(dev, &before_ds) == LITENPU_OK, "explicit before dev stats");
    opts.preferred_core = PROBE_CORES_THREE;
    memset(&fail_fence, 0, sizeof(fail_fence));
    probe_make_marker_nop(&desc, PROBE_MARKER_PLACEMENT_BASE + 2u);
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fail_fence);
    CHECK_EQ_I32(rc, LITENPU_ERR_INVALID_ARG, "bad preferred core invalid arg");
    CHECK(probe_fence_all_zero(&fail_fence), "bad preferred core leaves fence untouched");
    CHECK(litenpu_get_sched_stats(dev, &after_ss) == LITENPU_OK, "explicit invalid sched stats");
    CHECK(litenpu_get_device_stats(dev, &after_ds) == LITENPU_OK, "explicit invalid dev stats");
    CHECK_EQ_U64(after_ss.total_submitted_jobs, before_ss.total_submitted_jobs,
                 "bad preferred core no submit");
    CHECK_EQ_U32(after_ds.active_jobs, before_ds.active_jobs, "bad preferred core no active");
    opts.preferred_core = LITENPU_CORE_ANY - PROBE_INVALID_PREFERRED_CORE_OFFSET;
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fail_fence);
    CHECK_EQ_I32(rc, LITENPU_ERR_INVALID_ARG, "near-CORE_ANY invalid preferred core rejected");
    for (i = 0u; i < PROBE_CORES_THREE; ++i) {
        wrap_release_core(&w, i);
    }
    for (i = 0u; i < 2u; ++i) {
        CHECK(litenpu_wait(dev, fences[i], PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "explicit placement wait");
    }
    close_wrap_device(dev, inner);

    /* B. Required feature filtering with per-core feature override. */
    dev = NULL;
    inner = NULL;
    {
        uint32_t masks[LITENPU_MAX_CORES];
        litenpu_cmd_graph_t graph;
        litenpu_hw_tile_desc_t gdesc;
        memset(masks, 0, sizeof(masks));
        masks[0] = LITENPU_FEAT_FULL;
        masks[1] = LITENPU_FEAT_CNN;
        masks[2] = LITENPU_FEAT_FULL;
        CHECK(open_wrap_device_ex(&dev, &w, &inner, PROBE_CORES_THREE,
                                  PROBE_RING_ORDER_PROBE, NULL,
                                  (1u << 1), masks) == LITENPU_OK && dev != NULL,
              "open feature filter device");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_hold_core(&w, i, true);
        }
        litenpu_submit_opts_init_default(&opts);
        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_FEATURE_BASE,
                                LITENPU_FEAT_TRANSFORMER, 0u, true);
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &fences[0]);
        CHECK(rc == LITENPU_OK, "feature transformer submit 1");
        CHECK_EQ_U32(fences[0].core_id, 0u, "feature transformer core0");
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &fences[1]);
        CHECK(rc == LITENPU_OK, "feature transformer submit 2");
        CHECK_EQ_U32(fences[1].core_id, 2u, "feature transformer core2");
        CHECK_EQ_U32(dev->cores[1].sw_wptr, 0u, "feature incompatible core1 unused");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 0u, "feature incompatible core1 inactive");
        CHECK_EQ_U32(dev->cores[0].active_jobs, 1u, "feature core0 active");
        CHECK_EQ_U32(dev->cores[2].active_jobs, 1u, "feature core2 active");

        opts.preferred_core = 1u;
        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_FEATURE_BASE + 1u,
                                LITENPU_FEAT_TRANSFORMER, 0u, true);
        CHECK(litenpu_get_sched_stats(dev, &before_ss) == LITENPU_OK, "feature before stats");
        memset(&fail_fence, 0, sizeof(fail_fence));
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &fail_fence);
        CHECK_EQ_I32(rc, LITENPU_ERR_HW_CAPS_MISMATCH,
                     "explicit incompatible preferred core caps mismatch");
        CHECK(probe_fence_all_zero(&fail_fence), "caps mismatch leaves fence untouched");
        CHECK(litenpu_get_sched_stats(dev, &after_ss) == LITENPU_OK, "feature after stats");
        CHECK_EQ_U64(after_ss.total_submitted_jobs, before_ss.total_submitted_jobs,
                     "caps mismatch no submit");
        CHECK_EQ_U32(dev->cores[1].sw_wptr, 0u, "caps mismatch no ring mutation");

        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_FEATURE_BASE + 2u,
                                LITENPU_FEAT_CNN, 0u, true);
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &fences[2]);
        CHECK(rc == LITENPU_OK, "explicit compatible preferred core succeeds");
        CHECK_EQ_U32(fences[2].core_id, 1u, "explicit compatible core1 selected");
        CHECK_EQ_U32(dev->cores[1].sw_wptr, 1u, "compatible core1 emitted");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 1u, "compatible core1 active");

        opts.preferred_core = LITENPU_CORE_ANY;
        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_FEATURE_BASE + 3u,
                                PROBE_FEAT_UNSUPPORTED_BIT, 0u, true);
        CHECK(litenpu_get_sched_stats(dev, &before_ss) == LITENPU_OK,
              "unsupported feature before stats");
        memset(&fail_fence, 0, sizeof(fail_fence));
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &fail_fence);
        CHECK_EQ_I32(rc, LITENPU_ERR_HW_CAPS_MISMATCH,
                     "unsupported feature CORE_ANY caps mismatch");
        CHECK(probe_fence_all_zero(&fail_fence), "unsupported feature fence untouched");
        CHECK(litenpu_get_sched_stats(dev, &after_ss) == LITENPU_OK,
              "unsupported feature after stats");
        CHECK_EQ_U64(after_ss.total_submitted_jobs, before_ss.total_submitted_jobs,
                     "unsupported feature no submit");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_release_core(&w, i);
        }
        for (i = 0u; i < 3u; ++i) {
            CHECK(litenpu_wait(dev, fences[i], PROBE_WAIT_LONG_MS) == LITENPU_OK,
                  "feature placement wait");
        }
        close_wrap_device(dev, inner);
    }

    /* C. CORE_ANY load balancing / round-robin tie-break across three cores. */
    dev = NULL;
    inner = NULL;
    {
        const uint32_t expected_cores[PROBE_PRIORITY_JOB_COUNT] = {
            0u, 1u, 2u, 0u, 1u, 2u
        };
        litenpu_sched_stats_t ss;
        litenpu_device_stats_t ds;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_THREE,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open core_any device");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_hold_core(&w, i, true);
        }
        litenpu_submit_opts_init_default(&opts);
        for (i = 0u; i < 4u; ++i) {
            probe_make_marker_nop(&desc, PROBE_MARKER_INFLIGHT_BASE + i);
            rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fences[i]);
            CHECK(rc == LITENPU_OK, "core_any submit sequence 1");
            CHECK_EQ_U32(fences[i].core_id, expected_cores[i], "core_any load-balanced core");
        }
        opts.preferred_core = 1u;
        probe_make_marker_nop(&desc, PROBE_MARKER_INFLIGHT_BASE + 4u);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fences[4]);
        CHECK(rc == LITENPU_OK, "explicit placement amidst core_any");
        CHECK_EQ_U32(fences[4].core_id, expected_cores[4], "explicit core1 selection");
        opts.preferred_core = LITENPU_CORE_ANY;
        probe_make_marker_nop(&desc, PROBE_MARKER_INFLIGHT_BASE + 5u);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fences[5]);
        CHECK(rc == LITENPU_OK, "core_any least loaded selection");
        CHECK_EQ_U32(fences[5].core_id, expected_cores[5], "core_any picks least loaded core");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            CHECK_EQ_U32(dev->cores[i].active_jobs, 2u, "core_any per-core active jobs");
            CHECK_EQ_U32(dev->cores[i].sw_wptr, 2u, "core_any per-core emitted jobs");
        }
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_release_core(&w, i);
        }
        for (i = 0u; i < PROBE_PRIORITY_JOB_COUNT; ++i) {
            CHECK(litenpu_wait(dev, fences[i], PROBE_WAIT_LONG_MS) == LITENPU_OK,
                  "core_any wait done");
        }
        CHECK(litenpu_wait_idle(dev, LITENPU_CORE_ANY, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "core_any wait idle all");
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "core_any sched stats");
        CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "core_any device stats");
        CHECK_EQ_U64(ss.total_completed_jobs, PROBE_PRIORITY_JOB_COUNT,
                     "core_any completed jobs");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            CHECK_EQ_U64(ds.per_core_completed[i], 2u, "core_any per-core completed");
        }
        close_wrap_device(dev, inner);
    }

    /* D. max_inflight_dma_cores = 1 keeps all work on the active core. */
    dev = NULL;
    inner = NULL;
    {
        const uint32_t expected_cores[3] = { 0u, 0u, 0u };
        litenpu_device_cfg_init_default(&cfg);
        cfg.max_inflight_dma_cores = 1u;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_THREE,
                               PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
              "open inflight cap1 device");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_hold_core(&w, i, true);
        }
        litenpu_submit_opts_init_default(&opts);
        for (i = 0u; i < 3u; ++i) {
            probe_make_marker_nop(&desc, PROBE_MARKER_INFLIGHT_BASE + 10u + i);
            rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fences[i]);
            CHECK(rc == LITENPU_OK, "inflight cap1 submit");
            CHECK_EQ_U32(fences[i].core_id, expected_cores[i], "inflight cap1 core");
        }
        CHECK_EQ_U32(dev->cores[0].active_jobs, 3u, "inflight cap1 active core jobs");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 0u, "inflight cap1 idle core1");
        CHECK_EQ_U32(dev->cores[2].active_jobs, 0u, "inflight cap1 idle core2");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_release_core(&w, i);
        }
        for (i = 0u; i < 3u; ++i) {
            CHECK(litenpu_wait(dev, fences[i], PROBE_WAIT_LONG_MS) == LITENPU_OK,
                  "inflight cap1 wait");
        }
        close_wrap_device(dev, inner);
    }

    /* E. max_inflight_dma_cores = 2 admits two active cores then routes to active cores only. */
    dev = NULL;
    inner = NULL;
    {
        const uint32_t expected_cores[3] = { 0u, 1u, 0u };
        litenpu_device_cfg_init_default(&cfg);
        cfg.max_inflight_dma_cores = 2u;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_THREE,
                               PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
              "open inflight cap2 device");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_hold_core(&w, i, true);
        }
        litenpu_submit_opts_init_default(&opts);
        for (i = 0u; i < 3u; ++i) {
            probe_make_marker_nop(&desc, PROBE_MARKER_INFLIGHT_BASE + 20u + i);
            rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fences[i]);
            CHECK(rc == LITENPU_OK, "inflight cap2 submit");
            CHECK_EQ_U32(fences[i].core_id, expected_cores[i], "inflight cap2 core");
        }
        CHECK_EQ_U32(dev->cores[0].active_jobs, 2u, "inflight cap2 core0 active");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 1u, "inflight cap2 core1 active");
        CHECK_EQ_U32(dev->cores[2].active_jobs, 0u, "inflight cap2 core2 excluded");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_release_core(&w, i);
        }
        for (i = 0u; i < 3u; ++i) {
            CHECK(litenpu_wait(dev, fences[i], PROBE_WAIT_LONG_MS) == LITENPU_OK,
                  "inflight cap2 wait");
        }
        close_wrap_device(dev, inner);
    }
    return 0;
}

/* Case 6: Per-Core On-Chip Allocation & Binding-Table Rejection -------------------------------- */

static int test_onchip_affinity_and_bo_rejection(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_device_info_t info;
    litenpu_bo_t *oc0a = NULL;
    litenpu_bo_t *oc0b = NULL;
    litenpu_bo_t *oc1 = NULL;
    litenpu_bo_t *oc0c = NULL;
    litenpu_bo_t *too_big = NULL;
    litenpu_binding_table_t bt;
    int rc;

    CHECK(open_direct_mock_device(&dev, PROBE_CORES_TWO) == LITENPU_OK && dev != NULL,
          "open onchip device");
    CHECK(litenpu_get_device_info(dev, &info) == LITENPU_OK, "onchip device info");
    CHECK_EQ_U32(info.num_cores, PROBE_CORES_TWO, "onchip info cores");
    CHECK_EQ_U64(info.onchip_total_bytes, 2ULL * PROBE_ONCHIP_BYTES, "onchip total bytes");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 0u), PROBE_ONCHIP_BYTES, "onchip core0 avail");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 1u), PROBE_ONCHIP_BYTES, "onchip core1 avail");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, PROBE_CORES_TWO), 0u,
                 "onchip invalid core avail zero");

    rc = litenpu_onchip_alloc(dev, 0u, PROBE_ONCHIP_HALF_BYTES, &oc0a);
    CHECK(rc == LITENPU_OK && oc0a != NULL, "onchip core0 alloc a");
    CHECK_EQ_U32(oc0a->owner_core, 0u, "onchip core0 owner");
    CHECK_EQ_U32(oc0a->partition, LITENPU_BO_ONCHIP, "onchip partition");
    CHECK_EQ_U32(oc0a->space_id, LITENPU_SPACE_ONCHIP, "onchip space id");
    CHECK(oc0a->host_ptr == NULL, "onchip host ptr null");
    CHECK_EQ_U64(oc0a->dev_addr, 0u, "onchip first offset zero");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 0u), PROBE_ONCHIP_HALF_BYTES,
                 "onchip avail half after a");
    rc = litenpu_onchip_alloc(dev, 0u, PROBE_ONCHIP_HALF_BYTES, &oc0b);
    CHECK(rc == LITENPU_OK && oc0b != NULL, "onchip core0 alloc b");
    CHECK_EQ_U64(oc0b->dev_addr, PROBE_ONCHIP_HALF_BYTES, "onchip second offset");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 0u), 0u, "onchip core0 exhausted");
    rc = litenpu_onchip_alloc(dev, 0u, PROBE_ONCHIP_BYTES, &too_big);
    CHECK_EQ_I32(rc, LITENPU_ERR_NO_MEM, "onchip core0 overflow no mem");
    CHECK(too_big == NULL, "onchip overflow leaves out null");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 1u), PROBE_ONCHIP_BYTES,
                 "onchip core1 independent capacity");
    rc = litenpu_onchip_alloc(dev, 1u, PROBE_ONCHIP_HALF_BYTES, &oc1);
    CHECK(rc == LITENPU_OK && oc1 != NULL, "onchip core1 alloc");
    CHECK_EQ_U32(oc1->owner_core, 1u, "onchip core1 owner");
    CHECK_EQ_U64(oc1->dev_addr, 0u, "onchip core1 offset zero");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 1u), PROBE_ONCHIP_HALF_BYTES,
                 "onchip core1 half used");

    litenpu_binding_init(&bt);
    CHECK_EQ_I32(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, oc0a),
                 LITENPU_ERR_INVALID_ARG, "onchip bo binding rejected");
    CHECK_EQ_U32(bt.valid_mask, 0u, "onchip rejected binding leaves mask");
    CHECK(bt.bo_refs[LITENPU_SPACE_ARENA] == NULL, "onchip rejected binding leaves bo ref");
    CHECK_EQ_U64(bt.base_addrs[LITENPU_SPACE_ARENA], 0u, "onchip rejected binding leaves base");
    CHECK_EQ_I32(litenpu_binding_set_addr(&bt, (uint8_t)LITENPU_SPACE_ONCHIP, PROBE_BO_BYTES),
                 LITENPU_ERR_INVALID_ARG, "binding space 7 rejected");
    CHECK_EQ_I32(litenpu_binding_set_bo(NULL, (uint8_t)LITENPU_SPACE_ARENA, oc0a),
                 LITENPU_ERR_NULL_PTR, "binding null table rejected");
    CHECK_EQ_I32(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, NULL),
                 LITENPU_ERR_NULL_PTR, "binding null bo rejected");
    CHECK_EQ_I32(litenpu_binding_set_addr(&bt, (uint8_t)LITENPU_SPACE_RAW, PROBE_BO_BYTES),
                 LITENPU_OK, "binding raw address ok");
    CHECK_EQ_U32(bt.valid_mask, (uint8_t)(1u << LITENPU_SPACE_RAW), "binding raw mask");
    CHECK(bt.bo_refs[LITENPU_SPACE_RAW] == NULL, "binding raw clears bo ref");
    litenpu_binding_init(&bt);

    CHECK(litenpu_bo_pin(dev, oc0a) == LITENPU_OK, "onchip pin");
    CHECK_EQ_U32(oc0a->pin_count, 1u, "onchip pin count");
    CHECK(litenpu_bo_free(dev, oc0a) == LITENPU_ERR_BUSY, "onchip pinned free busy");
    CHECK_EQ_I32(litenpu_onchip_reset(dev, 0u), LITENPU_ERR_BUSY,
                 "onchip reset pinned core busy");
    CHECK(litenpu_bo_unpin(dev, oc0a) == LITENPU_OK, "onchip unpin");
    CHECK_EQ_U32(oc0a->pin_count, 0u, "onchip unpin count");
    CHECK_EQ_I32(litenpu_onchip_reset(dev, 0u), LITENPU_OK, "onchip reset unpinned core ok");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 0u), PROBE_ONCHIP_BYTES,
                 "onchip reset restores core0 avail");
    CHECK_EQ_U32(oc0a->in_use, 0u, "onchip reset clears core0 bo a");
    CHECK_EQ_U32(oc0b->in_use, 0u, "onchip reset clears core0 bo b");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 1u), PROBE_ONCHIP_HALF_BYTES,
                 "onchip reset leaves core1 intact");
    CHECK_EQ_U32(oc1->in_use, 1u, "onchip core1 bo still active");

    rc = litenpu_onchip_alloc(dev, 0u, PROBE_ONCHIP_HALF_BYTES, &oc0c);
    CHECK(rc == LITENPU_OK && oc0c != NULL, "onchip realloc after reset");
    CHECK_EQ_U64(oc0c->dev_addr, 0u, "onchip realloc offset zero");
    CHECK(litenpu_bo_free(dev, oc0c) == LITENPU_OK, "onchip free realloc ok");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 0u), PROBE_ONCHIP_BYTES,
                 "onchip free restores avail");
    CHECK(litenpu_bo_free(dev, oc1) == LITENPU_OK, "onchip free core1 bo ok");
    CHECK_EQ_U64(litenpu_onchip_avail_bytes(dev, 1u), PROBE_ONCHIP_BYTES,
                 "onchip core1 free restores avail");
    CHECK_EQ_I32(litenpu_onchip_reset(dev, PROBE_CORES_TWO), LITENPU_ERR_INVALID_ARG,
                 "onchip reset bad core rejected");
    CHECK_EQ_I32(litenpu_onchip_alloc(dev, PROBE_CORES_TWO, PROBE_BO_BYTES, &oc0c),
                 LITENPU_ERR_INVALID_ARG, "onchip alloc bad core rejected");
    CHECK_EQ_I32(litenpu_onchip_alloc(dev, 0u, 0u, &oc0c),
                 LITENPU_ERR_INVALID_ARG, "onchip alloc zero size rejected");

    litenpu_close(dev);
    return 0;
}

/* Case 7: Deferred Cancel vs Ring-Committed/Streaming Cancel BUSY ------------------------------ */

static int test_cancel_deferred_vs_busy_streaming(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_bo_t *bo1 = NULL;
    litenpu_bo_t *bo2 = NULL;
    litenpu_bo_t *bo3 = NULL;
    litenpu_binding_table_t bt1;
    litenpu_binding_table_t bt2;
    litenpu_binding_table_t bt3;
    litenpu_fence_t filler_fence;
    litenpu_fence_t f1;
    litenpu_fence_t f2;
    litenpu_fence_t f3;
    litenpu_fence_t bad;
    litenpu_sched_stats_t ss;
    int rc;

    /* A. Deferred queued cancellation semantics. */
    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
          "open deferred cancel device");
    CHECK(probe_fill_ring_held(dev, &w, 0u, &filler_fence,
                               PROBE_MARKER_FILLER_BASE) == 0,
          "deferred cancel fill ring");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo1) == LITENPU_OK,
          "cancel bo1 alloc");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo2) == LITENPU_OK,
          "cancel bo2 alloc");
    litenpu_binding_init(&bt1);
    litenpu_binding_init(&bt2);
    CHECK(litenpu_binding_set_bo(&bt1, (uint8_t)LITENPU_SPACE_ARENA, bo1) == LITENPU_OK,
          "cancel bind bo1");
    CHECK(litenpu_binding_set_bo(&bt2, (uint8_t)LITENPU_SPACE_ARENA, bo2) == LITENPU_OK,
          "cancel bind bo2");
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    probe_make_marker_nop(&desc, PROBE_MARKER_CANCEL_0);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt1, &opts, &f1);
    CHECK(rc == LITENPU_OK, "submit deferred cancel job1");
    CHECK_EQ_U32(dev->deferred_job_count, 1u, "deferred cancel job1 queued");
    CHECK_EQ_U32(dev->cores[0].queued_descs, 1u, "deferred cancel job1 queued descs");
    CHECK_EQ_U32(bo1->pin_count, 1u, "deferred cancel job1 pins bo1");
    CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_RING_USABLE_PROBE,
                 "deferred cancel job1 not emitted");
    probe_make_marker_nop(&desc, PROBE_MARKER_CANCEL_1);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt2, &opts, &f2);
    CHECK(rc == LITENPU_OK, "submit deferred cancel job2");
    CHECK_EQ_U32(dev->deferred_job_count, 2u, "deferred cancel job2 queued");
    CHECK_EQ_U32(dev->cores[0].queued_descs, 2u, "deferred cancel job2 queued descs");
    CHECK_EQ_U32(bo1->pin_count, 1u, "deferred cancel job2 keeps bo1 pin");
    CHECK_EQ_U32(bo2->pin_count, 1u, "deferred cancel job2 pins bo2");

    CHECK_EQ_I32(litenpu_sched_cancel(NULL, f1), LITENPU_ERR_NULL_PTR, "cancel null dev");
    bad = f1;
    bad.job_id = 0ULL;
    CHECK_EQ_I32(litenpu_sched_cancel(dev, bad), LITENPU_ERR_INVALID_ARG, "cancel zero job id");
    bad = f1;
    bad.core_id = PROBE_CORES_ONE;
    CHECK_EQ_I32(litenpu_sched_cancel(dev, bad), LITENPU_ERR_INVALID_ARG, "cancel bad core");
    bad = f1;
    bad.job_id += PROBE_UNKNOWN_JOB_ID_OFFSET;
    CHECK_EQ_I32(litenpu_sched_cancel(dev, bad), LITENPU_ERR_JOB_NOT_FOUND,
                 "cancel unknown job");

    CHECK(litenpu_sched_cancel(dev, f1) == LITENPU_OK, "cancel queued deferred job1 ok");
    CHECK_EQ_U32(dev->deferred_job_count, 1u, "cancel removes one deferred entry");
    CHECK_EQ_U32(dev->cores[0].queued_descs, 1u, "cancel decrements queued descs");
    CHECK_EQ_U32(bo1->pin_count, 0u, "cancel releases job1 pin");
    CHECK(litenpu_bo_free(dev, bo1) == LITENPU_OK, "free bo1 after cancel ok");
    CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_RING_USABLE_PROBE,
                 "cancel emits no descriptor");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "cancel stats get");
    CHECK_EQ_U64(ss.total_failed_jobs, 1u, "cancel counts failed job");
    CHECK_EQ_I32(litenpu_poll(dev, f1), LITENPU_ERR_BUSY, "cancelled job poll busy");
    CHECK_EQ_I32(litenpu_wait(dev, f1, PROBE_WAIT_SHORT_MS), LITENPU_ERR_BUSY,
                 "cancelled job wait busy");
    CHECK_EQ_I32(litenpu_sched_cancel(dev, f1), LITENPU_ERR_JOB_NOT_FOUND,
                 "double cancel job not found");
    CHECK_EQ_U32(bo2->pin_count, 1u, "cancel job1 keeps job2 pin");

    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo3) == LITENPU_OK,
          "cancel bo3 alloc");
    litenpu_binding_init(&bt3);
    CHECK(litenpu_binding_set_bo(&bt3, (uint8_t)LITENPU_SPACE_ARENA, bo3) == LITENPU_OK,
          "cancel bind bo3");
    probe_make_marker_nop(&desc, PROBE_MARKER_CANCEL_2);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt3, &opts, &f3);
    CHECK(rc == LITENPU_OK, "submit deferred cancel job3");
    CHECK_EQ_U32(dev->deferred_job_count, 2u, "deferred cancel job3 queued");
    CHECK_EQ_U32(dev->cores[0].queued_descs, 2u, "deferred cancel job3 queued descs");
    CHECK_EQ_U32(bo3->pin_count, 1u, "deferred cancel job3 pins bo3");
    CHECK(litenpu_sched_cancel(dev, f2) == LITENPU_OK, "cancel queued deferred job2 ok");
    CHECK_EQ_U32(dev->deferred_job_count, 1u, "cancel job2 leaves job3 queued");
    CHECK_EQ_U32(bo2->pin_count, 0u, "cancel releases job2 pin");
    CHECK(litenpu_bo_free(dev, bo2) == LITENPU_OK, "free bo2 after cancel ok");
    CHECK(litenpu_sched_cancel(dev, f3) == LITENPU_OK, "cancel queued deferred job3 ok");
    CHECK_EQ_U32(dev->deferred_job_count, 0u, "cancel all deferred jobs drained");
    CHECK_EQ_U32(dev->cores[0].queued_descs, 0u, "cancel all queued descs cleared");
    CHECK_EQ_U32(bo3->pin_count, 0u, "cancel releases job3 pin");
    CHECK(litenpu_bo_free(dev, bo3) == LITENPU_OK, "free bo3 after cancel ok");
    CHECK_EQ_I32(litenpu_poll(dev, f2), LITENPU_ERR_BUSY, "cancelled job2 poll busy");
    CHECK_EQ_I32(litenpu_poll(dev, f3), LITENPU_ERR_BUSY, "cancelled job3 poll busy");
    CHECK(litenpu_device_reset(dev) == LITENPU_OK, "deferred cancel reset filler");
    close_wrap_device(dev, inner);

    /* B. Ring-committed/in-flight cancel BUSY. */
    dev = NULL;
    inner = NULL;
    {
        litenpu_bo_t *bo_dir = NULL;
        litenpu_binding_table_t bt;
        litenpu_fence_t fence;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open ring cancel busy device");
        wrap_hold_core(&w, 0u, true);
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo_dir) == LITENPU_OK,
              "ring cancel bo alloc");
        litenpu_binding_init(&bt);
        CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo_dir) == LITENPU_OK,
              "ring cancel bind bo");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        probe_make_marker_nop(&desc, PROBE_MARKER_CANCEL_DIRECT);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence);
        CHECK(rc == LITENPU_OK, "ring cancel direct submit");
        CHECK_EQ_U32(bo_dir->pin_count, 1u, "ring cancel direct pins bo");
        CHECK_EQ_I32(litenpu_sched_cancel(dev, fence), LITENPU_ERR_BUSY,
                     "ring committed cancel busy");
        CHECK_EQ_U32(bo_dir->pin_count, 1u, "ring cancel busy keeps pin");
        CHECK(litenpu_bo_free(dev, bo_dir) == LITENPU_ERR_BUSY,
              "ring cancel busy bo free busy");
        CHECK_EQ_I32(litenpu_poll(dev, fence), LITENPU_POLL_PENDING, "ring cancel poll pending");
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "ring cancel stats");
        CHECK_EQ_U64(ss.total_failed_jobs, 0u, "ring cancel busy no failed count");
        wrap_release_core(&w, 0u);
        CHECK(litenpu_wait(dev, fence, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "ring cancel wait completes");
        CHECK_EQ_U32(bo_dir->pin_count, 0u, "ring cancel completion unpins");
        CHECK(litenpu_bo_free(dev, bo_dir) == LITENPU_OK, "ring cancel free bo after done");
        CHECK_EQ_I32(litenpu_sched_cancel(dev, fence), LITENPU_ERR_JOB_NOT_FOUND,
                     "cancel retired job not found");
        close_wrap_device(dev, inner);
    }

    /* C. Streaming/in-flight cancel BUSY and reset cleanup. */
    dev = NULL;
    inner = NULL;
    {
        litenpu_bo_t *bo_stream = NULL;
        litenpu_binding_table_t bt;
        litenpu_hw_tile_desc_t *stream_descs;
        litenpu_fence_t fence;
        uint32_t i;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open streaming cancel device");
        wrap_hold_core(&w, 0u, true);
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo_stream) == LITENPU_OK,
              "stream cancel bo alloc");
        litenpu_binding_init(&bt);
        CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo_stream) == LITENPU_OK,
              "stream cancel bind bo");
        stream_descs = (litenpu_hw_tile_desc_t *)calloc(
            (size_t)PROBE_STREAM_DESC_COUNT, sizeof(litenpu_hw_tile_desc_t));
        CHECK(stream_descs != NULL, "stream cancel desc calloc");
        for (i = 0u; i < PROBE_STREAM_DESC_COUNT; ++i) {
            probe_make_marker_nop(&stream_descs[i], PROBE_MARKER_STREAM_BASE + i);
        }
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        rc = litenpu_submit_descs(dev, stream_descs, PROBE_STREAM_DESC_COUNT,
                                  &bt, &opts, &fence);
        CHECK(rc == LITENPU_OK, "stream cancel submit");
        CHECK(dev->cores[0].stream_active, "streaming active");
        CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_RING_USABLE_PROBE,
                     "streaming emitted first chunk");
        CHECK_EQ_U32(bo_stream->pin_count, 1u, "streaming pins bo");
        CHECK_EQ_I32(litenpu_sched_cancel(dev, fence), LITENPU_ERR_BUSY,
                     "streaming cancel busy");
        CHECK_EQ_U32(bo_stream->pin_count, 1u, "streaming cancel busy keeps pin");
        CHECK(litenpu_bo_free(dev, bo_stream) == LITENPU_ERR_BUSY,
              "streaming pinned bo free busy");
        CHECK_EQ_I32(litenpu_poll(dev, fence), LITENPU_POLL_PENDING,
                     "streaming poll pending");
        CHECK(litenpu_device_reset(dev) == LITENPU_OK, "streaming reset cleanup");
        CHECK(!dev->cores[0].stream_active, "streaming reset clears stream");
        CHECK_EQ_U32(dev->cores[0].sw_wptr, 0u, "streaming reset clears wptr");
        CHECK_EQ_U32(bo_stream->pin_count, 0u, "streaming reset releases pin");
        CHECK(litenpu_bo_free(dev, bo_stream) == LITENPU_OK, "streaming free bo after reset");
        CHECK_EQ_I32(litenpu_poll(dev, fence), LITENPU_ERR_CORE_RESET,
                     "streaming reset poll core reset");
        CHECK_EQ_I32(litenpu_wait(dev, fence, PROBE_WAIT_SHORT_MS), LITENPU_ERR_CORE_RESET,
                     "streaming reset wait core reset");
        free(stream_descs);
        close_wrap_device(dev, inner);
    }
    return 0;
}

/* Case 8: Timeout Retains Pending Job/Fence/Pins Then Completes ------------------------------- */

static int test_timeout_retains_then_completes(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fence;
    litenpu_sched_stats_t ss;
    litenpu_device_stats_t ds;
    int rc;

    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
          "open timeout device");
    wrap_hold_core(&w, 0u, true);
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo) == LITENPU_OK,
          "timeout bo alloc");
    litenpu_binding_init(&bt);
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
          "timeout bind bo");
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    probe_make_marker_nop(&desc, PROBE_MARKER_TIMEOUT);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence);
    CHECK(rc == LITENPU_OK, "timeout submit");
    CHECK_EQ_U32(bo->pin_count, 1u, "timeout submit pins bo");
    CHECK_EQ_U32(dev->cores[0].sw_wptr, PROBE_BOUND_DESCS_PER_JOB,
                 "timeout emitted bound job descs");

    CHECK_EQ_I32(litenpu_wait(dev, fence, PROBE_WAIT_SHORT_MS),
                 LITENPU_ERR_HAL_TIMEOUT, "wait timeout return");
    CHECK_EQ_U32(bo->pin_count, 1u, "timeout retains pin");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY, "timeout pinned bo free busy");
    CHECK_EQ_I32(litenpu_poll(dev, fence), LITENPU_POLL_PENDING, "timeout job remains pending");
    CHECK_EQ_I32(litenpu_sched_cancel(dev, fence), LITENPU_ERR_BUSY,
                 "timeout in-flight cancel busy");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "timeout sched stats");
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "timeout dev stats");
    CHECK_EQ_U32(ss.total_watchdog_resets, 0u, "timeout progressing no watchdog reset");
    CHECK_EQ_U32(ss.cores[0].watchdog_resets, 0u, "timeout core no watchdog reset");
    CHECK_EQ_U32(ss.cores[0].dma_timeout_count, 0u, "timeout progressing no timeout counter");
    CHECK_EQ_U32(ss.cores[0].reset_epoch, 0u, "timeout epoch unchanged");
    CHECK_EQ_U64(ss.total_failed_jobs, 0u, "timeout job not retired failed");
    CHECK_EQ_U32(ds.active_jobs, 1u, "timeout active job stays");
    CHECK_EQ_U32(ss.cores[0].in_flight_descs, PROBE_BOUND_DESCS_PER_JOB,
                 "timeout inflight descs retained");

    CHECK_EQ_I32(litenpu_wait(dev, fence, PROBE_WAIT_SHORT_MS),
                 LITENPU_ERR_HAL_TIMEOUT, "repeated wait timeout valid");
    CHECK_EQ_U32(bo->pin_count, 1u, "repeated timeout retains pin");
    wrap_release_core(&w, 0u);
    CHECK(litenpu_wait(dev, fence, PROBE_WAIT_LONG_MS) == LITENPU_OK,
          "timeout job completes after progress");
    CHECK_EQ_U32(bo->pin_count, 0u, "completion after timeout unpins bo");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "free bo after timeout completion");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "timeout final sched stats");
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "timeout final dev stats");
    CHECK_EQ_U64(ss.total_completed_jobs, 1u, "timeout final completed jobs");
    CHECK_EQ_U64(ss.total_failed_jobs, 0u, "timeout final failed jobs");
    CHECK_EQ_U32(ss.cores[0].in_flight_descs, 0u, "timeout final inflight drained");
    CHECK_EQ_U32(ds.active_jobs, 0u, "timeout final active drained");
    CHECK_EQ_U32(ss.cores[0].reset_epoch, 0u, "timeout final epoch unchanged");
    close_wrap_device(dev, inner);
    return 0;
}

/* Case 9: Watchdog Timeout Reset & Explicit Core Reset Propagation ---------------------------- */

static int test_reset_propagation_and_watchdog(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_device_cfg_t cfg;
    int rc;

    /* A. Progress-stalled wait timeout triggers watchdog reset isolated to target core. */
    {
        litenpu_bo_t *bo0 = NULL;
        litenpu_bo_t *bo1 = NULL;
        litenpu_binding_table_t bt0;
        litenpu_binding_table_t bt1;
        litenpu_fence_t f0;
        litenpu_fence_t f1;
        litenpu_sched_stats_t ss;
        litenpu_device_stats_t ds;

        litenpu_device_cfg_init_default(&cfg);
        cfg.watchdog_stall_ms = PROBE_WATCHDOG_STALL_MS;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_TWO,
                               PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
              "open watchdog device");
        wrap_hold_core(&w, 0u, false);
        wrap_hold_core(&w, 1u, true);
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo0) == LITENPU_OK,
              "watchdog bo0 alloc");
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo1) == LITENPU_OK,
              "watchdog bo1 alloc");
        litenpu_binding_init(&bt0);
        litenpu_binding_init(&bt1);
        CHECK(litenpu_binding_set_bo(&bt0, (uint8_t)LITENPU_SPACE_ARENA, bo0) == LITENPU_OK,
              "watchdog bind bo0");
        CHECK(litenpu_binding_set_bo(&bt1, (uint8_t)LITENPU_SPACE_ARENA, bo1) == LITENPU_OK,
              "watchdog bind bo1");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        probe_make_marker_nop(&desc, PROBE_MARKER_WATCHDOG_0);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt0, &opts, &f0);
        CHECK(rc == LITENPU_OK, "watchdog submit core0");
        opts.preferred_core = 1u;
        probe_make_marker_nop(&desc, PROBE_MARKER_WATCHDOG_1);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt1, &opts, &f1);
        CHECK(rc == LITENPU_OK, "watchdog submit core1");
        CHECK_EQ_U32(bo0->pin_count, 1u, "watchdog core0 bo pinned");
        CHECK_EQ_U32(bo1->pin_count, 1u, "watchdog core1 bo pinned");

        CHECK_EQ_I32(litenpu_wait(dev, f0, PROBE_WATCHDOG_TIMEOUT_MS),
                     LITENPU_ERR_HAL_TIMEOUT, "watchdog stalled wait timeout");
        CHECK_EQ_U32(bo0->pin_count, 0u, "watchdog reset releases core0 pin");
        CHECK_EQ_U32(bo1->pin_count, 1u, "watchdog reset keeps core1 pin");
        CHECK(litenpu_bo_free(dev, bo0) == LITENPU_OK, "watchdog free core0 bo");
        CHECK(litenpu_bo_free(dev, bo1) == LITENPU_ERR_BUSY, "watchdog core1 bo still busy");
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "watchdog sched stats");
        CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "watchdog dev stats");
        CHECK_EQ_U32(ss.total_watchdog_resets, 1u, "watchdog total resets");
        CHECK_EQ_U32(ss.cores[0].watchdog_resets, 1u, "watchdog core0 resets");
        CHECK_EQ_U32(ss.cores[1].watchdog_resets, 0u, "watchdog core1 resets zero");
        CHECK_EQ_U32(ss.cores[0].reset_epoch, 1u, "watchdog core0 epoch increments");
        CHECK_EQ_U32(ss.cores[1].reset_epoch, 0u, "watchdog core1 epoch unchanged");
        CHECK(ss.cores[0].dma_timeout_count >= 1u, "watchdog core0 timeout counter");
        CHECK_EQ_U32(ss.cores[1].dma_timeout_count, 0u, "watchdog core1 timeout counter zero");
        CHECK(ss.cores[0].failed_jobs >= 1u, "watchdog core0 failed job retired");
        CHECK_EQ_U64(ss.cores[1].failed_jobs, 0u, "watchdog core1 failed zero");
        CHECK_EQ_U64(ss.cores[1].completed_jobs, 0u, "watchdog core1 not completed yet");
        CHECK_EQ_I32(litenpu_poll(dev, f0), LITENPU_ERR_HAL_TIMEOUT,
                     "watchdog poll returns timeout error");
        CHECK_EQ_I32(litenpu_wait(dev, f0, PROBE_WAIT_LONG_MS), LITENPU_ERR_HAL_TIMEOUT,
                     "watchdog repeated wait returns timeout error");
        CHECK_EQ_I32(litenpu_poll(dev, f1), LITENPU_POLL_PENDING,
                     "watchdog core1 job unaffected pending");
        wrap_release_core(&w, 1u);
        CHECK(litenpu_wait(dev, f1, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "watchdog core1 job completes");
        CHECK_EQ_U32(bo1->pin_count, 0u, "watchdog core1 completion unpins");
        CHECK(litenpu_bo_free(dev, bo1) == LITENPU_OK, "watchdog core1 free bo");
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "watchdog final stats");
        CHECK_EQ_U64(ss.cores[1].completed_jobs, 1u, "watchdog core1 completed");
        CHECK_EQ_U32(ss.cores[0].reset_epoch, 1u, "watchdog core0 epoch stable");
        close_wrap_device(dev, inner);
    }

    /* B. Explicit soft reset core0 retires co-resident core0 jobs/pins, core1 unaffected. */
    dev = NULL;
    inner = NULL;
    {
        litenpu_bo_t *bo_a = NULL;
        litenpu_bo_t *bo_b = NULL;
        litenpu_bo_t *bo_c = NULL;
        litenpu_binding_table_t bt_a;
        litenpu_binding_table_t bt_b;
        litenpu_binding_table_t bt_c;
        litenpu_fence_t fa;
        litenpu_fence_t fb;
        litenpu_fence_t fc;
        litenpu_sched_stats_t ss;

        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_TWO,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open soft reset device");
        wrap_hold_core(&w, 0u, true);
        wrap_hold_core(&w, 1u, true);
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo_a) == LITENPU_OK,
              "reset bo_a alloc");
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo_b) == LITENPU_OK,
              "reset bo_b alloc");
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo_c) == LITENPU_OK,
              "reset bo_c alloc");
        litenpu_binding_init(&bt_a);
        litenpu_binding_init(&bt_b);
        litenpu_binding_init(&bt_c);
        CHECK(litenpu_binding_set_bo(&bt_a, (uint8_t)LITENPU_SPACE_ARENA, bo_a) == LITENPU_OK,
              "reset bind bo_a");
        CHECK(litenpu_binding_set_bo(&bt_b, (uint8_t)LITENPU_SPACE_ARENA, bo_b) == LITENPU_OK,
              "reset bind bo_b");
        CHECK(litenpu_binding_set_bo(&bt_c, (uint8_t)LITENPU_SPACE_ARENA, bo_c) == LITENPU_OK,
              "reset bind bo_c");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        probe_make_marker_nop(&desc, PROBE_MARKER_RESET_BASE);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt_a, &opts, &fa);
        CHECK(rc == LITENPU_OK, "reset submit core0 job a");
        probe_make_marker_nop(&desc, PROBE_MARKER_RESET_BASE + 1u);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt_b, &opts, &fb);
        CHECK(rc == LITENPU_OK, "reset submit core0 job b");
        opts.preferred_core = 1u;
        probe_make_marker_nop(&desc, PROBE_MARKER_RESET_BASE + 2u);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt_c, &opts, &fc);
        CHECK(rc == LITENPU_OK, "reset submit core1 job c");
        CHECK_EQ_U32(dev->cores[0].active_jobs, 2u, "reset core0 has two active jobs");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 1u, "reset core1 has one active job");
        CHECK_EQ_U32(bo_a->pin_count, 1u, "reset bo_a pinned");
        CHECK_EQ_U32(bo_b->pin_count, 1u, "reset bo_b pinned");
        CHECK_EQ_U32(bo_c->pin_count, 1u, "reset bo_c pinned");

        CHECK(litenpu_soft_reset_core(dev, 0u) == LITENPU_OK, "soft reset core0 ok");
        CHECK_EQ_I32(litenpu_poll(dev, fa), LITENPU_ERR_CORE_RESET,
                     "reset core0 job a poll core reset");
        CHECK_EQ_I32(litenpu_wait(dev, fa, PROBE_WAIT_LONG_MS), LITENPU_ERR_CORE_RESET,
                     "reset core0 job a wait core reset");
        CHECK_EQ_I32(litenpu_poll(dev, fb), LITENPU_ERR_CORE_RESET,
                     "reset core0 job b poll core reset");
        CHECK_EQ_I32(litenpu_wait(dev, fb, PROBE_WAIT_SHORT_MS), LITENPU_ERR_CORE_RESET,
                     "reset core0 job b wait core reset");
        CHECK_EQ_U32(bo_a->pin_count, 0u, "reset releases job a pin");
        CHECK_EQ_U32(bo_b->pin_count, 0u, "reset releases job b pin");
        CHECK(litenpu_bo_free(dev, bo_a) == LITENPU_OK, "reset free bo_a");
        CHECK(litenpu_bo_free(dev, bo_b) == LITENPU_OK, "reset free bo_b");
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "reset sched stats");
        CHECK_EQ_U32(ss.cores[0].reset_epoch, 1u, "reset core0 epoch increments");
        CHECK_EQ_U32(ss.cores[0].watchdog_resets, 0u, "explicit reset not watchdog");
        CHECK_EQ_U32(ss.total_watchdog_resets, 0u, "explicit reset total watchdog zero");
        CHECK_EQ_U64(ss.cores[0].failed_jobs, 2u, "reset core0 failed jobs");
        CHECK_EQ_U32(dev->cores[0].active_jobs, 0u, "reset core0 active jobs cleared");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 1u, "reset core1 active job unaffected");
        CHECK_EQ_U32(bo_c->pin_count, 1u, "reset core1 pin unaffected");
        CHECK_EQ_I32(litenpu_poll(dev, fc), LITENPU_POLL_PENDING,
                     "reset core1 job pending unaffected");
        CHECK_EQ_U32(ss.cores[1].reset_epoch, 0u, "reset core1 epoch unchanged");
        CHECK_EQ_I32(litenpu_soft_reset_core(dev, PROBE_CORES_TWO), LITENPU_ERR_INVALID_ARG,
                     "soft reset bad core rejected");
        wrap_release_core(&w, 1u);
        CHECK(litenpu_wait(dev, fc, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "reset core1 job completes");
        CHECK_EQ_U32(bo_c->pin_count, 0u, "reset core1 completion unpins");
        CHECK(litenpu_bo_free(dev, bo_c) == LITENPU_OK, "reset free bo_c");
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "reset final stats");
        CHECK_EQ_U64(ss.cores[1].completed_jobs, 1u, "reset core1 completed job");
        CHECK_EQ_U64(ss.cores[0].completed_jobs, 0u, "reset core0 no completed jobs");
        close_wrap_device(dev, inner);
    }

    /* C. Explicit core reset discards queued deferred job and releases its pin. */
    dev = NULL;
    inner = NULL;
    {
        litenpu_bo_t *bo_d = NULL;
        litenpu_binding_table_t bt_d;
        litenpu_fence_t filler_fence;
        litenpu_fence_t fd;
        litenpu_sched_stats_t ss;

        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
              "open deferred reset device");
        CHECK(probe_fill_ring_held(dev, &w, 0u, &filler_fence,
                                   PROBE_MARKER_FILLER_BASE) == 0,
              "deferred reset fill ring");
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo_d) == LITENPU_OK,
              "deferred reset bo alloc");
        litenpu_binding_init(&bt_d);
        CHECK(litenpu_binding_set_bo(&bt_d, (uint8_t)LITENPU_SPACE_ARENA, bo_d) == LITENPU_OK,
              "deferred reset bind bo");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        probe_make_marker_nop(&desc, PROBE_MARKER_DEFERRED_RESET);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt_d, &opts, &fd);
        CHECK(rc == LITENPU_OK, "deferred reset submit");
        CHECK_EQ_U32(dev->deferred_job_count, 1u, "deferred reset job queued");
        CHECK_EQ_U32(dev->cores[0].queued_descs, 1u, "deferred reset queued descs");
        CHECK_EQ_U32(bo_d->pin_count, 1u, "deferred reset pins bo");
        CHECK(litenpu_soft_reset_core(dev, 0u) == LITENPU_OK, "deferred reset core0 ok");
        CHECK_EQ_U32(dev->deferred_job_count, 0u, "deferred reset clears queue");
        CHECK_EQ_U32(dev->deferred_desc_used, 0u, "deferred reset clears desc staging");
        CHECK_EQ_U32(dev->cores[0].queued_descs, 0u, "deferred reset clears queued descs");
        CHECK_EQ_U32(dev->cores[0].sw_wptr, 0u, "deferred reset clears ring wptr");
        CHECK_EQ_U32(bo_d->pin_count, 0u, "deferred reset releases pin");
        CHECK(litenpu_bo_free(dev, bo_d) == LITENPU_OK, "deferred reset free bo");
        CHECK_EQ_I32(litenpu_poll(dev, fd), LITENPU_ERR_CORE_RESET,
                     "deferred reset poll core reset");
        CHECK_EQ_I32(litenpu_wait(dev, fd, PROBE_WAIT_SHORT_MS), LITENPU_ERR_CORE_RESET,
                     "deferred reset wait core reset");
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "deferred reset stats");
        CHECK_EQ_U32(ss.cores[0].reset_epoch, 1u, "deferred reset epoch increments");
        close_wrap_device(dev, inner);
    }
    return 0;
}

/* Case 10: Hardware Fault Injection Propagation & Error Mapping -------------------------------- */

static int probe_single_fault_mapping(
    uint32_t status_mask,
    int32_t  expected_rc,
    bool     expect_dma_err,
    bool     expect_timeout_err)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t fence;
    litenpu_sched_stats_t ss;
    litenpu_device_stats_t ds;
    int rc;

    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
          "open single fault device");
    wrap_hold_core(&w, 0u, true);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    probe_make_marker_nop(&desc, PROBE_MARKER_FAULT_BASE);
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
    CHECK(rc == LITENPU_OK, "single fault submit");
    CHECK(litenpu_mock_bctx_inject_error(w.inner_bctx, 0u, status_mask,
                                         PROBE_FAULT_TRIGGER_ZERO_DESCS) == LITENPU_OK,
          "single fault inject error");
    wrap_release_core(&w, 0u);
    CHECK_EQ_I32(litenpu_wait(dev, fence, PROBE_WAIT_SHORT_MS), expected_rc,
                 "single fault wait primary rc");
    /* Query fault telemetry immediately at detection, before any post-reset refresh. */
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "single fault sched stats");
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "single fault dev stats");
    CHECK_EQ_U32(ss.total_watchdog_resets, 1u, "single fault watchdog resets");
    CHECK_EQ_U32(ss.cores[0].watchdog_resets, 1u, "single fault core watchdog resets");
    CHECK_EQ_U32(ss.cores[0].reset_epoch, 1u, "single fault epoch increments");
    CHECK_EQ_U32(ss.cores[0].dma_err_count, expect_dma_err ? 1u : 0u,
                 "single fault dma err counter");
    CHECK_EQ_U32(ss.cores[0].dma_timeout_count, expect_timeout_err ? 1u : 0u,
                 "single fault timeout counter");
    CHECK_EQ_U32(ss.cores[0].cfg_err_count, 0u, "single fault cfg err counter zero");
    CHECK_EQ_U64(ss.cores[0].failed_jobs, 1u, "single fault failed jobs");
    CHECK_EQ_U64(ss.total_failed_jobs, 1u, "single fault total failed jobs");
    CHECK_EQ_U32(ds.active_jobs, 0u, "single fault active drained");
    CHECK(ss.cores[0].last_cmdq_status & LITENPU_CMDQ_STATUS_ERR,
          "single fault last cmdq status has ERR");
    if (expect_dma_err) {
        CHECK(ss.cores[0].last_cmdq_status & LITENPU_CMDQ_STATUS_DMA_ERR,
              "single fault dma err status bit");
    }
    if (expect_timeout_err) {
        CHECK(ss.cores[0].last_cmdq_status & LITENPU_CMDQ_STATUS_DMA_TIMEOUT,
              "single fault timeout status bit");
    }
    CHECK_EQ_I32(litenpu_poll(dev, fence), expected_rc, "single fault poll primary rc");
    close_wrap_device(dev, inner);
    return 0;
}

static int test_fault_injection_propagation(void)
{
    /* A. CFG fault after a completed job: prior job DONE, primary job HAL_CFG, co-resident CORE_RESET. */
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_bo_t *bo0 = NULL;
    litenpu_bo_t *bo1 = NULL;
    litenpu_bo_t *bo2 = NULL;
    litenpu_binding_table_t bt0;
    litenpu_binding_table_t bt1;
    litenpu_binding_table_t bt2;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_fence_t f0;
    litenpu_fence_t f1;
    litenpu_fence_t f2;
    litenpu_sched_stats_t ss;
    litenpu_device_stats_t ds;
    int rc;

    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
          "open fault propagation device");
    wrap_hold_core(&w, 0u, true);
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo0) == LITENPU_OK,
          "fault bo0 alloc");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo1) == LITENPU_OK,
          "fault bo1 alloc");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo2) == LITENPU_OK,
          "fault bo2 alloc");
    litenpu_binding_init(&bt0);
    litenpu_binding_init(&bt1);
    litenpu_binding_init(&bt2);
    CHECK(litenpu_binding_set_bo(&bt0, (uint8_t)LITENPU_SPACE_ARENA, bo0) == LITENPU_OK,
          "fault bind bo0");
    CHECK(litenpu_binding_set_bo(&bt1, (uint8_t)LITENPU_SPACE_ARENA, bo1) == LITENPU_OK,
          "fault bind bo1");
    CHECK(litenpu_binding_set_bo(&bt2, (uint8_t)LITENPU_SPACE_ARENA, bo2) == LITENPU_OK,
          "fault bind bo2");
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    probe_make_marker_nop(&desc, PROBE_MARKER_FAULT_BASE + 1u);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt0, &opts, &f0);
    CHECK(rc == LITENPU_OK, "fault submit job0");
    probe_make_marker_nop(&desc, PROBE_MARKER_FAULT_BASE + 2u);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt1, &opts, &f1);
    CHECK(rc == LITENPU_OK, "fault submit job1");
    probe_make_marker_nop(&desc, PROBE_MARKER_FAULT_BASE + 3u);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt2, &opts, &f2);
    CHECK(rc == LITENPU_OK, "fault submit job2");
    CHECK_EQ_U32(dev->cores[0].active_jobs, 3u, "fault three active jobs");
    CHECK_EQ_U32(dev->cores[0].sw_wptr, 3u * PROBE_BOUND_DESCS_PER_JOB,
                 "fault bound jobs emitted descs");
    CHECK_EQ_U32(bo0->pin_count, 1u, "fault bo0 pinned");
    CHECK_EQ_U32(bo1->pin_count, 1u, "fault bo1 pinned");
    CHECK_EQ_U32(bo2->pin_count, 1u, "fault bo2 pinned");
    CHECK(litenpu_mock_bctx_inject_error(
              w.inner_bctx, 0u, LITENPU_STATUS_CFG_ERR,
              PROBE_FAULT_TRIGGER_AFTER_TWO_DESCS) == LITENPU_OK,
          "fault inject cfg after two descs");
    wrap_release_core(&w, 0u);

    CHECK_EQ_I32(litenpu_poll(dev, f0), LITENPU_POLL_DONE,
                 "fault prior completed job poll done");
    /* Fault telemetry is observable at fault detection; later polls refresh last_cmdq_status. */
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "fault sched stats");
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "fault dev stats");
    CHECK_EQ_U64(ss.total_submitted_jobs, 3u, "fault submitted jobs");
    CHECK_EQ_U64(ss.total_completed_jobs, 1u, "fault completed jobs");
    CHECK_EQ_U64(ss.total_failed_jobs, 2u, "fault failed jobs");
    CHECK_EQ_U32(ss.total_watchdog_resets, 1u, "fault total watchdog resets");
    CHECK_EQ_U32(ss.cores[0].watchdog_resets, 1u, "fault core watchdog resets");
    CHECK_EQ_U32(ss.cores[0].cfg_err_count, 1u, "fault cfg err count");
    CHECK_EQ_U32(ss.cores[0].dma_err_count, 0u, "fault dma err count zero");
    CHECK_EQ_U32(ss.cores[0].dma_timeout_count, 0u, "fault timeout count zero");
    CHECK_EQ_U32(ss.cores[0].last_err_idx, PROBE_BOUND_DESCS_PER_JOB,
                 "fault err idx at job1 start");
    CHECK(ss.cores[0].last_cmdq_status & LITENPU_CMDQ_STATUS_ERR,
          "fault last cmdq status err");
    CHECK(ss.cores[0].last_cmdq_status & LITENPU_CMDQ_STATUS_CFG_ERR,
          "fault last cmdq status cfg err");
    CHECK_EQ_U32(ss.cores[0].reset_epoch, 1u, "fault epoch increments");
    CHECK_EQ_U32(ds.active_jobs, 0u, "fault device active drained");

    CHECK_EQ_I32(litenpu_poll(dev, f1), LITENPU_ERR_HAL_CFG,
                 "fault primary job poll HAL_CFG");
    CHECK_EQ_I32(litenpu_poll(dev, f2), LITENPU_ERR_CORE_RESET,
                 "fault co-resident job poll CORE_RESET");
    CHECK_EQ_I32(litenpu_wait(dev, f0, PROBE_WAIT_SHORT_MS), LITENPU_OK,
                 "fault prior completed job wait ok");
    CHECK_EQ_I32(litenpu_wait(dev, f1, PROBE_WAIT_SHORT_MS), LITENPU_ERR_HAL_CFG,
                 "fault primary job wait HAL_CFG");
    CHECK_EQ_I32(litenpu_wait(dev, f2, PROBE_WAIT_SHORT_MS), LITENPU_ERR_CORE_RESET,
                 "fault co-resident job wait CORE_RESET");
    CHECK_EQ_U32(bo0->pin_count, 0u, "fault bo0 unpinned");
    CHECK_EQ_U32(bo1->pin_count, 0u, "fault bo1 unpinned");
    CHECK_EQ_U32(bo2->pin_count, 0u, "fault bo2 unpinned");
    CHECK(litenpu_bo_free(dev, bo0) == LITENPU_OK, "fault free bo0");
    CHECK(litenpu_bo_free(dev, bo1) == LITENPU_OK, "fault free bo1");
    CHECK(litenpu_bo_free(dev, bo2) == LITENPU_OK, "fault free bo2");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "fault final sched stats");
    CHECK_EQ_U64(ss.total_completed_jobs, 1u, "fault final completed jobs");
    CHECK_EQ_U64(ss.total_failed_jobs, 2u, "fault final failed jobs");
    CHECK_EQ_U32(ss.cores[0].watchdog_resets, 1u, "fault final watchdog resets");
    CHECK_EQ_U32(ss.cores[0].cfg_err_count, 1u, "fault final cfg err count");
    close_wrap_device(dev, inner);

    /* B. Primary error mapping for DMA_ERR and DMA_TIMEOUT faults. */
    CHECK(probe_single_fault_mapping(
              LITENPU_STATUS_DMA_ERR, LITENPU_ERR_HAL_DMA, true, false) == 0,
          "dma error mapping");
    CHECK(probe_single_fault_mapping(
              LITENPU_STATUS_DMA_TIMEOUT, LITENPU_ERR_HAL_TIMEOUT, false, true) == 0,
          "dma timeout mapping");
    return 0;
}

/* Case 11: Static Pool Configuration Runtime Exhaustion & Rollback ----------------------------- */

static int test_static_pool_config_and_job_table_rollback(void)
{
    litenpu_device_cfg_t cfg;
    litenpu_device_cfg_t bad_cfg;
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_bo_t *bos[PROBE_STATIC_BO_SLOTS];
    litenpu_bo_t *extra = NULL;
    uint32_t i;
    int rc;

    litenpu_device_cfg_init_default(&cfg);
    cfg.pools.device_storage = (void *)g_probe_dev_storage;
    cfg.pools.device_storage_bytes = sizeof(g_probe_dev_storage);
    cfg.pools.bo_slots = g_probe_bo_slots;
    cfg.pools.bo_slot_cap = PROBE_STATIC_BO_SLOTS;
    cfg.pools.job_slots = g_probe_job_slots;
    cfg.pools.job_slot_cap = PROBE_STATIC_JOB_SLOTS;
    cfg.pools.cmdq_ring_host[0] = g_probe_ring;
    cfg.pools.cmdq_ring_dev_addrs[0] = PROBE_STATIC_RING_DMA_BASE;
    cfg.pools.cmdq_ring_order = PROBE_RING_ORDER_PROBE;

    bad_cfg = cfg;
    bad_cfg.pools.device_storage_bytes = PROBE_TOO_SMALL_STORAGE_BYTES;
    rc = open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                          PROBE_RING_ORDER_PROBE, &bad_cfg);
    CHECK_EQ_I32(rc, LITENPU_ERR_ARENA_TOO_SMALL, "static device storage too small rejected");
    CHECK(dev == NULL && inner == NULL, "static too small open cleans up");

    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
          "open static pool device");
    CHECK(dev->bo_slots == g_probe_bo_slots && dev->bo_slot_cap == PROBE_STATIC_BO_SLOTS,
          "static bo pool bound");
    CHECK(dev->job_slots == g_probe_job_slots && dev->job_slot_cap == PROBE_STATIC_JOB_SLOTS,
          "static job slot pool bound");
    CHECK(dev->cores[0].ring_host == g_probe_ring &&
          dev->cores[0].ring_is_static_pool &&
          dev->cores[0].ring_order == PROBE_RING_ORDER_PROBE &&
          dev->cores[0].ring_size == PROBE_RING_SIZE_PROBE,
          "static ring pool bound");
    CHECK(!dev->bo_pools_dynamic && !dev->job_slots_dynamic && !dev->deferred_dynamic,
          "static pools are non-dynamic");
    CHECK((uintptr_t)dev >= (uintptr_t)g_probe_dev_storage &&
          (uintptr_t)dev < (uintptr_t)g_probe_dev_storage + sizeof(g_probe_dev_storage),
          "device object from static device storage");

    for (i = 0u; i < PROBE_STATIC_BO_SLOTS; ++i) {
        rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bos[i]);
        CHECK(rc == LITENPU_OK && bos[i] != NULL, "static bo pool fill alloc");
    }
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &extra);
    CHECK_EQ_I32(rc, LITENPU_ERR_POOL_EXHAUSTED, "static bo pool exhausted error");
    CHECK(extra == NULL, "static bo exhausted out null");
    CHECK(litenpu_bo_free(dev, bos[0]) == LITENPU_OK, "static bo free one");
    rc = litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &extra);
    CHECK(rc == LITENPU_OK && extra != NULL, "static bo allocation after free");
    CHECK(litenpu_bo_free(dev, extra) == LITENPU_OK, "static bo free extra");
    for (i = 1u; i < PROBE_STATIC_BO_SLOTS; ++i) {
        CHECK(litenpu_bo_free(dev, bos[i]) == LITENPU_OK, "static bo free rest");
    }

    {
        litenpu_bo_t *job_bos[PROBE_STATIC_JOB_SLOTS + 1u];
        litenpu_fence_t fences[PROBE_STATIC_JOB_SLOTS];
        litenpu_fence_t fail_fence;
        litenpu_binding_table_t bt;
        litenpu_submit_opts_t opts;
        litenpu_hw_tile_desc_t desc;
        litenpu_sched_stats_t before_ss;
        litenpu_sched_stats_t after_ss;
        litenpu_device_stats_t before_ds;
        litenpu_device_stats_t after_ds;
        uint32_t slots_before;
        uint32_t pin_sets_before;
        uint32_t swptr_before;

        for (i = 0u; i < PROBE_STATIC_JOB_SLOTS + 1u; ++i) {
            CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &job_bos[i]) ==
                  LITENPU_OK, "static job bo alloc");
        }
        wrap_hold_core(&w, 0u, true);
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        for (i = 0u; i < PROBE_STATIC_JOB_SLOTS; ++i) {
            litenpu_binding_init(&bt);
            CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, job_bos[i]) ==
                  LITENPU_OK, "static job bind bo");
            probe_make_marker_nop(&desc, PROBE_MARKER_STATIC_JOB_BASE + i);
            rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fences[i]);
            CHECK(rc == LITENPU_OK, "static job submit within table");
            CHECK_EQ_U32(job_bos[i]->pin_count, 1u, "static job pins bo");
        }
        CHECK_EQ_U32(dev->cores[0].active_jobs, PROBE_STATIC_JOB_SLOTS,
                     "static job table full active jobs");
        CHECK_EQ_U32(dev->cores[0].sw_wptr,
                     PROBE_STATIC_JOB_SLOTS * PROBE_BOUND_DESCS_PER_JOB,
                     "static job table full wptr");
        CHECK_EQ_U32(probe_count_in_use_job_slots(dev), PROBE_STATIC_JOB_SLOTS,
                     "static job table all slots in use");
        CHECK_EQ_U32(probe_count_used_pin_sets(dev), PROBE_STATIC_JOB_SLOTS,
                     "static job table all pin sets used");
        CHECK(litenpu_get_sched_stats(dev, &before_ss) == LITENPU_OK,
              "static job before sched stats");
        CHECK(litenpu_get_device_stats(dev, &before_ds) == LITENPU_OK,
              "static job before dev stats");
        slots_before = probe_count_in_use_job_slots(dev);
        pin_sets_before = probe_count_used_pin_sets(dev);
        swptr_before = dev->cores[0].sw_wptr;
        litenpu_binding_init(&bt);
        CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA,
                                     job_bos[PROBE_STATIC_JOB_SLOTS]) == LITENPU_OK,
              "static fail bind bo");
        memset(&fail_fence, 0, sizeof(fail_fence));
        probe_make_marker_nop(&desc, PROBE_MARKER_STATIC_FAIL);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fail_fence);
        CHECK_EQ_I32(rc, LITENPU_ERR_JOB_TABLE_FULL,
                     "static job table full deterministic error");
        CHECK(probe_fence_all_zero(&fail_fence), "static job table full fence untouched");
        CHECK_EQ_U32(job_bos[PROBE_STATIC_JOB_SLOTS]->pin_count, 0u,
                     "static job table full rollback unpins bo");
        CHECK(litenpu_bo_free(dev, job_bos[PROBE_STATIC_JOB_SLOTS]) == LITENPU_OK,
              "static fail free bo after rollback");
        CHECK_EQ_U32(dev->cores[0].sw_wptr, swptr_before,
                     "static job table full no ring mutation");
        CHECK_EQ_U32(probe_count_in_use_job_slots(dev), slots_before,
                     "static job table full slot rollback");
        CHECK_EQ_U32(probe_count_used_pin_sets(dev), pin_sets_before,
                     "static job table full pin set rollback");
        CHECK(litenpu_bo_free(dev, job_bos[0]) == LITENPU_ERR_BUSY,
              "static existing job pin busy");
        CHECK(litenpu_get_sched_stats(dev, &after_ss) == LITENPU_OK,
              "static job after sched stats");
        CHECK(litenpu_get_device_stats(dev, &after_ds) == LITENPU_OK,
              "static job after dev stats");
        CHECK_EQ_U64(after_ss.total_submitted_jobs, before_ss.total_submitted_jobs,
                     "static job table full submitted unchanged");
        CHECK_EQ_U64(after_ss.total_failed_jobs, before_ss.total_failed_jobs,
                     "static job table full failed unchanged");
        CHECK_EQ_U32(after_ds.active_jobs, before_ds.active_jobs,
                     "static job table full active unchanged");
        CHECK(litenpu_device_reset(dev) == LITENPU_OK, "static jobs reset cleanup");
        for (i = 0u; i < PROBE_STATIC_JOB_SLOTS; ++i) {
            CHECK_EQ_U32(job_bos[i]->pin_count, 0u, "static reset releases job pins");
            CHECK(litenpu_bo_free(dev, job_bos[i]) == LITENPU_OK,
                  "static reset frees job bo");
        }
    }
    close_wrap_device(dev, inner);
    return 0;
}

/* Case 12: Submission Validation Failures Leave No Partial State ------------------------------- */

static int test_submit_validation_rollback(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_hw_tile_desc_t gdesc;
    litenpu_cmd_graph_t graph;
    litenpu_binding_table_t bt;
    litenpu_binding_table_t bad_bt;
    litenpu_bo_t *bo = NULL;
    litenpu_fence_t fence;
    litenpu_sched_stats_t ss;
    litenpu_device_stats_t ds;
    int rc;

    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, NULL) == LITENPU_OK && dev != NULL,
          "open validation device");
    wrap_hold_core(&w, 0u, true);
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    probe_make_marker_nop(&desc, PROBE_MARKER_VALIDATION_BASE);
    memset(&fence, 0, sizeof(fence));

    CHECK_EQ_I32(litenpu_submit_descs(NULL, &desc, 1u, NULL, &opts, &fence),
                 LITENPU_ERR_NULL_PTR, "null dev rejected");
    CHECK_EQ_I32(litenpu_submit_descs(dev, NULL, 1u, NULL, &opts, &fence),
                 LITENPU_ERR_NULL_PTR, "null descs rejected");
    CHECK_EQ_I32(litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, NULL),
                 LITENPU_ERR_NULL_PTR, "null fence rejected");

    opts.priority = (litenpu_sched_prio_t)PROBE_INVALID_PRIORITY;
    CHECK_EQ_I32(litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence),
                 LITENPU_ERR_INVALID_ARG, "invalid priority rejected");
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;

    litenpu_binding_init(&bad_bt);
    bad_bt.valid_mask = (uint8_t)PROBE_INVALID_BINDING_VALID_MASK;
    CHECK_EQ_I32(litenpu_submit_descs(dev, &desc, 1u, &bad_bt, &opts, &fence),
                 LITENPU_ERR_INVALID_ARG, "invalid binding valid mask rejected");

    opts.preferred_core = PROBE_CORES_ONE;
    CHECK_EQ_I32(litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence),
                 LITENPU_ERR_INVALID_ARG, "invalid preferred core rejected");
    opts.preferred_core = 0u;

    litenpu_binding_init(&bt);
    CHECK_EQ_I32(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ONCHIP, NULL),
                 LITENPU_ERR_NULL_PTR, "binding null bo rejected");
    CHECK_EQ_I32(litenpu_binding_set_addr(&bt, (uint8_t)LITENPU_SPACE_ONCHIP, PROBE_BO_BYTES),
                 LITENPU_ERR_INVALID_ARG, "binding invalid space rejected");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo) == LITENPU_OK,
          "validation bo alloc");
    CHECK_EQ_I32(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ONCHIP, bo),
                 LITENPU_ERR_INVALID_ARG, "binding valid bo invalid space rejected");
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
          "validation stale bind bo");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "validation free bo");
    CHECK_EQ_I32(litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence),
                 LITENPU_ERR_INVALID_ARG, "stale freed bo binding rejected");

    probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_VALIDATION_BASE + 1u,
                            0u, 0u, false);
    CHECK_EQ_I32(litenpu_submit_graph(dev, &graph, NULL, &opts, &fence),
                 LITENPU_ERR_INVALID_ARG, "unfinalized graph rejected");

    probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_VALIDATION_BASE + 2u,
                            0u, (1u << LITENPU_SPACE_ARENA), true);
    CHECK_EQ_I32(litenpu_submit_graph(dev, &graph, NULL, &opts, &fence),
                 LITENPU_ERR_INVALID_ARG, "unbound graph space rejected");

    {
        litenpu_graph_reloc_t reloc;
        memset(&reloc, 0, sizeof(reloc));
        reloc.desc_index = PROBE_INVALID_RELOC_DESC_INDEX;
        reloc.space_id = (uint8_t)LITENPU_SPACE_ARENA;
        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_VALIDATION_BASE + 3u,
                                0u, 0u, true);
        graph.relocs = &reloc;
        graph.num_relocs = 1u;
        graph.max_relocs = 1u;
        CHECK_EQ_I32(litenpu_submit_graph(dev, &graph, NULL, &opts, &fence),
                     LITENPU_ERR_INVALID_ARG, "invalid graph reloc rejected");
    }

    probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_VALIDATION_BASE + 4u,
                            PROBE_FEAT_UNSUPPORTED_BIT, 0u, true);
    CHECK_EQ_I32(litenpu_submit_graph(dev, &graph, NULL, &opts, &fence),
                 LITENPU_ERR_HW_CAPS_MISMATCH, "graph feature mismatch rejected");

    CHECK(probe_fence_all_zero(&fence), "validation failures leave fence untouched");
    CHECK_EQ_U32(dev->cores[0].sw_wptr, 0u, "validation failures leave ring untouched");
    CHECK_EQ_U32(dev->deferred_job_count, 0u, "validation failures leave deferred untouched");
    CHECK_EQ_U32(dev->cores[0].queued_descs, 0u, "validation failures leave queued untouched");
    CHECK_EQ_U32(probe_count_in_use_job_slots(dev), 0u,
                 "validation failures leave no job slot");
    CHECK_EQ_U32(probe_count_used_pin_sets(dev), 0u,
                 "validation failures leave no pin set");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "validation sched stats");
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "validation dev stats");
    CHECK_EQ_U64(ss.total_submitted_jobs, 0u, "validation no submitted jobs");
    CHECK_EQ_U64(ss.total_completed_jobs, 0u, "validation no completed jobs");
    CHECK_EQ_U64(ss.total_failed_jobs, 0u, "validation no failed jobs");
    CHECK_EQ_U64(ss.cores[0].submitted_jobs, 0u, "validation no core submitted");
    CHECK_EQ_U64(ss.cores[0].submitted_descs, 0u, "validation no core descs");
    CHECK_EQ_U64(ss.cores[0].poll_checks, 0u, "validation no poll checks");
    CHECK_EQ_U32(ds.active_jobs, 0u, "validation no active jobs");

    probe_make_marker_nop(&desc, PROBE_MARKER_VALIDATION_BASE + 10u);
    memset(&fence, 0, sizeof(fence));
    rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
    CHECK(rc == LITENPU_OK, "validation clean state allows valid submit");
    wrap_release_core(&w, 0u);
    CHECK(litenpu_wait(dev, fence, PROBE_WAIT_LONG_MS) == LITENPU_OK,
          "validation valid submit completes");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "validation final stats");
    CHECK_EQ_U64(ss.total_completed_jobs, 1u, "validation valid submit completed");
    close_wrap_device(dev, inner);
    return 0;
}

/* Case 13: Cancelled/Faulted Fence Outcome Retention & Deterministic Stale-Handle Rejection -- */

static int test_fence_outcome_retention_and_reuse(void)
{
    /* A. Deferred cancel outcome retained until observed; forced slot reuse invalidates handle. */
    {
        static litenpu_sched_job_slot_t slots[PROBE_RETENTION_POOL_SLOTS];
        litenpu_device_t *dev = NULL;
        wrap_ctx_t w;
        void *inner = NULL;
        litenpu_device_cfg_t cfg;
        litenpu_submit_opts_t opts;
        litenpu_hw_tile_desc_t desc;
        litenpu_binding_table_t bt1;
        litenpu_binding_table_t bt2;
        litenpu_bo_t *bo1 = NULL;
        litenpu_bo_t *bo2 = NULL;
        litenpu_fence_t filler_fence;
        litenpu_fence_t f_cancel;
        litenpu_fence_t f_new;
        litenpu_fence_t bad;
        litenpu_sched_job_slot_t *old_slot;
        uint32_t old_idx;
        int rc;

        litenpu_device_cfg_init_default(&cfg);
        cfg.pools.job_slots = slots;
        cfg.pools.job_slot_cap = PROBE_RETENTION_POOL_SLOTS;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
              "open retention cancel device");
        CHECK(dev->job_slots == slots && dev->job_slot_cap == PROBE_RETENTION_POOL_SLOTS &&
              !dev->job_slots_dynamic,
              "retention cancel static job pool bound");
        CHECK(probe_fill_ring_held(dev, &w, 0u, &filler_fence,
                                   PROBE_MARKER_FILLER_BASE) == 0,
              "retention cancel fill ring");
        CHECK_EQ_U32(probe_count_in_use_job_slots(dev), PROBE_RING_USABLE_PROBE,
                     "retention cancel ring filler slots in use");

        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo1) == LITENPU_OK,
              "retention cancel bo1 alloc");
        litenpu_binding_init(&bt1);
        CHECK(litenpu_binding_set_bo(&bt1, (uint8_t)LITENPU_SPACE_ARENA, bo1) == LITENPU_OK,
              "retention cancel bind bo1");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        probe_make_marker_nop(&desc, PROBE_MARKER_RETENTION_BASE);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt1, &opts, &f_cancel);
        CHECK(rc == LITENPU_OK, "retention cancel submit deferred target");
        CHECK_EQ_U32(dev->deferred_job_count, 1u, "retention cancel deferred queued");
        CHECK_EQ_U32(bo1->pin_count, 1u, "retention cancel target pins bo1");
        CHECK_EQ_U32(probe_count_in_use_job_slots(dev), PROBE_RETENTION_POOL_SLOTS,
                     "retention cancel all static slots in use");
        CHECK(f_cancel.reserved > 0u && f_cancel.reserved <= PROBE_RETENTION_POOL_SLOTS,
              "retention cancel slot hint valid");
        old_idx = f_cancel.reserved - 1u;
        old_slot = &dev->job_slots[old_idx];
        CHECK(old_slot->job_id == f_cancel.job_id && old_slot->in_use == 1u,
              "retention cancel slot maps to target job");

        CHECK(litenpu_sched_cancel(dev, f_cancel) == LITENPU_OK,
              "retention cancel deferred target ok");
        CHECK_EQ_U32(bo1->pin_count, 0u, "retention cancel unpins bo1");
        CHECK(litenpu_bo_free(dev, bo1) == LITENPU_OK, "retention cancel free bo1");
        CHECK_EQ_I32(litenpu_sched_cancel(dev, f_cancel), LITENPU_ERR_JOB_NOT_FOUND,
                     "retention cancel double cancel not found");
        CHECK(old_slot->in_use == 1u && old_slot->job_id == f_cancel.job_id &&
              old_slot->status_rc == (int32_t)LITENPU_ERR_BUSY,
              "retention cancel unobserved outcome keeps slot");
        CHECK_EQ_I32(litenpu_poll(dev, f_cancel), LITENPU_ERR_BUSY,
                     "retention cancel poll cancelled busy");
        CHECK_EQ_I32(litenpu_wait(dev, f_cancel, PROBE_WAIT_SHORT_MS), LITENPU_ERR_BUSY,
                     "retention cancel wait cancelled busy");
        CHECK_EQ_I32(litenpu_poll(dev, f_cancel), LITENPU_ERR_BUSY,
                     "retention cancel poll repeated busy");
        CHECK(old_slot->in_use == 1u && old_slot->job_id == f_cancel.job_id,
              "retention cancel observed outcome retained before reuse");

        bad = f_cancel;
        bad.job_id += PROBE_UNKNOWN_JOB_ID_OFFSET;
        CHECK_EQ_I32(litenpu_poll(dev, bad), LITENPU_ERR_JOB_NOT_FOUND,
                     "retention unknown poll job not found");
        CHECK_EQ_I32(litenpu_wait(dev, bad, PROBE_WAIT_SHORT_MS), LITENPU_ERR_JOB_NOT_FOUND,
                     "retention unknown wait job not found");

        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo2) == LITENPU_OK,
              "retention cancel bo2 alloc");
        litenpu_binding_init(&bt2);
        CHECK(litenpu_binding_set_bo(&bt2, (uint8_t)LITENPU_SPACE_ARENA, bo2) == LITENPU_OK,
              "retention cancel bind bo2");
        probe_make_marker_nop(&desc, PROBE_MARKER_RETENTION_BASE + 1u);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt2, &opts, &f_new);
        CHECK(rc == LITENPU_OK, "retention cancel submit reuse job");
        CHECK_EQ_U32(bo2->pin_count, 1u, "retention cancel reuse job pins bo2");
        CHECK_EQ_U32(f_new.reserved, f_cancel.reserved,
                     "retention cancel forced exact slot reuse");
        CHECK(dev->job_slots[old_idx].job_id == f_new.job_id &&
              dev->job_slots[old_idx].job_id != f_cancel.job_id,
              "retention cancel reused slot carries new job id");
        CHECK_EQ_I32(litenpu_poll(dev, f_cancel), LITENPU_ERR_JOB_NOT_FOUND,
                     "retention reused-slot old cancel poll not found");
        CHECK_EQ_I32(litenpu_wait(dev, f_cancel, PROBE_WAIT_SHORT_MS),
                     LITENPU_ERR_JOB_NOT_FOUND,
                     "retention reused-slot old cancel wait not found");
        CHECK_EQ_I32(litenpu_sched_cancel(dev, f_cancel), LITENPU_ERR_JOB_NOT_FOUND,
                     "retention reused-slot old cancel not found");
        CHECK_EQ_I32(litenpu_poll(dev, f_new), LITENPU_POLL_PENDING,
                     "retention reuse job pending");
        CHECK(litenpu_sched_cancel(dev, f_new) == LITENPU_OK,
              "retention reuse job cancel ok");
        CHECK_EQ_U32(bo2->pin_count, 0u, "retention reuse cancel unpins bo2");
        CHECK(litenpu_bo_free(dev, bo2) == LITENPU_OK, "retention reuse free bo2");
        CHECK_EQ_I32(litenpu_poll(dev, f_new), LITENPU_ERR_BUSY,
                     "retention reuse job cancelled busy");
        CHECK(litenpu_device_reset(dev) == LITENPU_OK, "retention cancel reset cleanup");
        close_wrap_device(dev, inner);
    }

    /* B. Fault outcome retained while other slot recycles, then stale after forced reuse. */
    {
        static litenpu_sched_job_slot_t slots[PROBE_FAULT_RETENTION_SLOTS];
        litenpu_device_t *dev = NULL;
        wrap_ctx_t w;
        void *inner = NULL;
        litenpu_device_cfg_t cfg;
        litenpu_submit_opts_t opts;
        litenpu_hw_tile_desc_t desc;
        litenpu_binding_table_t bt_fault;
        litenpu_binding_table_t bt_other;
        litenpu_bo_t *bo_fault = NULL;
        litenpu_bo_t *bo_other = NULL;
        litenpu_fence_t f_fault;
        litenpu_fence_t f_other;
        litenpu_fence_t f_new1;
        litenpu_fence_t f_new2;
        uint32_t fault_idx;
        int rc;

        litenpu_device_cfg_init_default(&cfg);
        cfg.pools.job_slots = slots;
        cfg.pools.job_slot_cap = PROBE_FAULT_RETENTION_SLOTS;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
              "open fault retention device");
        wrap_hold_core(&w, 0u, true);
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo_fault) == LITENPU_OK,
              "fault retention bo_fault alloc");
        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo_other) == LITENPU_OK,
              "fault retention bo_other alloc");
        litenpu_binding_init(&bt_fault);
        litenpu_binding_init(&bt_other);
        CHECK(litenpu_binding_set_bo(&bt_fault, (uint8_t)LITENPU_SPACE_ARENA, bo_fault) ==
              LITENPU_OK, "fault retention bind bo_fault");
        CHECK(litenpu_binding_set_bo(&bt_other, (uint8_t)LITENPU_SPACE_ARENA, bo_other) ==
              LITENPU_OK, "fault retention bind bo_other");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        probe_make_marker_nop(&desc, PROBE_MARKER_RETENTION_BASE + 10u);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt_fault, &opts, &f_fault);
        CHECK(rc == LITENPU_OK, "fault retention submit primary faulty job");
        probe_make_marker_nop(&desc, PROBE_MARKER_RETENTION_BASE + 11u);
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt_other, &opts, &f_other);
        CHECK(rc == LITENPU_OK, "fault retention submit co-resident job");
        CHECK_EQ_U32(bo_fault->pin_count, 1u, "fault retention bo_fault pinned");
        CHECK_EQ_U32(bo_other->pin_count, 1u, "fault retention bo_other pinned");
        fault_idx = f_fault.reserved - 1u;
        CHECK(f_fault.reserved > 0u && f_fault.reserved <= PROBE_FAULT_RETENTION_SLOTS &&
              dev->job_slots[fault_idx].job_id == f_fault.job_id,
              "fault retention primary slot tracked");
        CHECK(litenpu_mock_bctx_inject_error(
                  w.inner_bctx, 0u, LITENPU_STATUS_CFG_ERR,
                  PROBE_FAULT_TRIGGER_ZERO_DESCS) == LITENPU_OK,
              "fault retention inject cfg fault");
        wrap_release_core(&w, 0u);
        CHECK_EQ_I32(litenpu_poll(dev, f_other), LITENPU_ERR_CORE_RESET,
                     "fault retention co-resident poll core reset");
        CHECK_EQ_U32(bo_fault->pin_count, 0u, "fault retention bo_fault unpinned");
        CHECK_EQ_U32(bo_other->pin_count, 0u, "fault retention bo_other unpinned");
        CHECK(litenpu_bo_free(dev, bo_fault) == LITENPU_OK, "fault retention free bo_fault");
        CHECK(litenpu_bo_free(dev, bo_other) == LITENPU_OK, "fault retention free bo_other");
        CHECK(dev->job_slots[fault_idx].in_use == 1u &&
              dev->job_slots[fault_idx].job_id == f_fault.job_id &&
              dev->job_slots[fault_idx].status_rc == (int32_t)LITENPU_ERR_HAL_CFG,
              "fault retention unobserved primary outcome kept");

        probe_make_marker_nop(&desc, PROBE_MARKER_RETENTION_BASE + 12u);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f_new1);
        CHECK(rc == LITENPU_OK, "fault retention submit recycled-slot job");
        CHECK_EQ_U32(f_new1.reserved, f_other.reserved,
                     "fault retention recycles observed co-resident slot only");
        CHECK(dev->job_slots[fault_idx].job_id == f_fault.job_id,
              "fault retention new submit preserves unobserved fault slot");

        CHECK_EQ_I32(litenpu_poll(dev, f_fault), LITENPU_ERR_HAL_CFG,
                     "fault retention primary poll hal_cfg");
        CHECK_EQ_I32(litenpu_wait(dev, f_fault, PROBE_WAIT_SHORT_MS), LITENPU_ERR_HAL_CFG,
                     "fault retention primary wait hal_cfg");
        CHECK(litenpu_wait(dev, f_new1, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "fault retention recycled-slot job completes");

        probe_make_marker_nop(&desc, PROBE_MARKER_RETENTION_BASE + 13u);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f_new2);
        CHECK(rc == LITENPU_OK, "fault retention submit forced fault-slot reuse");
        CHECK_EQ_U32(f_new2.reserved, f_fault.reserved,
                     "fault retention forced exact fault slot reuse");
        CHECK(dev->job_slots[fault_idx].job_id == f_new2.job_id,
              "fault retention fault slot overwritten by new job");
        CHECK_EQ_I32(litenpu_poll(dev, f_fault), LITENPU_ERR_JOB_NOT_FOUND,
                     "fault retention reused-slot old fault poll not found");
        CHECK_EQ_I32(litenpu_wait(dev, f_fault, PROBE_WAIT_SHORT_MS),
                     LITENPU_ERR_JOB_NOT_FOUND,
                     "fault retention reused-slot old fault wait not found");
        CHECK(litenpu_wait(dev, f_new2, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "fault retention reused fault slot job completes");
        close_wrap_device(dev, inner);
    }

    /* C. Slot allocation still progresses across repeated reuse under static pool capacity. */
    {
        static litenpu_sched_job_slot_t slots[PROBE_PROGRESS_POOL_SLOTS];
        litenpu_device_t *dev = NULL;
        wrap_ctx_t w;
        void *inner = NULL;
        litenpu_device_cfg_t cfg;
        litenpu_submit_opts_t opts;
        litenpu_hw_tile_desc_t desc;
        litenpu_fence_t fence;
        litenpu_sched_stats_t ss;
        uint32_t i;
        int rc;

        litenpu_device_cfg_init_default(&cfg);
        cfg.pools.job_slots = slots;
        cfg.pools.job_slot_cap = PROBE_PROGRESS_POOL_SLOTS;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                               PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
              "open slot progression device");
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        for (i = 0u; i < PROBE_PROGRESS_JOBS; ++i) {
            probe_make_marker_nop(&desc, PROBE_MARKER_RETENTION_BASE + 20u + i);
            rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &fence);
            CHECK(rc == LITENPU_OK, "slot progression submit within small pool");
            CHECK(litenpu_wait(dev, fence, PROBE_WAIT_LONG_MS) == LITENPU_OK,
                  "slot progression wait observed");
        }
        CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK,
              "slot progression sched stats");
        CHECK_EQ_U64(ss.total_submitted_jobs, PROBE_PROGRESS_JOBS,
                     "slot progression all jobs submitted");
        CHECK_EQ_U64(ss.total_completed_jobs, PROBE_PROGRESS_JOBS,
                     "slot progression all jobs completed");
        CHECK(litenpu_wait_idle(dev, 0u, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "slot progression idle");
        close_wrap_device(dev, inner);
    }
    return 0;
}

/* Case 14: max_inflight_dma_cores Placement Cap Edges (Preferred & Incompatible Active) ------- */

static int test_placement_cap_edges(void)
{
    /* A. Explicit preferred_core cannot activate another core beyond cap=1. */
    {
        litenpu_device_t *dev = NULL;
        wrap_ctx_t w;
        void *inner = NULL;
        litenpu_device_cfg_t cfg;
        litenpu_submit_opts_t opts;
        litenpu_hw_tile_desc_t desc;
        litenpu_binding_table_t bt;
        litenpu_bo_t *bo = NULL;
        litenpu_fence_t f0;
        litenpu_fence_t f1;
        litenpu_fence_t f2;
        litenpu_fence_t fail_fence;
        litenpu_sched_stats_t before_ss;
        litenpu_sched_stats_t after_ss;
        uint32_t i;
        int rc;

        litenpu_device_cfg_init_default(&cfg);
        cfg.max_inflight_dma_cores = 1u;
        CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_THREE,
                               PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
              "open cap preferred device");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_hold_core(&w, i, true);
        }
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 0u;
        probe_make_marker_nop(&desc, PROBE_MARKER_CAP_EDGE_BASE);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f0);
        CHECK(rc == LITENPU_OK, "cap preferred activate core0");
        CHECK_EQ_U32(f0.core_id, 0u, "cap preferred core0 selected");
        CHECK_EQ_U32(dev->cores[0].active_jobs, 1u, "cap preferred core0 active");

        CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo) == LITENPU_OK,
              "cap preferred bo alloc");
        litenpu_binding_init(&bt);
        CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
              "cap preferred bind bo");
        opts.preferred_core = 1u;
        probe_make_marker_nop(&desc, PROBE_MARKER_CAP_EDGE_BASE + 1u);
        memset(&fail_fence, 0, sizeof(fail_fence));
        CHECK(litenpu_get_sched_stats(dev, &before_ss) == LITENPU_OK,
              "cap preferred before stats");
        rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fail_fence);
        CHECK_EQ_I32(rc, LITENPU_ERR_BUSY,
                     "cap preferred inactive second core deterministic busy");
        CHECK(probe_fence_all_zero(&fail_fence), "cap preferred failure fence untouched");
        CHECK_EQ_U32(bo->pin_count, 0u, "cap preferred failure no pin");
        CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "cap preferred failure bo freeable");
        CHECK_EQ_U32(dev->cores[1].sw_wptr, 0u, "cap preferred inactive core1 untouched");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 0u, "cap preferred core1 not activated");
        CHECK_EQ_U32(dev->cores[2].sw_wptr, 0u, "cap preferred inactive core2 untouched");
        CHECK_EQ_U32(dev->cores[2].active_jobs, 0u, "cap preferred core2 not activated");
        CHECK_EQ_U32(probe_count_in_use_job_slots(dev), 1u,
                     "cap preferred failure no slot leak");
        CHECK_EQ_U32(probe_count_used_pin_sets(dev), 0u,
                     "cap preferred failure no pin set leak");
        CHECK(litenpu_get_sched_stats(dev, &after_ss) == LITENPU_OK,
              "cap preferred after stats");
        CHECK_EQ_U64(after_ss.total_submitted_jobs, before_ss.total_submitted_jobs,
                     "cap preferred failure no submit count");

        opts.preferred_core = 0u;
        probe_make_marker_nop(&desc, PROBE_MARKER_CAP_EDGE_BASE + 2u);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f1);
        CHECK(rc == LITENPU_OK, "cap preferred active core0 still admits");
        CHECK_EQ_U32(f1.core_id, 0u, "cap preferred active core0 selected");
        opts.preferred_core = LITENPU_CORE_ANY;
        probe_make_marker_nop(&desc, PROBE_MARKER_CAP_EDGE_BASE + 3u);
        rc = litenpu_submit_descs(dev, &desc, 1u, NULL, &opts, &f2);
        CHECK(rc == LITENPU_OK, "cap core_any routes to active core0");
        CHECK_EQ_U32(f2.core_id, 0u, "cap core_any selects active core0");
        CHECK_EQ_U32(dev->cores[0].active_jobs, 3u, "cap preferred core0 job count");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 0u, "cap preferred core1 remains idle");
        CHECK_EQ_U32(dev->cores[2].active_jobs, 0u, "cap preferred core2 remains idle");

        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_release_core(&w, i);
        }
        CHECK(litenpu_wait(dev, f0, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "cap preferred wait f0");
        CHECK(litenpu_wait(dev, f1, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "cap preferred wait f1");
        CHECK(litenpu_wait(dev, f2, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "cap preferred wait f2");
        close_wrap_device(dev, inner);
    }

    /* B. Active incompatible core consumes cap; compatible cores stay unactivated until freed. */
    {
        litenpu_device_t *dev = NULL;
        wrap_ctx_t w;
        void *inner = NULL;
        litenpu_device_cfg_t cfg;
        litenpu_submit_opts_t opts;
        litenpu_cmd_graph_t graph;
        litenpu_hw_tile_desc_t gdesc;
        litenpu_fence_t f_cnn;
        litenpu_fence_t f_tf;
        litenpu_fence_t fail_fence;
        litenpu_sched_stats_t before_ss;
        litenpu_sched_stats_t after_ss;
        uint32_t masks[LITENPU_MAX_CORES];
        uint32_t i;
        int rc;

        memset(masks, 0, sizeof(masks));
        masks[0] = LITENPU_FEAT_FULL;
        masks[1] = LITENPU_FEAT_CNN;
        masks[2] = LITENPU_FEAT_FULL;
        litenpu_device_cfg_init_default(&cfg);
        cfg.max_inflight_dma_cores = 1u;
        CHECK(open_wrap_device_ex(&dev, &w, &inner, PROBE_CORES_THREE,
                                  PROBE_RING_ORDER_PROBE, &cfg,
                                  (1u << 1), masks) == LITENPU_OK && dev != NULL,
              "open cap incompatible device");
        for (i = 0u; i < PROBE_CORES_THREE; ++i) {
            wrap_hold_core(&w, i, true);
        }
        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = 1u;
        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_CAP_EDGE_BASE + 10u,
                                LITENPU_FEAT_CNN, 0u, true);
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &f_cnn);
        CHECK(rc == LITENPU_OK, "cap incompatible activate cnn core1");
        CHECK_EQ_U32(f_cnn.core_id, 1u, "cap incompatible core1 selected");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 1u, "cap incompatible core1 active");

        opts.preferred_core = LITENPU_CORE_ANY;
        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_CAP_EDGE_BASE + 11u,
                                LITENPU_FEAT_TRANSFORMER, 0u, true);
        memset(&fail_fence, 0, sizeof(fail_fence));
        CHECK(litenpu_get_sched_stats(dev, &before_ss) == LITENPU_OK,
              "cap incompatible before stats");
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &fail_fence);
        CHECK_EQ_I32(rc, LITENPU_ERR_BUSY,
                     "cap incompatible active core deterministic busy");
        CHECK(probe_fence_all_zero(&fail_fence), "cap incompatible failure fence untouched");
        CHECK_EQ_U32(dev->cores[0].sw_wptr, 0u,
                     "cap incompatible compatible core0 not activated");
        CHECK_EQ_U32(dev->cores[0].active_jobs, 0u,
                     "cap incompatible core0 active jobs zero");
        CHECK_EQ_U32(dev->cores[2].sw_wptr, 0u,
                     "cap incompatible compatible core2 not activated");
        CHECK_EQ_U32(dev->cores[2].active_jobs, 0u,
                     "cap incompatible core2 active jobs zero");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 1u,
                     "cap incompatible active core unchanged");
        CHECK_EQ_U32(probe_count_in_use_job_slots(dev), 1u,
                     "cap incompatible failure no slot leak");
        CHECK(litenpu_get_sched_stats(dev, &after_ss) == LITENPU_OK,
              "cap incompatible after stats");
        CHECK_EQ_U64(after_ss.total_submitted_jobs, before_ss.total_submitted_jobs,
                     "cap incompatible failure no submit count");

        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_CAP_EDGE_BASE + 12u,
                                PROBE_FEAT_UNSUPPORTED_BIT, 0u, true);
        CHECK_EQ_I32(litenpu_submit_graph(dev, &graph, NULL, &opts, &fail_fence),
                     LITENPU_ERR_HW_CAPS_MISMATCH,
                     "cap incompatible no feature support mismatch");
        CHECK(probe_fence_all_zero(&fail_fence),
              "cap incompatible feature mismatch fence untouched");

        wrap_release_core(&w, 1u);
        CHECK(litenpu_wait(dev, f_cnn, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "cap incompatible cnn job completes");
        opts.preferred_core = LITENPU_CORE_ANY;
        probe_make_graph_single(&graph, &gdesc, PROBE_MARKER_CAP_EDGE_BASE + 13u,
                                LITENPU_FEAT_TRANSFORMER, 0u, true);
        rc = litenpu_submit_graph(dev, &graph, NULL, &opts, &f_tf);
        CHECK(rc == LITENPU_OK, "cap freed after active core retires");
        CHECK_EQ_U32(f_tf.core_id, 0u, "cap freed selects compatible core0");
        CHECK_EQ_U32(dev->cores[0].active_jobs, 1u, "cap freed core0 active");
        CHECK_EQ_U32(dev->cores[1].active_jobs, 0u, "cap freed core1 inactive");
        wrap_release_core(&w, 0u);
        CHECK(litenpu_wait(dev, f_tf, PROBE_WAIT_LONG_MS) == LITENPU_OK,
              "cap freed transformer job completes");
        close_wrap_device(dev, inner);
    }
    return 0;
}

/* Case 15: Watchdog Progress Baseline Refresh Then Stall Detection ----------------------------- */

static int test_timeout_watchdog_progress_stall(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_device_cfg_t cfg;
    litenpu_fence_t fence;
    litenpu_sched_stats_t ss;
    litenpu_device_stats_t ds;
    int rc;

    litenpu_device_cfg_init_default(&cfg);
    cfg.watchdog_stall_ms = PROBE_WATCHDOG_STALL_MS;
    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
          "open progress-stall device");
    wrap_hold_core(&w, 0u, true);
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo) == LITENPU_OK,
          "progress-stall bo alloc");
    litenpu_binding_init(&bt);
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
          "progress-stall bind bo");
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    probe_make_marker_nop(&desc, PROBE_MARKER_WATCHDOG_0);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence);
    CHECK(rc == LITENPU_OK, "progress-stall submit");

    /* First timeout: PERF_CYCLES advances on read -> progress, no watchdog reset. */
    CHECK_EQ_I32(litenpu_wait(dev, fence, PROBE_WAIT_SHORT_MS),
                 LITENPU_ERR_HAL_TIMEOUT, "progressing wait timeout");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "progressing stats");
    CHECK_EQ_U32(ss.total_watchdog_resets, 0u, "progressing no reset");
    CHECK_EQ_U32(ss.cores[0].dma_timeout_count, 0u, "progressing no dma timeout");
    CHECK_EQ_U32(ss.cores[0].reset_epoch, 0u, "progressing epoch stable");
    CHECK_EQ_U32(bo->pin_count, 1u, "progressing retains pin");

    /* Device stats also samples PERF_CYCLES (advancing the fake counter); the
     * cached watchdog baseline must stay synchronized with that observation so
     * the stale value cannot masquerade as progress on the stalled check. */
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "progressing dev stats");
    CHECK(ds.total_hw_cycles > 0ULL, "progressing dev stats hw cycles");
    CHECK_EQ_U32(dev->cores[0].wd_last_perf_cyc, w.fake_perf[0],
                 "stats syncs cached watchdog perf baseline");

    /* Freeze PERF_CYCLES: a job that made progress earlier must still trip the
     * progress-based watchdog once its stall window elapses. */
    w.progressing_mask &= ~1u;
    CHECK_EQ_I32(litenpu_wait(dev, fence, PROBE_WATCHDOG_TIMEOUT_MS),
                 LITENPU_ERR_HAL_TIMEOUT, "stalled-after-progress wait timeout");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "stalled stats");
    CHECK_EQ_U32(ss.total_watchdog_resets, 1u, "stalled watchdog reset total");
    CHECK_EQ_U32(ss.cores[0].watchdog_resets, 1u, "stalled core watchdog reset");
    CHECK_EQ_U32(ss.cores[0].reset_epoch, 1u, "stalled epoch increment");
    CHECK(ss.cores[0].dma_timeout_count >= 1u, "stalled dma timeout counter");
    CHECK(ss.cores[0].failed_jobs >= 1u, "stalled failed job retired");
    CHECK_EQ_U32(bo->pin_count, 0u, "stalled reset unpins bo");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "stalled free bo");
    CHECK_EQ_I32(litenpu_poll(dev, fence), LITENPU_ERR_HAL_TIMEOUT,
                 "stalled poll returns timeout");
    close_wrap_device(dev, inner);
    return 0;
}

/* Case 16: IRQ Wait Path Wakeup Accounting ----------------------------------------------------- */

static int test_wait_irq_wakeup(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_device_cfg_t cfg;
    litenpu_fence_t fence;
    litenpu_sched_stats_t ss;
    int rc;

    litenpu_device_cfg_init_default(&cfg);
    cfg.enable_irqs = true;
    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
          "open irq wait device");
    wrap_hold_core(&w, 0u, false);
    w.wait_irq_release_mask = 1u;
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo) == LITENPU_OK,
          "irq wait bo alloc");
    litenpu_binding_init(&bt);
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
          "irq wait bind bo");
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    probe_make_marker_nop(&desc, PROBE_MARKER_WATCHDOG_1);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence);
    CHECK(rc == LITENPU_OK, "irq wait submit");
    CHECK(litenpu_wait(dev, fence, PROBE_WAIT_LONG_MS) == LITENPU_OK,
          "irq wait completes after wake");
    CHECK(w.wait_irq_calls >= 1u, "irq wait hook invoked");
    CHECK(w.wait_irq_last_slice_ms > 0u && w.wait_irq_last_slice_ms <= PROBE_WAIT_LONG_MS,
          "irq wait slice bounded");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "irq wait stats");
    CHECK(ss.cores[0].irq_wakeups >= 1ULL, "irq wakeup counted");
    CHECK_EQ_U64(ss.cores[0].completed_jobs, 1u, "irq wait completed jobs");
    CHECK_EQ_U32(bo->pin_count, 0u, "irq wait unpins bo");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "irq wait free bo");
    close_wrap_device(dev, inner);
    return 0;
}

/* Case 17: Device Stats PERF Advance Then Stalled Wait Reset ----------------------------------- */

static int test_timeout_watchdog_stats_perf_stalled_reset(void)
{
    litenpu_device_t *dev = NULL;
    wrap_ctx_t w;
    void *inner = NULL;
    litenpu_bo_t *bo = NULL;
    litenpu_binding_table_t bt;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_device_cfg_t cfg;
    litenpu_fence_t fence;
    litenpu_device_stats_t ds;
    litenpu_sched_stats_t ss;
    int rc;

    litenpu_device_cfg_init_default(&cfg);
    cfg.watchdog_stall_ms = PROBE_WATCHDOG_STALL_MS;
    CHECK(open_wrap_device(&dev, &w, &inner, PROBE_CORES_ONE,
                           PROBE_RING_ORDER_PROBE, &cfg) == LITENPU_OK && dev != NULL,
          "open stats-stall device");
    wrap_hold_core(&w, 0u, true);
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_BO_BYTES, &bo) == LITENPU_OK,
          "stats-stall bo alloc");
    litenpu_binding_init(&bt);
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, bo) == LITENPU_OK,
          "stats-stall bind bo");
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = 0u;
    probe_make_marker_nop(&desc, PROBE_MARKER_WATCHDOG_2);
    rc = litenpu_submit_descs(dev, &desc, 1u, &bt, &opts, &fence);
    CHECK(rc == LITENPU_OK, "stats-stall submit");

    /* Stats read advances PERF_CYCLES outside the wait path; cached baseline
     * must follow it rather than stay stale at the submit snapshot. */
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "stats-stall dev stats");
    CHECK_EQ_U32(ds.active_jobs, 1u, "stats-stall active job");
    CHECK_EQ_U32(ds.watchdog_resets, 0u, "stats-stall no reset yet");
    CHECK_EQ_U32(dev->cores[0].wd_last_perf_cyc, w.fake_perf[0],
                 "stats-stall baseline synchronized");

    /* Stall the core: wait past watchdog_stall_ms must reset it even though the
     * last PERF observation (stats) was newer than the submit baseline. */
    w.progressing_mask &= ~1u;
    CHECK_EQ_I32(litenpu_wait(dev, fence, PROBE_WATCHDOG_TIMEOUT_MS),
                 LITENPU_ERR_HAL_TIMEOUT, "stats-stall wait timeout");
    CHECK(litenpu_get_sched_stats(dev, &ss) == LITENPU_OK, "stats-stall sched stats");
    CHECK(litenpu_get_device_stats(dev, &ds) == LITENPU_OK, "stats-stall post dev stats");
    CHECK_EQ_U32(ds.watchdog_resets, 1u, "stats-stall device watchdog reset");
    CHECK_EQ_U32(ss.total_watchdog_resets, 1u, "stats-stall total watchdog reset");
    CHECK_EQ_U32(ss.cores[0].watchdog_resets, 1u, "stats-stall core watchdog reset");
    CHECK_EQ_U32(ss.cores[0].reset_epoch, 1u, "stats-stall epoch increment");
    CHECK_EQ_U32(bo->pin_count, 0u, "stats-stall reset unpins bo");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "stats-stall free bo");
    CHECK_EQ_I32(litenpu_poll(dev, fence), LITENPU_ERR_HAL_TIMEOUT,
                 "stats-stall poll returns timeout");
    close_wrap_device(dev, inner);
    return 0;
}

/* Probe Case Table & Dispatcher ---------------------------------------------------------------- */

typedef struct {
    const char *name;
    int (*fn)(void);
} probe_case_t;

static const probe_case_t g_cases[] = {
    { "direct_fifo_order",              test_direct_fifo_order },
    { "binding_emission_and_stats",     test_binding_emission_and_stats },
    { "deferred_priority_and_aging",    test_deferred_priority_and_aging },
    { "queue_and_desc_exhaustion",      test_queue_and_desc_exhaustion_rollback },
    { "core_placement_and_inflight",    test_core_placement_and_inflight_cap },
    { "onchip_affinity_and_rejection",  test_onchip_affinity_and_bo_rejection },
    { "cancel_deferred_vs_busy",        test_cancel_deferred_vs_busy_streaming },
    { "timeout_retains_then_completes", test_timeout_retains_then_completes },
    { "reset_propagation_and_watchdog", test_reset_propagation_and_watchdog },
    { "fault_injection_propagation",    test_fault_injection_propagation },
    { "static_pool_and_job_table",      test_static_pool_config_and_job_table_rollback },
    { "submit_validation_rollback",     test_submit_validation_rollback },
    { "fence_outcome_retention_reuse",  test_fence_outcome_retention_and_reuse },
    { "placement_cap_edges",            test_placement_cap_edges },
    { "watchdog_progress_stall",        test_timeout_watchdog_progress_stall },
    { "watchdog_stats_stall",           test_timeout_watchdog_stats_perf_stalled_reset },
    { "wait_irq_wakeup",                test_wait_irq_wakeup }
};

int main(int argc, char **argv)
{
    size_t i;
    size_t count = sizeof(g_cases) / sizeof(g_cases[0]);

    if (argc != 2) {
        fprintf(stderr, "usage: %s <case>\n", (argc > 0) ? argv[0] : "scheduler_probe");
        return 2;
    }
    g_current_test = argv[1];
    for (i = 0u; i < count; ++i) {
        if (strcmp(g_cases[i].name, argv[1]) == 0) {
            int rc = g_cases[i].fn();
            if (rc != 0) {
                return 1;
            }
            printf("PASS %s\n", argv[1]);
            return 0;
        }
    }
    fprintf(stderr, "unknown scheduler probe case: %s\n", argv[1]);
    return 2;
}
"""


class TestRuntimeScheduler(unittest.TestCase):
    """Deterministic scheduler/BO contracts exercised through the C mock probe."""

    def test_00_static_pool_config_compiles(self) -> None:
        _compile_static_config_check()

    def test_01_direct_fifo_order(self) -> None:
        _run_probe_case("direct_fifo_order")

    def test_02_binding_emission_and_stats(self) -> None:
        _run_probe_case("binding_emission_and_stats")

    def test_03_deferred_priority_and_aging(self) -> None:
        _run_probe_case("deferred_priority_and_aging")

    def test_04_queue_and_desc_exhaustion(self) -> None:
        _run_probe_case("queue_and_desc_exhaustion")

    def test_05_core_placement_and_inflight(self) -> None:
        _run_probe_case("core_placement_and_inflight")

    def test_06_onchip_affinity_and_rejection(self) -> None:
        _run_probe_case("onchip_affinity_and_rejection")

    def test_07_cancel_deferred_vs_busy(self) -> None:
        _run_probe_case("cancel_deferred_vs_busy")

    def test_08_timeout_retains_then_completes(self) -> None:
        _run_probe_case("timeout_retains_then_completes")

    def test_09_reset_propagation_and_watchdog(self) -> None:
        _run_probe_case("reset_propagation_and_watchdog")

    def test_10_fault_injection_propagation(self) -> None:
        _run_probe_case("fault_injection_propagation")

    def test_11_static_pool_and_job_table(self) -> None:
        _run_probe_case("static_pool_and_job_table")

    def test_12_submit_validation_rollback(self) -> None:
        _run_probe_case("submit_validation_rollback")

    def test_13_fence_outcome_retention_and_slot_reuse(self) -> None:
        _run_probe_case("fence_outcome_retention_reuse")

    def test_14_placement_cap_edges(self) -> None:
        _run_probe_case("placement_cap_edges")

    def test_15_watchdog_progress_then_stall(self) -> None:
        _run_probe_case("watchdog_progress_stall")

    def test_16_wait_irq_wakeup(self) -> None:
        _run_probe_case("wait_irq_wakeup")

    def test_17_watchdog_stats_perf_then_stall(self) -> None:
        _run_probe_case("watchdog_stats_stall")


if __name__ == "__main__":
    unittest.main()
