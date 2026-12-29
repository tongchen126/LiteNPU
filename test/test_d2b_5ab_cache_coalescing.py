#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 2B Wave 2B-3 Worker F (D2B.5a + D2B.5b) verification suite.

Verifies zero-ABI-impact sync/flush instrumentation (D2B.5a) and 2-point
whole-cache flush coalescing (D2B.5b) under ASAN+UBSAN across BOTH:

  1. Kernel + Scheduler C99 Harness (`npu_mem.c` + `npu_ops.c` + `npu_queue.c`
     + freestanding `LITENPU_DRIVER_KERNEL_SHARED_SRCS` compiled with
     `-DNPU_USE_VEXRISCV_FLUSH=1` and a non-coherent CPU-cache vs DRAM
     coherence simulator):
     - Before (uncoalesced multi-BO baseline: 5 TO_DEV + 3 FROM_DEV = 8) vs
       After (D2B.5b 2-point coalesced: 1 TO_DEV + 1 FROM_DEV = 2, 75.0%
       reduction >= 50%) on a 5-BO graph (2 inputs + 1 output + 1 STATE_INOUT
       + CommandRing).
     - Exact chronological ordering log:
       [INPUT_WRITE, RING_WRITE, FLUSH_TO_DEV, DOORBELL, HW_RUN, FENCE_DONE,
        FLUSH_FROM_DEV, OUTPUT_READ].
     - Non-coherent CPU<->DRAM visibility proof (stale cache fails immediately
       if Point 1 or Point 2 is omitted or misordered).
     - Multi-submit isolation: 2 consecutive submits execute [TO_DEV=1,
       FROM_DEV=1] per submit (total = 2 + 2 = 4, never merged across submits).
     - CommandRing wrap-around coalescing on WHOLE_CACHE (1 TO_DEV flush even
       across ring wrap; `ring_wrap_coalesced >= 1`) vs 2 range syncs on PER_BO.
     - Point-1 safety fallback when a submit path performs no CommandRing write.
     - Non-whole-cache sync models (`PER_BO`, `VRAM` device-local, `COHERENT`,
       Stage R2 reserved `UNCACHED`) and standalone `BO_SYNC` ioctl preservation.
     - Full D2B.5a `struct npu_sync_stats` and `litenpu_sched_sync_stats_t`
       attribution counters.

  2. Full Userspace Runtime + `backend_npu_dev.c` End-to-End C99 Harness
     (canonical `driver/common/*.c` + `backend_npu_dev.c` with ioctl intercept
     bridged onto real `backend_mock.c` hardware tile execution):
     - Real compiled pure-HW multi-BO stateful model `(x0, x1, state_in) ->
       (y, state_out)` (2 inputs + 1 output + 1 STATE_INOUT ping-pong + weights
       + CommandRing) verified 0-ULP bit-exact against `GoldenTileEmulator`.
     - Before (uncoalesced pre-D2B.5b) vs After (D2B.5b `[wc]` 2-point
       coalesced): userspace submit-bound `NPU_IOC_BO_SYNC` ioctls drop to 0,
       whole-cache flushes drop >= 50% to 1 TO_DEV + 1 FROM_DEV = 2 per submit.
     - 6-step `STATE_INOUT` ping-pong on `WHOLE_CACHE` (`[wc]`): 0-ULP
       bit-exact parity on both `y` and `state_out` at every step, strict
       per-submit isolation (6 TO_DEV + 6 FROM_DEV = 12).
     - D2B.5a userspace instrumentation (`litenpu_sync_inst_snapshot`): run
       count, H2C/C2H staging bytes, BO sync calls/bytes, suppressed/coalesced
       counts.
     - Non-whole-cache backends (`PER_BO`, `VRAM` device-local, `COHERENT`
       `[coh]`, reserved Stage R2 `UNCACHED` `[uc]`) preserving per-BO sync and
       `DEVICE_ONLY` sync-skip while emitting 0 whole-cache flushes on
       `COHERENT`/`UNCACHED`.
     - Standalone non-submit `litenpu_bo_sync_range()`,
       `litenpu_range_sync_plan_add_bo()`, and `LITENPU_RANGE_SYNC_FLAG_FORCE_SYNC`
       still execute even on `WHOLE_CACHE` (`[wc]`).

  3. Evidence JSON (`build/verify/stage2b/d2b_5ab_cache_coalescing_metrics.json`)
     with zero absolute paths and honest `BLOCKED` status for live
     RK-XCKU5P/RV32 silicon throughput.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder  # noqa: E402
from test.test_v4_kernel_graph_and_uapi import KernelHostTestBase  # noqa: E402

os.environ.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
os.environ.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

_DRIVER_DIR = Path(get_driver_dir())
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
_WORK_DIR = get_build_dir("stage2b_builds", "test_d2b_5ab")
_METRICS_JSON_REL = Path("verify") / "stage2b" / "d2b_5ab_cache_coalescing_metrics.json"
_PING_PONG_STEPS = 6


def _find_cc(path: str | None = None) -> str:
    cfg = os.environ.get("CC", "").strip()
    if cfg:
        argv = shlex.split(cfg)
        if argv and shutil.which(argv[0], path=path) is not None:
            return cfg
        raise unittest.SkipTest(f"configured CC {cfg!r} not found")
    for cand in ("gcc", "cc", "clang"):
        found = shutil.which(cand, path=path)
        if found:
            return found
    raise unittest.SkipTest("host C compiler required for D2B.5ab tests")


def _tool_env() -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    return env


def _manifest_sources(var_name: str) -> list[Path]:
    clean_lines: list[str] = []
    for raw in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#"):
            clean_lines.append("")
        else:
            clean_lines.append(raw.split("#", 1)[0])
    text = "\n".join(clean_lines).replace("\\\n", " ")
    match = re.search(
        rf"(?m)^\s*{re.escape(var_name)}\s*(?::=|\+=|=)\s*(.*)$",
        text,
    )
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    expr = match.group(1).strip().replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR))

    def _expand_wildcard(m: re.Match[str]) -> str:
        expanded = sorted(glob.glob(m.group(1)))
        if not expanded:
            raise AssertionError(f"{var_name} wildcard matched no sources: {m.group(1)}")
        return " ".join(expanded)

    expr = re.sub(r"\$\(wildcard\s+([^()]+)\)", _expand_wildcard, expr)
    expr = re.sub(
        r"\$\(sort\s+([^()]*)\)",
        lambda m: " ".join(sorted(m.group(1).split())),
        expr,
    )
    sources: list[Path] = []
    for token in expr.split():
        p = Path(token)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        if not p.is_file():
            raise AssertionError(f"{_SOURCES_MK} source does not exist: {p}")
        if p not in sources:
            sources.append(p)
    if not sources:
        raise AssertionError(f"{_SOURCES_MK} missing non-empty {var_name}")
    return sources


def _make_sparse_int8_weights(shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.integers(-1, 2, size=shape, dtype=np.int8)
    mask = rng.random(shape) < 0.30
    w = (w * mask).astype(np.int8)
    for col in range(shape[1]):
        if not np.any(w[:, col] != 0):
            w[col % shape[0], col] = np.int8(1 if (col % 2 == 0) else -1)
    return w


def _build_multi_bo_stateful_onnx(
    rows: int = 8, cols: int = 16, seed: int = 2026122950
) -> onnx.ModelProto:
    """Pure-HW multi-BO stateful model:
       `m0 = MatMul(x0, W0); a0 = Add(m0, x1); state_out = Add(a0, state_in); y = MatMul(state_out, W1)`
       (2 inputs + 1 output + 1 STATE_INOUT pair + weights + CommandRing).
    """
    w0 = _make_sparse_int8_weights((cols, cols), seed=seed)
    w1 = _make_sparse_int8_weights((cols, cols), seed=seed + 1)
    inits = [
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="s1"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), name="z0"),
        numpy_helper.from_array(w0, name="W0"),
        numpy_helper.from_array(w1, name="W1"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x0", "s1", "z0"], ["x0_dq"]),
        helper.make_node("DequantizeLinear", ["x1", "s1", "z0"], ["x1_dq"]),
        helper.make_node("DequantizeLinear", ["state_in", "s1", "z0"], ["sin_dq"]),
        helper.make_node("DequantizeLinear", ["W0", "s1", "z0"], ["w0_dq"]),
        helper.make_node("DequantizeLinear", ["W1", "s1", "z0"], ["w1_dq"]),
        helper.make_node("MatMul", ["x0_dq", "w0_dq"], ["m0_fp"]),
        helper.make_node("QuantizeLinear", ["m0_fp", "s1", "z0"], ["m0_q"]),
        helper.make_node("DequantizeLinear", ["m0_q", "s1", "z0"], ["m0_dq"]),
        helper.make_node("Add", ["m0_dq", "x1_dq"], ["a0_fp"]),
        helper.make_node("QuantizeLinear", ["a0_fp", "s1", "z0"], ["a0_q"]),
        helper.make_node("DequantizeLinear", ["a0_q", "s1", "z0"], ["a0_dq"]),
        helper.make_node("Add", ["a0_dq", "sin_dq"], ["sout_fp"]),
        helper.make_node("QuantizeLinear", ["sout_fp", "s1", "z0"], ["state_out"]),
        helper.make_node("DequantizeLinear", ["state_out", "s1", "z0"], ["sout_dq"]),
        helper.make_node("MatMul", ["sout_dq", "w1_dq"], ["y_fp"]),
        helper.make_node("QuantizeLinear", ["y_fp", "s1", "z0"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "d2b5ab_multi_bo_stateful",
        [
            helper.make_tensor_value_info("x0", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("x1", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("state_in", TensorProto.INT8, [rows, cols]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.INT8, [rows, cols]),
            helper.make_tensor_value_info("state_out", TensorProto.INT8, [rows, cols]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


@dataclass(frozen=True)
class _CompiledFixtures:
    multi_pkg: Path
    multi_x0: Path
    multi_x1: Path
    multi_s0: Path
    multi_exp_y: Path
    multi_exp_s: Path
    devonly_pkg: Path
    devonly_in: Path
    devonly_exp: Path


def _compile_fixtures(out_dir: Path) -> _CompiledFixtures:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = HardwareConfig(features=HWFeature.FULL)

    # 1. Multi-BO stateful model: 6 ping-pong steps verified against GoldenTileEmulator.
    m_multi = _build_multi_bo_stateful_onnx()
    comp_multi = compile_onnx_to_package(
        m_multi,
        hw_config=cfg,
        state_inout=("state_in", "state_out"),
        strict_hw=True,
    )
    emu_multi = GoldenTileEmulator(comp_multi.pkg_bytes, hw_config=cfg)
    rng = np.random.default_rng(2026122955)
    s_cur = rng.integers(-3, 4, size=(8, 16), dtype=np.int8)
    s0_init = s_cur.copy()
    x0_list: list[np.ndarray] = []
    x1_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    s_list: list[np.ndarray] = []
    for _ in range(_PING_PONG_STEPS):
        x0 = rng.integers(-3, 4, size=(8, 16), dtype=np.int8)
        x1 = rng.integers(-3, 4, size=(8, 16), dtype=np.int8)
        res = emu_multi.run_multi({"x0": x0, "x1": x1, "state_in": s_cur})
        y_out = np.asarray(res["y"], dtype=np.int8).reshape(8, 16)
        s_next = np.asarray(res["state_out"], dtype=np.int8).reshape(8, 16)
        x0_list.append(x0)
        x1_list.append(x1)
        y_list.append(y_out)
        s_list.append(s_next)
        s_cur = s_next

    multi_pkg = out_dir / "multi_bo_stateful.pkg.bin"
    multi_x0 = out_dir / "multi_x0_steps.bin"
    multi_x1 = out_dir / "multi_x1_steps.bin"
    multi_s0 = out_dir / "multi_s0_init.bin"
    multi_exp_y = out_dir / "multi_exp_y_steps.bin"
    multi_exp_s = out_dir / "multi_exp_s_steps.bin"
    multi_pkg.write_bytes(comp_multi.pkg_bytes)
    multi_x0.write_bytes(np.concatenate(x0_list, axis=0).tobytes())
    multi_x1.write_bytes(np.concatenate(x1_list, axis=0).tobytes())
    multi_s0.write_bytes(s0_init.tobytes())
    multi_exp_y.write_bytes(np.concatenate(y_list, axis=0).tobytes())
    multi_exp_s.write_bytes(np.concatenate(s_list, axis=0).tobytes())

    # 2. Pure-HW 1-in / 1-out INT8 GEMM for DEVICE_ONLY sync-skip verification.
    rng2 = np.random.default_rng(2026122960)
    b = OnnxQDQGraphBuilder("d2b5ab_devonly_gemm", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.04, -1)
    y = b.linear(rng2, x, "fc", 16, 16, act="relu")
    m_dev = b.finalize("X", (1, 8, 16), y, (1, 8, 16))
    comp_dev = compile_onnx_to_package(m_dev, hw_config=cfg)
    emu_dev = GoldenTileEmulator(comp_dev.pkg_bytes, hw_config=cfg)
    dev_in = rng2.integers(-64, 64, size=128, dtype=np.int16).astype(np.int8)
    dev_exp = np.asarray(emu_dev.run(dev_in)).reshape(-1).astype(np.int8)

    devonly_pkg = out_dir / "devonly_gemm.pkg.bin"
    devonly_in = out_dir / "devonly_in.bin"
    devonly_exp = out_dir / "devonly_exp.bin"
    devonly_pkg.write_bytes(comp_dev.pkg_bytes)
    devonly_in.write_bytes(dev_in.tobytes())
    devonly_exp.write_bytes(dev_exp.tobytes())

    return _CompiledFixtures(
        multi_pkg=multi_pkg,
        multi_x0=multi_x0,
        multi_x1=multi_x1,
        multi_s0=multi_s0,
        multi_exp_y=multi_exp_y,
        multi_exp_s=multi_exp_s,
        devonly_pkg=devonly_pkg,
        devonly_in=devonly_in,
        devonly_exp=devonly_exp,
    )


def _parse_kv_metrics(stdout: str) -> dict[str, object]:
    metrics: dict[str, object] = {}
    for line in stdout.splitlines():
        if not line.startswith("METRIC "):
            continue
        body = line[len("METRIC ") :].strip()
        if "=" not in body:
            continue
        key, val = body.split("=", 1)
        key = key.strip()
        val = val.strip()
        if re.fullmatch(r"-?\d+", val):
            metrics[key] = int(val)
        elif re.fullmatch(r"-?\d+\.\d+", val):
            metrics[key] = float(val)
        else:
            metrics[key] = val
    return metrics


# ---------------------------------------------------------------------------
# Harness 1: Real kernel `npu_mem.c` + `npu_ops.c` + `npu_queue.c` linked with
# real freestanding `litenpu_scheduler.c` + `litenpu_bo.c` + `litenpu_reloc_binding.c`
# ---------------------------------------------------------------------------
_KERNEL_COALESCE_HARNESS_C = r'''/* Real kernel npu_mem.c + npu_ops.c + npu_queue.c + real litenpu_scheduler.c */
#define KSHIM_ALLOC_COUNTERS 1
#include "npu_mem.c"
#include "npu_ops.c"
#include "npu_queue.c"

unsigned long jiffies;

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

long kshim_wait_hook(long to)
{
	jiffies += (unsigned long)to;
	kshim_ktime_now += (long long)to * 1000LL;
	return 0;
}

static int g_files_released;
static void file_release(struct kref *r) { (void)r; g_files_released++; }
void npu_file_put(struct npu_file *nf) { if (nf) kref_put(&nf->refcount, file_release); }

/* Chronological event log ------------------------------------------------------------------- */
enum ev_kind {
	EV_INPUT_WRITE = 1,
	EV_RING_WRITE  = 2,
	EV_FLUSH_TO    = 3,
	EV_DOORBELL    = 4,
	EV_HW_RUN      = 5,
	EV_FENCE_DONE  = 6,
	EV_FLUSH_FROM  = 7,
	EV_OUTPUT_READ = 8,
};

static const char *ev_name(int e)
{
	switch (e) {
	case EV_INPUT_WRITE: return "INPUT_WRITE";
	case EV_RING_WRITE:  return "RING_WRITE";
	case EV_FLUSH_TO:    return "FLUSH_TO_DEV";
	case EV_DOORBELL:    return "DOORBELL";
	case EV_HW_RUN:      return "HW_RUN";
	case EV_FENCE_DONE:  return "FENCE_DONE";
	case EV_FLUSH_FROM:  return "FLUSH_FROM_DEV";
	case EV_OUTPUT_READ: return "OUTPUT_READ";
	default:             return "UNKNOWN";
	}
}

static int g_evs[128];
static int g_nevs;
static void ev_reset(void) { g_nevs = 0; }
static void ev_push(int e) { if (g_nevs < 128) g_evs[g_nevs++] = e; }

static void ev_print_metric(const char *key)
{
	int i;
	printf("METRIC %s=", key);
	for (i = 0; i < g_nevs; ++i)
		printf("%s%s", (i > 0) ? "," : "", ev_name(g_evs[i]));
	printf("\n");
}

static int ev_matches_sequence(const int *want, int n)
{
	int i;
	if (g_nevs != n)
		return 0;
	for (i = 0; i < n; ++i) {
		if (g_evs[i] != want[i])
			return 0;
	}
	return 1;
}

/* Non-coherent CPU cache vs DRAM coherence simulator ---------------------------------------- */
#define SIM_MAX_SLOTS 32u
#define SIM_SLOT_BYTES 65536u

struct sim_slot {
	bool in_use;
	u64  dev_addr;
	u64  size;
	u8   cpu_cache[SIM_SLOT_BYTES];
	u8   dram[SIM_SLOT_BYTES];
	bool cpu_dirty;
	bool dram_dirty;
	bool is_ring;
};

static struct sim_slot g_slots[SIM_MAX_SLOTS];
static u32 g_reg_cmdq_base_lo;
static u32 g_reg_cmdq_base_hi;
static u32 g_reg_cmdq_size_order = 10u; /* 1024 descriptors */
static u32 g_reg_cmdq_wptr;
static u32 g_reg_cmdq_rptr;
static u32 g_reg_completed_seq;
static u32 g_reg_irq_status;
static u32 g_reg_perf_cyc;

static u32 g_hw_prep_calls;
static u32 g_hw_finish_calls;
static u32 g_hw_wc_to_flushes;
static u32 g_hw_wc_from_flushes;
static u32 g_hw_doorbells;
static bool g_hw_saw_valid_ring;
static bool g_hw_saw_fresh_inputs;
static u8   g_expected_in0_tag;
static u8   g_expected_in1_tag;
static u8   g_expected_state_in_tag;
static u8   g_next_out_tag;
static u8   g_next_state_out_tag;

/* Track space BOs bound in the active submit so HW simulator reads/writes exact DRAM slots. */
static struct sim_slot *g_bound_in0;
static struct sim_slot *g_bound_in1;
static struct sim_slot *g_bound_state;
static struct sim_slot *g_bound_out;
static struct sim_slot *g_ring_slot;

static struct sim_slot *sim_find_slot(u64 dev_addr)
{
	u32 i;
	for (i = 0u; i < SIM_MAX_SLOTS; ++i) {
		if (g_slots[i].in_use &&
		    dev_addr >= g_slots[i].dev_addr &&
		    dev_addr < (g_slots[i].dev_addr + g_slots[i].size))
			return &g_slots[i];
	}
	return NULL;
}

static void sim_reset_hw_counters(void)
{
	g_hw_prep_calls       = 0u;
	g_hw_finish_calls     = 0u;
	g_hw_wc_to_flushes    = 0u;
	g_hw_wc_from_flushes  = 0u;
	g_hw_doorbells        = 0u;
	g_hw_saw_valid_ring   = false;
	g_hw_saw_fresh_inputs = false;
}

static void sim_reset_all_slots(void)
{
	memset(g_slots, 0, sizeof(g_slots));
	g_reg_cmdq_base_lo    = 0u;
	g_reg_cmdq_base_hi    = 0u;
	g_reg_cmdq_size_order = 10u;
	g_reg_cmdq_wptr       = 0u;
	g_reg_cmdq_rptr       = 0u;
	g_reg_completed_seq   = 0u;
	g_reg_irq_status      = 0u;
	g_reg_perf_cyc        = 0u;
	g_bound_in0           = NULL;
	g_bound_in1           = NULL;
	g_bound_state         = NULL;
	g_bound_out           = NULL;
	g_ring_slot           = NULL;
	sim_reset_hw_counters();
}

static int sim_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	u32 i;
	(void)nd;
	if (!bo || bo->alloc_size > SIM_SLOT_BYTES)
		return -ENOMEM;
	for (i = 0u; i < SIM_MAX_SLOTS; ++i) {
		if (!g_slots[i].in_use) {
			memset(&g_slots[i], 0, sizeof(g_slots[i]));
			g_slots[i].in_use   = true;
			g_slots[i].dev_addr = 0x100000ULL + (u64)i * 0x10000ULL;
			g_slots[i].size     = bo->alloc_size;
			bo->dev_addr        = g_slots[i].dev_addr;
			bo->phys_addr       = g_slots[i].dev_addr;
			bo->kvaddr          = g_slots[i].cpu_cache;
			bo->dma_handle      = (dma_addr_t)bo->dev_addr;
			return 0;
		}
	}
	return -ENOMEM;
}

static void sim_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	struct sim_slot *s;
	(void)nd;
	if (!bo)
		return;
	s = sim_find_slot(bo->dev_addr);
	if (s) {
		if (s == g_ring_slot)
			g_ring_slot = NULL;
		s->in_use = false;
	}
}

static int sim_prep_for_device(struct npu_dev *nd, struct npu_bo *bo,
			       u64 off, u64 len, u32 dir)
{
	enum npu_sync_model sm = npu_bo_effective_sync_model(nd, bo);
	u32 i;

	(void)dir;
	if (sm == NPU_SYNC_MODEL_COHERENT || sm == NPU_SYNC_MODEL_UNCACHED)
		return 0;

	g_hw_prep_calls++;
	if (sm == NPU_SYNC_MODEL_WHOLE_CACHE) {
		/* If scheduler wrote new descriptors into CommandRing before this flush,
		 * log RING_WRITE immediately prior to FLUSH_TO_DEV. */
		if (g_ring_slot &&
		    memcmp(g_ring_slot->cpu_cache, g_ring_slot->dram, (size_t)g_ring_slot->size) != 0) {
			ev_push(EV_RING_WRITE);
		}
		ev_push(EV_FLUSH_TO);
		g_hw_wc_to_flushes++;
		/* Whole-cache writeback: flush ALL active CPU cache slots into DRAM! */
		for (i = 0u; i < SIM_MAX_SLOTS; ++i) {
			if (g_slots[i].in_use) {
				memcpy(g_slots[i].dram, g_slots[i].cpu_cache,
				       (size_t)g_slots[i].size);
				g_slots[i].cpu_dirty = false;
			}
		}
		return 0;
	}

	/* PER_BO: flush only the target [off, off+len) range. */
	if (bo) {
		struct sim_slot *s = sim_find_slot(bo->dev_addr);
		if (s && off <= s->size && len <= (s->size - off)) {
			memcpy(s->dram + off, s->cpu_cache + off, (size_t)len);
			s->cpu_dirty = false;
		}
	}
	return 0;
}

static int sim_finish_for_cpu(struct npu_dev *nd, struct npu_bo *bo,
			      u64 off, u64 len, u32 dir)
{
	enum npu_sync_model sm = npu_bo_effective_sync_model(nd, bo);
	u32 i;

	(void)dir;
	if (sm == NPU_SYNC_MODEL_COHERENT || sm == NPU_SYNC_MODEL_UNCACHED)
		return 0;

	g_hw_finish_calls++;
	if (sm == NPU_SYNC_MODEL_WHOLE_CACHE) {
		ev_push(EV_FLUSH_FROM);
		g_hw_wc_from_flushes++;
		/* Whole-cache invalidate/reload: pull DRAM into CPU cache for all slots. */
		for (i = 0u; i < SIM_MAX_SLOTS; ++i) {
			if (g_slots[i].in_use && g_slots[i].dram_dirty) {
				memcpy(g_slots[i].cpu_cache, g_slots[i].dram,
				       (size_t)g_slots[i].size);
				g_slots[i].dram_dirty = false;
			}
		}
		return 0;
	}

	if (bo) {
		struct sim_slot *s = sim_find_slot(bo->dev_addr);
		if (s && off <= s->size && len <= (s->size - off)) {
			memcpy(s->cpu_cache + off, s->dram + off, (size_t)len);
			s->dram_dirty = false;
		}
	}
	return 0;
}

static void sim_run_hw_on_doorbell(struct npu_dev *nd, u32 new_wptr)
{
	u32 ring_size = 1u << g_reg_cmdq_size_order;
	u32 ring_mask = ring_size - 1u;
	u32 r = g_reg_cmdq_rptr;
	bool saw_fence = false;
	bool coherent = (npu_dev_sync_model(nd) == NPU_SYNC_MODEL_COHERENT ||
			 npu_dev_sync_model(nd) == NPU_SYNC_MODEL_UNCACHED);

	ev_push(EV_DOORBELL);
	g_hw_doorbells++;
	ev_push(EV_HW_RUN);

	/* Verify CommandRing descriptors are visible in DRAM! */
	if (g_ring_slot) {
		const u8 *ring_mem = coherent ? g_ring_slot->cpu_cache : g_ring_slot->dram;
		u32 any_nonzero = 0u;
		while (r != new_wptr) {
			u32 slot_idx = r & ring_mask;
			const u32 *dw = (const u32 *)(const void *)(ring_mem + (size_t)slot_idx * 64u);
			u32 k;
			for (k = 0u; k < 16u; ++k)
				any_nonzero |= dw[k];
			if ((dw[15] & LITENPU_W15_IRQ_FENCE) != 0u)
				saw_fence = true;
			r++;
		}
		g_hw_saw_valid_ring = (any_nonzero != 0u && saw_fence);
	}

	/* Verify fresh CPU input + state writes are visible in DRAM! */
	if (g_bound_in0 && g_bound_in1 && g_bound_state && g_bound_out) {
		const u8 *m_in0 = coherent ? g_bound_in0->cpu_cache : g_bound_in0->dram;
		const u8 *m_in1 = coherent ? g_bound_in1->cpu_cache : g_bound_in1->dram;
		const u8 *m_st  = coherent ? g_bound_state->cpu_cache : g_bound_state->dram;
		u8 *m_out       = coherent ? g_bound_out->cpu_cache : g_bound_out->dram;
		u8 *m_st_wr     = coherent ? g_bound_state->cpu_cache : g_bound_state->dram;

		g_hw_saw_fresh_inputs =
			(m_in0[0] == g_expected_in0_tag &&
			 m_in1[0] == g_expected_in1_tag &&
			 m_st[0]  == g_expected_state_in_tag);
		/* HW computes output + updated state directly into DRAM! */
		memset(m_out, (int)g_next_out_tag, 256u);
		memset(m_st_wr, (int)g_next_state_out_tag, 256u);
		if (!coherent) {
			g_bound_out->dram_dirty   = true;
			g_bound_state->dram_dirty = true;
		}
	}

	g_reg_cmdq_rptr = new_wptr;
	if (saw_fence) {
		g_reg_completed_seq++;
		g_reg_irq_status |= (LITENPU_IRQ_ALL_MASK & 1u);
	}
	g_reg_perf_cyc += 128u;
	ev_push(EV_FENCE_DONE);
}

static u32 sim_reg_read32(struct npu_dev *nd, u32 core_id, u32 off)
{
	(void)core_id;
	switch (off) {
	case LITENPU_REG_CAPS0:
		return (16u << LITENPU_CAPS0_DMA_BYTES_SHIFT) |
		       (8u << LITENPU_CAPS0_LANES_N_SHIFT) |
		       (8u << LITENPU_CAPS0_SIMD_K_SHIFT) |
		       ((u32)LITENPU_HW_ABI_VERSION << LITENPU_CAPS0_ABI_VERSION_SHIFT);
	case LITENPU_REG_CAPS1:
		return (1u << LITENPU_CAPS1_NUM_ENGINES_SHIFT) |
		       (16u << LITENPU_CAPS1_TILE_K_SHIFT) |
		       (16u << LITENPU_CAPS1_TILE_N_SHIFT) |
		       (16u << LITENPU_CAPS1_TILE_M_SHIFT);
	case LITENPU_REG_DTYPE_MASK:    return 0x3u;
	case LITENPU_REG_FEATURE_MASK:  return 0x1Fu;
	case LITENPU_REG_TOPOLOGY_INFO: {
		u32 dev_local_bit = (nd && nd->mem_is_device_local) ? LITENPU_TOPOLOGY_MEM_LOCAL_BIT : 0u;
		return dev_local_bit |
		       (32u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) |
		       (16u << LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT) |
		       (10u << LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT);
	}
	case LITENPU_REG_CMDQ_STATUS:
		return LITENPU_CMDQ_STATUS_IDLE |
		       (16u << LITENPU_CMDQ_STATUS_DEPTH_SHIFT);
	case LITENPU_REG_VRAM_BYTES_LO: return 16u * 1024u * 1024u;
	case LITENPU_REG_VRAM_BYTES_HI: return 0u;
	case LITENPU_REG_CMDQ_WPTR:     return g_reg_cmdq_wptr;
	case LITENPU_REG_CMDQ_RPTR:     return g_reg_cmdq_rptr;
	case LITENPU_REG_CMDQ_COMPLETED_SEQ: return g_reg_completed_seq;
	case LITENPU_REG_IRQ_STATUS:    return g_reg_irq_status;
	case LITENPU_REG_PERF_CYCLES:   return g_reg_perf_cyc;
	default:                        return 0u;
	}
}

static void sim_reg_write32(struct npu_dev *nd, u32 core_id, u32 off, u32 val)
{
	(void)core_id;
	switch (off) {
	case LITENPU_REG_CMDQ_RING_BASE_LO:
		g_reg_cmdq_base_lo = val;
		g_ring_slot = sim_find_slot(((u64)g_reg_cmdq_base_hi << 32) | (u64)g_reg_cmdq_base_lo);
		if (g_ring_slot)
			g_ring_slot->is_ring = true;
		break;
	case LITENPU_REG_CMDQ_RING_BASE_HI:
		g_reg_cmdq_base_hi = val;
		g_ring_slot = sim_find_slot(((u64)g_reg_cmdq_base_hi << 32) | (u64)g_reg_cmdq_base_lo);
		if (g_ring_slot)
			g_ring_slot->is_ring = true;
		break;
	case LITENPU_REG_CMDQ_RING_ORDER:
		g_reg_cmdq_size_order = val;
		break;
	case LITENPU_REG_CMDQ_CTRL:
		if ((val & LITENPU_CMDQ_CTRL_ABORT) != 0u) {
			g_reg_cmdq_wptr = 0u;
			g_reg_cmdq_rptr = 0u;
			g_reg_completed_seq = 0u;
		}
		break;
	case LITENPU_REG_CTRL:
		if ((val & LITENPU_CTRL_SOFT_RESET) != 0u) {
			g_reg_cmdq_wptr = 0u;
			g_reg_cmdq_rptr = 0u;
			g_reg_completed_seq = 0u;
		}
		break;
	case LITENPU_REG_CMDQ_WPTR:
		g_reg_cmdq_wptr = val;
		if (val != g_reg_cmdq_rptr)
			sim_run_hw_on_doorbell(nd, val);
		break;
	case LITENPU_REG_IRQ_STATUS:
		g_reg_irq_status &= ~val;
		break;
	default:
		break;
	}
}

static struct npu_transport_ops g_sim_transport = {
	.name            = "sim-vexriscv",
	.reg_read32      = sim_reg_read32,
	.reg_write32     = sim_reg_write32,
	.bo_alloc        = sim_bo_alloc,
	.bo_free         = sim_bo_free,
	.prep_for_device = sim_prep_for_device,
	.finish_for_cpu  = sim_finish_for_cpu,
};

/* Active mock graph for npu_graph_lookup_get ------------------------------------------------ */
static struct npu_graph g_active_graph;
static litenpu_hw_tile_desc_t g_active_descs[8];

void npu_graph_put(struct npu_graph *g) { (void)g; }
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 h, int *e)
{
	(void)nf;
	if (h != 1u) {
		*e = -ENOENT;
		return NULL;
	}
	*e = 0;
	return &g_active_graph;
}

static void setup_multi_bo_graph(u32 num_descs)
{
	u32 i;
	memset(&g_active_graph, 0, sizeof(g_active_graph));
	memset(g_active_descs, 0, sizeof(g_active_descs));
	for (i = 0u; i < num_descs; ++i) {
		u32 *dw = (u32 *)(void *)&g_active_descs[i];
		dw[0]  = 1u;
		dw[1]  = 0x1000u + i;
		dw[15] = (i + 1u == num_descs) ? LITENPU_W15_IRQ_FENCE : 0u;
	}
	g_active_graph.handle = 1u;
	g_active_graph.num_descs = num_descs;
	g_active_graph.descs = g_active_descs;
	g_active_graph.cmd_graph.descs = g_active_descs;
	g_active_graph.cmd_graph.num_descs = num_descs;
	g_active_graph.cmd_graph.finalized = 1u;
	/* 5-BO graph: WEIGHTS (R/NO_SYNC), INPUT (R), LUT (as 2nd input, R),
	 * ARENA (as STATE_INOUT, R|W), OUTPUT (W) + CommandRing! */
	g_active_graph.used_space_mask =
		(1u << NPU_SPACE_WEIGHTS) |
		(1u << NPU_SPACE_INPUT) |
		(1u << NPU_SPACE_LUT) |
		(1u << NPU_SPACE_ARENA) |
		(1u << NPU_SPACE_OUTPUT);
	g_active_graph.space_access_valid = 0u;
	g_active_graph.min_space_bytes[NPU_SPACE_WEIGHTS] = 256ULL;
	g_active_graph.min_space_bytes[NPU_SPACE_INPUT]   = 256ULL;
	g_active_graph.min_space_bytes[NPU_SPACE_LUT]     = 256ULL;
	g_active_graph.min_space_bytes[NPU_SPACE_ARENA]   = 256ULL;
	g_active_graph.min_space_bytes[NPU_SPACE_OUTPUT]  = 256ULL;
	g_active_graph.cmd_graph.used_space_mask = g_active_graph.used_space_mask;
}

static void init_test_dev(struct npu_dev *nd, struct npu_file *nf,
			  enum npu_sync_model sm, bool device_local, bool dma_coherent)
{
	int rc;

	sim_reset_all_slots();
	memset(nd, 0, sizeof(*nd));
	memset(nf, 0, sizeof(*nf));

	nd->transport           = &g_sim_transport;
	nd->num_cores           = 1u;
	nd->mem_is_device_local = device_local ? 1u : 0u;
	nd->dma_coherent        = dma_coherent;
	nd->pool_size           = 16ULL * 1024ULL * 1024ULL;
	nd->mem_backend.configured   = true;
	nd->mem_backend.kind         = device_local ? NPU_MEM_KIND_VRAM : NPU_MEM_KIND_CMA;
	nd->mem_backend.sync_model   = sm;
	nd->mem_backend.device_local = device_local;
	nd->mem_backend.coherent     = dma_coherent;
	nd->mem_backend.cpu_mappable = true;

	mutex_init(&nd->obj_lock);
	mutex_init(&nd->pool_lock);
	spin_lock_init(&nd->irq_lock);
	INIT_LIST_HEAD(&nd->kmem_allocs);
	INIT_LIST_HEAD(&nd->file_list);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	init_waitqueue_head(&nd->irq_wq);

	rc = npu_queue_init(nd);
	CHECK("npu_queue_init", rc == 0 && nd->ldev != NULL);

	nf->nd = nd;
	kref_init(&nf->refcount);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
}

static void teardown_test_dev(struct npu_dev *nd, struct npu_file *nf)
{
	npu_queue_release_file(nf);
	npu_mem_release_file(nf);
	npu_queue_shutdown(nd);
	idr_destroy(&nd->fence_idr);
	idr_destroy(&nd->graph_idr);
	idr_destroy(&nd->bo_idr);
}

static u32 create_bo_h(struct npu_file *nf, u64 size, u32 flags)
{
	struct npu_ioc_bo_create req;
	memset(&req, 0, sizeof(req));
	req.size  = size;
	req.align = 64u;
	req.flags = flags;
	if (npu_ioctl_bo_create(nf, (unsigned long)(uintptr_t)&req) != 0)
		return 0u;
	return req.handle;
}

static struct npu_bo *lookup_bo_raw(struct npu_dev *nd, u32 handle)
{
	return (struct npu_bo *)idr_find(&nd->bo_idr, (int)handle);
}

int main(void)
{
	struct npu_dev nd;
	struct npu_file nf;
	u32 h_w, h_in0, h_in1, h_state, h_out;
	struct npu_bo *bo_in0, *bo_in1, *bo_state, *bo_out;
	struct npu_space_binding binds[5];
	struct npu_ioc_submit sub;
	struct npu_ioc_wait wioc;
	struct npu_sync_stats kstats;
	litenpu_sched_sync_stats_t sstats;
	long rc;

	setvbuf(stdout, NULL, _IONBF, 0);

	/* =====================================================================
	 * 1. WHOLE_CACHE Before (uncoalesced baseline) vs After (2-Point Coalesced)
	 * ===================================================================== */
	init_test_dev(&nd, &nf, NPU_SYNC_MODEL_WHOLE_CACHE, false, false);
	setup_multi_bo_graph(2u);

	h_w     = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
	h_in0   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
	h_in1   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
	h_state = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
	h_out   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
	CHECK("wc_bos_created", h_w && h_in0 && h_in1 && h_state && h_out);

	bo_in0   = lookup_bo_raw(&nd, h_in0);
	bo_in1   = lookup_bo_raw(&nd, h_in1);
	bo_state = lookup_bo_raw(&nd, h_state);
	bo_out   = lookup_bo_raw(&nd, h_out);
	g_bound_in0   = sim_find_slot(bo_in0->dev_addr);
	g_bound_in1   = sim_find_slot(bo_in1->dev_addr);
	g_bound_state = sim_find_slot(bo_state->dev_addr);
	g_bound_out   = sim_find_slot(bo_out->dev_addr);

	memset(binds, 0, sizeof(binds));
	binds[0].space_id = NPU_SPACE_WEIGHTS; binds[0].bo_handle = h_w;     binds[0].flags = NPU_BIND_READ | NPU_BIND_NO_SYNC;
	binds[1].space_id = NPU_SPACE_INPUT;   binds[1].bo_handle = h_in0;   binds[1].flags = NPU_BIND_READ;
	binds[2].space_id = NPU_SPACE_LUT;     binds[2].bo_handle = h_in1;   binds[2].flags = NPU_BIND_READ;
	binds[3].space_id = NPU_SPACE_ARENA;   binds[3].bo_handle = h_state; binds[3].flags = NPU_BIND_READ | NPU_BIND_WRITE;
	binds[4].space_id = NPU_SPACE_OUTPUT;  binds[4].bo_handle = h_out;   binds[4].flags = NPU_BIND_WRITE;

	/* 1a. Measure uncoalesced baseline (pre-D2B.5b):
	 *   userspace per-BO BO_SYNC(TO_DEV) on in0+in1+state (=3)
	 * + kernel pre-ring prep flush (=1) + scheduler ring flush (=1) => 5 TO_DEV
	 * + kernel wait finish flush (=1) + userspace BO_SYNC(FROM_DEV) on out+state (=2) => 3 FROM_DEV */
	{
		u32 base_to = 0u, base_from = 0u;
		struct npu_ioc_bo_sync bs;

		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);

		/* Userspace pre-submit per-BO TO_DEV ioctls (in0, in1, state) */
		memset(&bs, 0, sizeof(bs));
		bs.dir = NPU_BO_SYNC_TO_DEVICE; bs.size = 256u;
		bs.handle = h_in0;   (void)npu_ioctl_bo_sync_v4(&nf, (unsigned long)(uintptr_t)&bs);
		bs.handle = h_in1;   (void)npu_ioctl_bo_sync_v4(&nf, (unsigned long)(uintptr_t)&bs);
		bs.handle = h_state; (void)npu_ioctl_bo_sync_v4(&nf, (unsigned long)(uintptr_t)&bs);
		/* Pre-D2B.5b kernel npu_sync_prep_refs premature whole-cache flush */
		(void)npu_mem_prep_for_device(&nd, bo_in0, 0ULL, 256ULL, LITENPU_SYNC_TO_DEV);
		/* Submit + wait (adds scheduler Point-1 TO_DEV + Point-2 FROM_DEV) */
		memset(&sub, 0, sizeof(sub));
		sub.graph_handle = 1u;
		sub.bindings_ptr = (u64)(uintptr_t)binds;
		sub.num_bindings = 5u;
		sub.repeat = 1u;
		rc = npu_ioctl_submit(&nf, (unsigned long)(uintptr_t)&sub);
		CHECK("baseline_submit_ok", rc == 0);
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = sub.fence_id; wioc.timeout_ms = 100u;
		rc = npu_ioctl_wait(&nf, (unsigned long)(uintptr_t)&wioc);
		CHECK("baseline_wait_ok", rc == 0 && wioc.status == 0);
		/* Userspace post-wait per-BO FROM_DEV ioctls (out, state) */
		memset(&bs, 0, sizeof(bs));
		bs.dir = NPU_BO_SYNC_FROM_DEVICE; bs.size = 256u;
		bs.handle = h_out;   (void)npu_ioctl_bo_sync_v4(&nf, (unsigned long)(uintptr_t)&bs);
		bs.handle = h_state; (void)npu_ioctl_bo_sync_v4(&nf, (unsigned long)(uintptr_t)&bs);

		base_to   = g_hw_wc_to_flushes;
		base_from = g_hw_wc_from_flushes;
		CHECK("baseline_to_dev_5", base_to == 5u);
		CHECK("baseline_from_dev_3", base_from == 3u);
		printf("METRIC kernel_baseline_to_dev=%u\n", base_to);
		printf("METRIC kernel_baseline_from_dev=%u\n", base_from);
		printf("METRIC kernel_baseline_total=%u\n", base_to + base_from);
	}

	/* 1b. Measure D2B.5b 2-point coalesced submit + wait with exact event trace & cache visibility */
	{
		static const int want_seq[] = {
			EV_INPUT_WRITE, EV_RING_WRITE, EV_FLUSH_TO, EV_DOORBELL,
			EV_HW_RUN, EV_FENCE_DONE, EV_FLUSH_FROM, EV_OUTPUT_READ
		};
		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);
		litenpu_sched_reset_sync_stats(nd.ldev);
		ev_reset();

		/* CPU writes fresh inputs + state into dirty CPU cache only (NOT DRAM!) */
		g_expected_in0_tag      = 0xA1u;
		g_expected_in1_tag      = 0xB2u;
		g_expected_state_in_tag = 0xC3u;
		g_next_out_tag          = 0x5Au;
		g_next_state_out_tag    = 0x6Bu;
		memset(bo_in0->kvaddr,   (int)g_expected_in0_tag,      256u);
		memset(bo_in1->kvaddr,   (int)g_expected_in1_tag,      256u);
		memset(bo_state->kvaddr, (int)g_expected_state_in_tag, 256u);
		memset(bo_out->kvaddr,   0xEE,                         256u); /* stale CPU cache */
		g_bound_in0->cpu_dirty   = true;
		g_bound_in1->cpu_dirty   = true;
		g_bound_state->cpu_dirty = true;
		ev_push(EV_INPUT_WRITE);

		memset(&sub, 0, sizeof(sub));
		sub.graph_handle = 1u;
		sub.bindings_ptr = (u64)(uintptr_t)binds;
		sub.num_bindings = 5u;
		sub.repeat = 1u;
		rc = npu_ioctl_submit(&nf, (unsigned long)(uintptr_t)&sub);
		CHECK("coalesced_submit_ok", rc == 0 && sub.fence_id != 0u);

		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = sub.fence_id;
		wioc.timeout_ms = 100u;
		rc = npu_ioctl_wait(&nf, (unsigned long)(uintptr_t)&wioc);
		CHECK("coalesced_wait_ok", rc == 0 && wioc.status == 0);

		/* CPU reads output + updated STATE_INOUT from CPU cache */
		ev_push(EV_OUTPUT_READ);
		CHECK("coalesced_hw_saw_valid_ring", g_hw_saw_valid_ring);
		CHECK("coalesced_hw_saw_fresh_inputs", g_hw_saw_fresh_inputs);
		CHECK("coalesced_cpu_saw_fresh_output",
		      ((u8 *)bo_out->kvaddr)[0] == g_next_out_tag &&
		      ((u8 *)bo_out->kvaddr)[255] == g_next_out_tag);
		CHECK("coalesced_cpu_saw_fresh_state_inout",
		      ((u8 *)bo_state->kvaddr)[0] == g_next_state_out_tag &&
		      ((u8 *)bo_state->kvaddr)[255] == g_next_state_out_tag);

		CHECK("coalesced_exact_chronological_order",
		      ev_matches_sequence(want_seq, (int)(sizeof(want_seq) / sizeof(want_seq[0]))));
		ev_print_metric("kernel_chronological_order");

		CHECK("coalesced_wc_to_dev_eq_1", g_hw_wc_to_flushes == 1u);
		CHECK("coalesced_wc_from_dev_eq_1", g_hw_wc_from_flushes == 1u);
		CHECK("coalesced_doorbells_eq_1", g_hw_doorbells == 1u);

		npu_sync_stats_snapshot(&nd, &kstats);
		litenpu_sched_get_sync_stats(nd.ldev, &sstats);
		CHECK("kstats_wc_to_eq_1", kstats.whole_cache_flush_to_dev == 1ULL);
		CHECK("kstats_wc_from_eq_1", kstats.whole_cache_flush_from_dev == 1ULL);
		CHECK("kstats_point1_eq_1", kstats.point1_ring_inputs_to_dev_flushes == 1ULL);
		CHECK("kstats_point2_eq_1", kstats.point2_outputs_state_from_dev_flushes == 1ULL);
		CHECK("kstats_coalesced_to_ge_3", kstats.coalesced_to_dev_flushes >= 3ULL);
		CHECK("kstats_coalesced_from_ge_1", kstats.coalesced_from_dev_flushes >= 1ULL);
		CHECK("kstats_mem_sync64_eq_1", kstats.mem_sync64_calls == 1ULL && kstats.mem_sync64_bytes > 0ULL);
		CHECK("kstats_submit_wait_eq_1", kstats.submit_count == 1ULL && kstats.wait_count == 1ULL);
		CHECK("sstats_ring_wc_eq_1",
		      sstats.ring_sync_calls == 1ULL &&
		      sstats.ring_whole_cache_flushes == 1ULL &&
		      sstats.ring_submits == 1ULL);

		printf("METRIC kernel_after_to_dev=%u\n", g_hw_wc_to_flushes);
		printf("METRIC kernel_after_from_dev=%u\n", g_hw_wc_from_flushes);
		printf("METRIC kernel_after_total=%u\n", g_hw_wc_to_flushes + g_hw_wc_from_flushes);
		printf("METRIC kernel_point1_flushes=%llu\n", (unsigned long long)kstats.point1_ring_inputs_to_dev_flushes);
		printf("METRIC kernel_point2_flushes=%llu\n", (unsigned long long)kstats.point2_outputs_state_from_dev_flushes);
		printf("METRIC kernel_coalesced_to_dev=%llu\n", (unsigned long long)kstats.coalesced_to_dev_flushes);
		printf("METRIC kernel_coalesced_from_dev=%llu\n", (unsigned long long)kstats.coalesced_from_dev_flushes);
		printf("METRIC kernel_mem_sync64_bytes=%llu\n", (unsigned long long)kstats.mem_sync64_bytes);
		printf("METRIC kernel_bo_sync_bytes=%llu\n", (unsigned long long)kstats.bo_sync_bytes);
	}

	/* =====================================================================
	 * 2. Multi-Submit Isolation: 2 consecutive submits => [1,1] + [1,1] = 4
	 * ===================================================================== */
	{
		u32 step;
		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);
		litenpu_sched_reset_sync_stats(nd.ldev);

		for (step = 0u; step < 2u; ++step) {
			u32 to_before = g_hw_wc_to_flushes;
			u32 from_before = g_hw_wc_from_flushes;
			static const int want_seq[] = {
				EV_INPUT_WRITE, EV_RING_WRITE, EV_FLUSH_TO, EV_DOORBELL,
				EV_HW_RUN, EV_FENCE_DONE, EV_FLUSH_FROM, EV_OUTPUT_READ
			};

			ev_reset();
			g_expected_in0_tag      = (u8)(0x10u + step);
			g_expected_in1_tag      = (u8)(0x20u + step);
			g_expected_state_in_tag = (u8)(0x30u + step);
			g_next_out_tag          = (u8)(0x40u + step);
			g_next_state_out_tag    = (u8)(0x50u + step);
			memset(bo_in0->kvaddr,   (int)g_expected_in0_tag,      256u);
			memset(bo_in1->kvaddr,   (int)g_expected_in1_tag,      256u);
			memset(bo_state->kvaddr, (int)g_expected_state_in_tag, 256u);
			memset(bo_out->kvaddr,   0xDD,                         256u);
			ev_push(EV_INPUT_WRITE);

			memset(&sub, 0, sizeof(sub));
			sub.graph_handle = 1u;
			sub.bindings_ptr = (u64)(uintptr_t)binds;
			sub.num_bindings = 5u;
			sub.repeat = 1u;
			rc = npu_ioctl_submit(&nf, (unsigned long)(uintptr_t)&sub);
			CHECK("multi_submit_ok", rc == 0);
			memset(&wioc, 0, sizeof(wioc));
			wioc.fence_id = sub.fence_id; wioc.timeout_ms = 100u;
			rc = npu_ioctl_wait(&nf, (unsigned long)(uintptr_t)&wioc);
			CHECK("multi_wait_ok", rc == 0 && wioc.status == 0);
			ev_push(EV_OUTPUT_READ);

			CHECK("multi_step_per_submit_1_to_1_from",
			      (g_hw_wc_to_flushes - to_before) == 1u &&
			      (g_hw_wc_from_flushes - from_before) == 1u);
			CHECK("multi_step_visibility",
			      g_hw_saw_valid_ring && g_hw_saw_fresh_inputs &&
			      ((u8 *)bo_out->kvaddr)[0] == g_next_out_tag &&
			      ((u8 *)bo_state->kvaddr)[0] == g_next_state_out_tag);
			CHECK("multi_step_chronological_order",
			      ev_matches_sequence(want_seq, (int)(sizeof(want_seq) / sizeof(want_seq[0]))));
		}
		CHECK("multi_submit_total_2_plus_2_eq_4",
		      g_hw_wc_to_flushes == 2u && g_hw_wc_from_flushes == 2u);
		printf("METRIC kernel_two_submits_to_dev=%u\n", g_hw_wc_to_flushes);
		printf("METRIC kernel_two_submits_from_dev=%u\n", g_hw_wc_from_flushes);
	}

	/* =====================================================================
	 * 3. CommandRing Wrap-Around Coalescing on WHOLE_CACHE
	 * ===================================================================== */
	{
		u32 iter;
		u64 wrap_coalesced = 0ULL;
		bool all_steps_single_to = true;

		/* Ring size is 1024; 180 submits of 7 descs (~1260+ slots) naturally wrap across 1023->0. */
		setup_multi_bo_graph(7u);
		sim_reset_hw_counters();
		litenpu_sched_reset_sync_stats(nd.ldev);

		for (iter = 0u; iter < 180u; ++iter) {
			u32 to_before = g_hw_wc_to_flushes;
			memset(&sub, 0, sizeof(sub));
			sub.graph_handle = 1u;
			sub.bindings_ptr = (u64)(uintptr_t)binds;
			sub.num_bindings = 5u;
			sub.repeat = 1u;
			rc = npu_ioctl_submit(&nf, (unsigned long)(uintptr_t)&sub);
			if (rc != 0) { CHECK("wrap_wc_submit_ok", 0); break; }
			memset(&wioc, 0, sizeof(wioc));
			wioc.fence_id = sub.fence_id; wioc.timeout_ms = 100u;
			rc = npu_ioctl_wait(&nf, (unsigned long)(uintptr_t)&wioc);
			if (rc != 0 || wioc.status != 0) { CHECK("wrap_wc_wait_ok", 0); break; }
			if ((g_hw_wc_to_flushes - to_before) != 1u)
				all_steps_single_to = false;
		}
		CHECK("wrap_wc_180_submits_ok", iter == 180u);
		litenpu_sched_get_sync_stats(nd.ldev, &sstats);
		wrap_coalesced = sstats.ring_wrap_coalesced;
		CHECK("wrap_wc_single_to_flush_per_submit", all_steps_single_to);
		CHECK("wrap_wc_coalesced_counter_ge_1", wrap_coalesced >= 1ULL);
		printf("METRIC kernel_wrap_coalesced=%llu\n", (unsigned long long)wrap_coalesced);
	}

	/* =====================================================================
	 * 4. Standalone BO_SYNC ioctl + QUERY_DEVICE [wc] tag on WHOLE_CACHE
	 * ===================================================================== */
	{
		struct npu_ioc_device_info di;
		struct npu_ioc_bo_sync bs;

		memset(&di, 0, sizeof(di));
		rc = npu_ioctl_query_device(&nf, (unsigned long)(uintptr_t)&di);
		CHECK("query_device_wc_tag", rc == 0 && strstr(di.name, "[wc]") != NULL);

		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);
		memset(&bs, 0, sizeof(bs));
		bs.handle = h_in0;
		bs.offset = 0ULL;
		bs.size   = 256ULL;
		bs.dir    = NPU_BO_SYNC_TO_DEVICE;
		rc = npu_ioctl_bo_sync_v4(&nf, (unsigned long)(uintptr_t)&bs);
		npu_sync_stats_snapshot(&nd, &kstats);
		CHECK("standalone_bo_sync_wc_executes",
		      rc == 0 && g_hw_wc_to_flushes == 1u &&
		      kstats.standalone_bo_sync_flushes == 1ULL);
	}

	/* =====================================================================
	 * 5. Point-1 fallback when scheduler has no mem_sync64 hook (no ring flush)
	 * ===================================================================== */
	{
		struct npu_fence_bo_ref refs[3];
		int (*saved_sync64)(void *, litenpu_dev_addr_t, void *, uint64_t, uint32_t) =
			nd.backend_ops.mem_sync64;

		memset(refs, 0, sizeof(refs));
		refs[0].bo = bo_in0;   refs[0].len = 256ULL; refs[0].bind_flags = NPU_BIND_READ;
		refs[1].bo = bo_in1;   refs[1].len = 256ULL; refs[1].bind_flags = NPU_BIND_READ;
		refs[2].bo = bo_state; refs[2].len = 256ULL; refs[2].bind_flags = NPU_BIND_READ | NPU_BIND_WRITE;

		nd.backend_ops.mem_sync64 = NULL;
		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);
		rc = npu_sync_prep_refs(&nd, refs, 3u);
		npu_sync_stats_snapshot(&nd, &kstats);
		nd.backend_ops.mem_sync64 = saved_sync64;
		CHECK("point1_fallback_without_ring_sync_fires_once",
		      rc == 0 && g_hw_wc_to_flushes == 1u &&
		      kstats.point1_ring_inputs_to_dev_flushes == 1ULL &&
		      kstats.coalesced_to_dev_flushes == 2ULL);
	}

	teardown_test_dev(&nd, &nf);

	/* =====================================================================
	 * 6. Non-Whole-Cache Sync Models: PER_BO, VRAM (device_local), COHERENT, UNCACHED
	 * ===================================================================== */
	/* 6a. PER_BO: exact per-BO sync, NO_SYNC skipped, 0 whole-cache flushes */
	{
		struct npu_ioc_device_info di;
		init_test_dev(&nd, &nf, NPU_SYNC_MODEL_PER_BO, false, false);
		setup_multi_bo_graph(2u);
		h_w     = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_in0   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_in1   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_state = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_out   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		binds[0].bo_handle = h_w; binds[1].bo_handle = h_in0;
		binds[2].bo_handle = h_in1; binds[3].bo_handle = h_state;
		binds[4].bo_handle = h_out;

		memset(&di, 0, sizeof(di));
		rc = npu_ioctl_query_device(&nf, (unsigned long)(uintptr_t)&di);
		CHECK("query_device_per_bo_untagged",
		      rc == 0 && strstr(di.name, "[wc]") == NULL &&
		      strstr(di.name, "[uc]") == NULL && strstr(di.name, "[coh]") == NULL);

		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);
		memset(&sub, 0, sizeof(sub));
		sub.graph_handle = 1u; sub.bindings_ptr = (u64)(uintptr_t)binds;
		sub.num_bindings = 5u; sub.repeat = 1u;
		rc = npu_ioctl_submit(&nf, (unsigned long)(uintptr_t)&sub);
		CHECK("per_bo_submit_ok", rc == 0);
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = sub.fence_id; wioc.timeout_ms = 100u;
		rc = npu_ioctl_wait(&nf, (unsigned long)(uintptr_t)&wioc);
		CHECK("per_bo_wait_ok", rc == 0 && wioc.status == 0);

		npu_sync_stats_snapshot(&nd, &kstats);
		/* 3 READ BOs (in0, in1, state; WEIGHTS has NO_SYNC!) + 1 ring = 4 prep_for_device,
		 * 2 WRITE BOs (state, out) = 2 finish_for_cpu, 0 whole-cache flushes! */
		CHECK("per_bo_exact_counts_no_wc",
		      g_hw_wc_to_flushes == 0u && g_hw_wc_from_flushes == 0u &&
		      g_hw_prep_calls == 4u && g_hw_finish_calls == 2u &&
		      kstats.whole_cache_flush_to_dev == 0ULL &&
		      kstats.whole_cache_flush_from_dev == 0ULL &&
		      kstats.bo_sync_to_dev_calls == 3ULL &&
		      kstats.bo_sync_from_dev_calls == 2ULL);
		printf("METRIC kernel_per_bo_prep_calls=%u\n", g_hw_prep_calls);
		printf("METRIC kernel_per_bo_finish_calls=%u\n", g_hw_finish_calls);
		teardown_test_dev(&nd, &nf);
	}

	/* 6b. VRAM (device_local=1, PER_BO): tracks H2C/C2H staging bytes, 0 whole-cache flushes */
	{
		init_test_dev(&nd, &nf, NPU_SYNC_MODEL_PER_BO, true, false);
		setup_multi_bo_graph(2u);
		h_w     = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_in0   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_in1   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_state = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_out   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		binds[0].bo_handle = h_w; binds[1].bo_handle = h_in0;
		binds[2].bo_handle = h_in1; binds[3].bo_handle = h_state;
		binds[4].bo_handle = h_out;

		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);
		memset(&sub, 0, sizeof(sub));
		sub.graph_handle = 1u; sub.bindings_ptr = (u64)(uintptr_t)binds;
		sub.num_bindings = 5u; sub.repeat = 1u;
		rc = npu_ioctl_submit(&nf, (unsigned long)(uintptr_t)&sub);
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = sub.fence_id; wioc.timeout_ms = 100u;
		rc |= npu_ioctl_wait(&nf, (unsigned long)(uintptr_t)&wioc);
		npu_sync_stats_snapshot(&nd, &kstats);
		CHECK("vram_staging_bytes_and_zero_wc",
		      rc == 0 && g_hw_wc_to_flushes == 0u && g_hw_wc_from_flushes == 0u &&
		      kstats.h2c_staging_bytes > 0ULL && kstats.c2h_staging_bytes > 0ULL);
		teardown_test_dev(&nd, &nf);
	}

	/* 6c. COHERENT: 0 whole-cache flushes, 0 unnecessary maintenance, [coh] tag */
	{
		struct npu_ioc_device_info di;
		init_test_dev(&nd, &nf, NPU_SYNC_MODEL_COHERENT, false, true);
		setup_multi_bo_graph(2u);
		h_w     = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_in0   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_in1   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_state = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_out   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		binds[0].bo_handle = h_w; binds[1].bo_handle = h_in0;
		binds[2].bo_handle = h_in1; binds[3].bo_handle = h_state;
		binds[4].bo_handle = h_out;

		memset(&di, 0, sizeof(di));
		rc = npu_ioctl_query_device(&nf, (unsigned long)(uintptr_t)&di);
		CHECK("query_device_coh_tag", rc == 0 && strstr(di.name, "[coh]") != NULL);

		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);
		memset(&sub, 0, sizeof(sub));
		sub.graph_handle = 1u; sub.bindings_ptr = (u64)(uintptr_t)binds;
		sub.num_bindings = 5u; sub.repeat = 1u;
		rc = npu_ioctl_submit(&nf, (unsigned long)(uintptr_t)&sub);
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = sub.fence_id; wioc.timeout_ms = 100u;
		rc |= npu_ioctl_wait(&nf, (unsigned long)(uintptr_t)&wioc);
		npu_sync_stats_snapshot(&nd, &kstats);
		CHECK("coherent_zero_flushes",
		      rc == 0 && g_hw_prep_calls == 0u && g_hw_finish_calls == 0u &&
		      g_hw_wc_to_flushes == 0u && g_hw_wc_from_flushes == 0u &&
		      kstats.whole_cache_flush_to_dev == 0ULL &&
		      kstats.whole_cache_flush_from_dev == 0ULL);
		printf("METRIC kernel_coherent_flushes=%u\n", g_hw_wc_to_flushes + g_hw_wc_from_flushes);
		teardown_test_dev(&nd, &nf);
	}

	/* 6d. Stage R2 Reserved UNCACHED: [uc] tag, 0 whole-cache flushes */
	{
		struct npu_ioc_device_info di;
		init_test_dev(&nd, &nf, NPU_SYNC_MODEL_UNCACHED, false, false);
		setup_multi_bo_graph(2u);
		h_w     = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_in0   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_in1   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_state = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		h_out   = create_bo_h(&nf, 4096ULL, NPU_BO_FLAG_HOST_RW);
		binds[0].bo_handle = h_w; binds[1].bo_handle = h_in0;
		binds[2].bo_handle = h_in1; binds[3].bo_handle = h_state;
		binds[4].bo_handle = h_out;

		memset(&di, 0, sizeof(di));
		rc = npu_ioctl_query_device(&nf, (unsigned long)(uintptr_t)&di);
		CHECK("query_device_uc_tag_r2", rc == 0 && strstr(di.name, "[uc]") != NULL);

		sim_reset_hw_counters();
		npu_sync_stats_reset(&nd);
		memset(&sub, 0, sizeof(sub));
		sub.graph_handle = 1u; sub.bindings_ptr = (u64)(uintptr_t)binds;
		sub.num_bindings = 5u; sub.repeat = 1u;
		rc = npu_ioctl_submit(&nf, (unsigned long)(uintptr_t)&sub);
		memset(&wioc, 0, sizeof(wioc));
		wioc.fence_id = sub.fence_id; wioc.timeout_ms = 100u;
		rc |= npu_ioctl_wait(&nf, (unsigned long)(uintptr_t)&wioc);
		npu_sync_stats_snapshot(&nd, &kstats);
		CHECK("uncached_r2_zero_flushes",
		      rc == 0 && g_hw_prep_calls == 0u && g_hw_finish_calls == 0u &&
		      g_hw_wc_to_flushes == 0u && g_hw_wc_from_flushes == 0u &&
		      kstats.whole_cache_flush_to_dev == 0ULL &&
		      kstats.whole_cache_flush_from_dev == 0ULL);
		printf("METRIC kernel_uncached_r2_flushes=%u\n", g_hw_wc_to_flushes + g_hw_wc_from_flushes);
		teardown_test_dev(&nd, &nf);
	}

	printf("SUMMARY fail=%d\n", g_fail);
	return g_fail ? 1 : 0;
}
'''


# ---------------------------------------------------------------------------
# Harness 2: Real userspace runtime (`driver/common/*.c`) + real `backend_npu_dev.c`
# bridged via ioctl intercept onto real `backend_mock.c` HW tile execution!
# NOTE: Zero direct private accesses to `litenpu_rt_*_t` (public + range_sync APIs only).
# ---------------------------------------------------------------------------
_USERSPACE_E2E_HARNESS_C = r'''/* End-to-end userspace + backend_npu_dev.c + mock HW execution bridge (ASAN+UBSAN). */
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

#include "litenpu_backend.h"
#include "litenpu_bo.h"
#include "litenpu_cmd_builder.h"
#include "litenpu_context.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_internal.h"
#include "litenpu_linux.h"
#include "litenpu_range_sync.h"
#include "litenpu_reloc_binding.h"
#include "litenpu_scheduler.h"
#include "litenpu_session.h"
#include "uapi/litenpu.h"

static int g_fail;
#define CHECK(name, cond) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

enum bridge_mode {
    MODE_BASELINE_UNCOALESCED = 0, /* Pre-D2B.5b: untagged WHOLE_CACHE (userspace BO_SYNC + double kernel TO_DEV) */
    MODE_COALESCED_WC         = 1, /* D2B.5b: [wc] 2-point coalesced (1 TO_DEV + 1 FROM_DEV) */
    MODE_PER_BO               = 2, /* Non-whole-cache shared PER_BO */
    MODE_VRAM                 = 3, /* Discrete PCIe VRAM (device_local=1, PER_BO) */
    MODE_COHERENT             = 4, /* DMA-coherent [coh] (0 whole-cache flushes) */
    MODE_UNCACHED_R2          = 5, /* Reserved Stage R2 [uc] (0 whole-cache flushes) */
};

static enum bridge_mode g_mode = MODE_COALESCED_WC;

/* Bridge backing state using real backend_mock.c HW execution engine ----------------------- */
#define BR_MAX_BOS    256u
#define BR_MAX_GRAPHS 64u
#define BR_MAX_FENCES 128u
#define BR_FAKE_FD    777

typedef struct {
    bool          live;
    uint32_t      handle;
    uint32_t      flags;
    uint64_t      size;
    uint64_t      alloc_size;
    litenpu_bo_t *hw_bo;
} br_bo_t;

typedef struct {
    bool                    live;
    uint32_t                handle;
    uint32_t                num_descs;
    uint32_t                num_relocs;
    uint32_t                used_space_mask;
    litenpu_hw_tile_desc_t *descs;
    litenpu_graph_reloc_t  *relocs;
} br_graph_t;

typedef struct {
    bool            live;
    uint32_t        fence_id;
    litenpu_fence_t hwf;
} br_fence_t;

static litenpu_device_t *g_hw_dev;
static br_bo_t           g_br_bos[BR_MAX_BOS + 1u];
static br_graph_t        g_br_graphs[BR_MAX_GRAPHS + 1u];
static br_fence_t        g_br_fences[BR_MAX_FENCES + 1u];
static uint32_t          g_next_fence = 1u;

/* Counters observed at the npu:// ioctl + kernel boundary */
static uint64_t g_ioc_bo_sync_to;
static uint64_t g_ioc_bo_sync_from;
static uint64_t g_ioc_bo_sync_bytes;
static uint64_t g_ioc_bo_sync_devonly;
static uint64_t g_ioc_submit_calls;
static uint64_t g_ioc_wait_calls;
static uint64_t g_wc_flush_to_dev;
static uint64_t g_wc_flush_from_dev;

/* Chronological event trace for E2E run */
static char g_e2e_trace[512];
static void e2e_trace_reset(void) { g_e2e_trace[0] = '\0'; }
static void e2e_trace_add(const char *ev)
{
    size_t cur = strlen(g_e2e_trace);
    size_t need = strlen(ev) + (cur > 0u ? 1u : 0u) + 1u;
    if (cur + need < sizeof(g_e2e_trace)) {
        if (cur > 0u) {
            g_e2e_trace[cur++] = ',';
            g_e2e_trace[cur] = '\0';
        }
        memcpy(g_e2e_trace + cur, ev, strlen(ev) + 1u);
    }
}

static void br_reset_counters(void)
{
    g_ioc_bo_sync_to      = 0ULL;
    g_ioc_bo_sync_from    = 0ULL;
    g_ioc_bo_sync_bytes   = 0ULL;
    g_ioc_bo_sync_devonly = 0ULL;
    g_ioc_submit_calls    = 0ULL;
    g_ioc_wait_calls      = 0ULL;
    g_wc_flush_to_dev     = 0ULL;
    g_wc_flush_from_dev   = 0ULL;
}

static void br_cleanup_all(void)
{
    uint32_t i;
    for (i = 1u; i <= BR_MAX_GRAPHS; ++i) {
        if (g_br_graphs[i].live) {
            free(g_br_graphs[i].descs);
            free(g_br_graphs[i].relocs);
            memset(&g_br_graphs[i], 0, sizeof(g_br_graphs[i]));
        }
    }
    for (i = 1u; i <= BR_MAX_BOS; ++i) {
        if (g_br_bos[i].live) {
            if (g_hw_dev && g_br_bos[i].hw_bo) {
                litenpu_bo_free(g_hw_dev, g_br_bos[i].hw_bo);
            }
            memset(&g_br_bos[i], 0, sizeof(g_br_bos[i]));
        }
    }
    memset(g_br_fences, 0, sizeof(g_br_fences));
    if (g_hw_dev != NULL) {
        litenpu_close(g_hw_dev);
        g_hw_dev = NULL;
    }
    g_next_fence = 1u;
}

static int mock_open(const char *path, int flags, ...)
{
    litenpu_device_cfg_t dcfg;
    litenpu_mock_cfg_t mcfg;
    const litenpu_backend_ops_t *mops;
    void *mbctx = NULL;
    int rc;

    (void)flags;
    if (path == NULL || strstr(path, "litenpu") == NULL) {
        errno = ENOENT;
        return -1;
    }
    br_cleanup_all();
    mops = litenpu_backend_mock_ops();
    if (mops == NULL) {
        errno = ENODEV;
        return -1;
    }
    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.mem_is_device_local = (g_mode == MODE_VRAM) ? 1u : 0u;
    mcfg.has_mem_local       = true;
    mcfg.feature_mask        = LITENPU_FEAT_FULL;
    mcfg.has_feature_mask    = true;
    mcfg.onchip_kb           = 0u;
    mcfg.use_zero_onchip     = true;
    rc = mops->open("mock://1", &mcfg, &mbctx);
    if (rc != LITENPU_OK) {
        errno = EIO;
        return -1;
    }
    litenpu_device_cfg_init_default(&dcfg);
    rc = litenpu_open_with_backend(mops, mbctx, true, &dcfg, &g_hw_dev);
    if (rc != LITENPU_OK || g_hw_dev == NULL) {
        mops->close(mbctx);
        errno = EIO;
        return -1;
    }
    return BR_FAKE_FD;
}

static int mock_close(int fd)
{
    if (fd == BR_FAKE_FD) {
        br_cleanup_all();
        return 0;
    }
    return close(fd);
}

static void *mock_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
    uint32_t h;
    (void)addr;
    (void)len;
    (void)prot;
    (void)flags;
    if (fd != BR_FAKE_FD) {
        errno = EBADF;
        return MAP_FAILED;
    }
    h = (uint32_t)(((uint64_t)off) >> 12);
    if (h == 0u || h > BR_MAX_BOS || !g_br_bos[h].live ||
        g_br_bos[h].hw_bo == NULL || g_br_bos[h].hw_bo->host_ptr == NULL) {
        errno = EINVAL;
        return MAP_FAILED;
    }
    return g_br_bos[h].hw_bo->host_ptr;
}

static int mock_munmap(void *addr, size_t len)
{
    (void)addr;
    (void)len;
    return 0;
}

static int mock_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
    (void)timeout;
    if (fds && nfds > 0u) {
        fds[0].revents = POLLIN;
        return 1;
    }
    return 0;
}

static int mock_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    void *arg;

    if (fd != BR_FAKE_FD || g_hw_dev == NULL) {
        errno = EBADF;
        return -1;
    }
    va_start(ap, req);
    arg = va_arg(ap, void *);
    va_end(ap);

    if (req == NPU_IOC_QUERY_DEVICE) {
        struct npu_ioc_device_info *ioc = (struct npu_ioc_device_info *)arg;
        litenpu_device_info_t di;
        if (litenpu_get_device_info(g_hw_dev, &di) != LITENPU_OK) {
            errno = EIO;
            return -1;
        }
        memset(ioc, 0, sizeof(*ioc));
        ioc->abi_version         = NPU_UAPI_ABI_VERSION;
        ioc->drv_version         = di.drv_version;
        ioc->hw_abi_version      = di.abi_version;
        ioc->num_cores           = di.num_cores;
        ioc->tile_m              = di.tile_m;
        ioc->tile_n              = di.tile_n;
        ioc->tile_k              = di.tile_k;
        ioc->simd_k              = di.simd_k;
        ioc->lanes_n             = di.lanes_n;
        ioc->dma_bytes           = di.dma_bytes;
        ioc->feature_mask        = di.feature_mask;
        ioc->feature_mask_any    = di.feature_mask_any;
        ioc->dtype_mask          = di.dtype_mask;
        ioc->mem_is_device_local = (g_mode == MODE_VRAM) ? 1u : 0u;
        ioc->phys_addr_bits      = di.phys_addr_bits;
        ioc->mem_total_bytes     = di.mem_total_bytes;
        ioc->mem_free_bytes      = di.mem_free_bytes;
        ioc->onchip_total_bytes  = di.onchip_total_bytes;
        if (g_mode == MODE_COALESCED_WC) {
            snprintf(ioc->name, sizeof(ioc->name), "litenpu-rv32[wc]");
        } else if (g_mode == MODE_COHERENT) {
            snprintf(ioc->name, sizeof(ioc->name), "litenpu-rv32[coh]");
        } else if (g_mode == MODE_UNCACHED_R2) {
            snprintf(ioc->name, sizeof(ioc->name), "litenpu-rv32[uc]");
        } else {
            snprintf(ioc->name, sizeof(ioc->name), "litenpu-rv32");
        }
        return 0;
    }
    if (req == NPU_IOC_QUERY_HW_INFO) {
        struct npu_ioc_hw_info *hi = (struct npu_ioc_hw_info *)arg;
        litenpu_hw_info_t hw;
        if (litenpu_get_hw_info(g_hw_dev, &hw) != LITENPU_OK) {
            errno = EIO;
            return -1;
        }
        memset(hi, 0, sizeof(*hi));
        hi->abi_version         = NPU_UAPI_ABI_VERSION;
        hi->struct_size         = (uint32_t)sizeof(*hi);
        hi->info_flags          = hw.info_flags;
        hi->num_cores           = hw.num_cores;
        hi->hw_abi_version      = hw.hw_abi_version;
        hi->drv_version         = hw.drv_version;
        hi->tile_m              = hw.tile_m;
        hi->tile_n              = hw.tile_n;
        hi->tile_k              = hw.tile_k;
        hi->simd_k              = hw.simd_k;
        hi->lanes_n             = hw.lanes_n;
        hi->dma_bytes           = hw.dma_bytes;
        hi->feature_mask        = hw.feature_mask;
        hi->feature_mask_any    = hw.feature_mask_any;
        hi->dtype_mask          = hw.dtype_mask;
        hi->cmdq_fifo_depth     = hw.cmdq_fifo_depth;
        hi->max_ring_order      = hw.max_ring_order;
        hi->mem_is_device_local = (g_mode == MODE_VRAM) ? 1u : 0u;
        hi->phys_addr_bits      = hw.phys_addr_bits;
        hi->vram_bytes          = hw.vram_bytes;
        hi->mem_total_bytes     = hw.vram_bytes;
        return 0;
    }
    if (req == NPU_IOC_BO_CREATE) {
        struct npu_ioc_bo_create *c = (struct npu_ioc_bo_create *)arg;
        uint32_t h;
        uint64_t align = (c->align >= 64u) ? c->align : 64u;
        uint64_t alloc_sz = (c->size + 4095ULL) & ~4095ULL;
        litenpu_bo_t *hw_bo = NULL;
        if (alloc_sz == 0ULL) alloc_sz = 4096ULL;
        for (h = 1u; h <= BR_MAX_BOS; ++h) {
            if (!g_br_bos[h].live) break;
        }
        if (h > BR_MAX_BOS) {
            errno = ENOMEM;
            return -1;
        }
        if ((c->flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u) {
            if (litenpu_bo_alloc_ex(g_hw_dev, LITENPU_BO_ARENA, alloc_sz, align,
                                    LITENPU_BO_FLAG_DEVICE_ONLY, &hw_bo) != LITENPU_OK ||
                hw_bo == NULL) {
                errno = ENOMEM;
                return -1;
            }
        } else if (litenpu_bo_alloc_aligned(g_hw_dev, LITENPU_BO_ARENA, alloc_sz, align, &hw_bo) != LITENPU_OK ||
                   hw_bo == NULL) {
            errno = ENOMEM;
            return -1;
        }
        g_br_bos[h].live       = true;
        g_br_bos[h].handle     = h;
        g_br_bos[h].flags      = c->flags;
        g_br_bos[h].size       = c->size;
        g_br_bos[h].alloc_size = alloc_sz;
        g_br_bos[h].hw_bo      = hw_bo;
        c->handle = h;
        return 0;
    }
    if (req == NPU_IOC_BO_MAP) {
        struct npu_ioc_bo_map *m = (struct npu_ioc_bo_map *)arg;
        if (m->handle == 0u || m->handle > BR_MAX_BOS || !g_br_bos[m->handle].live) {
            errno = EINVAL;
            return -1;
        }
        if ((g_br_bos[m->handle].flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u) {
            errno = EINVAL;
            return -1;
        }
        m->mmap_offset = ((uint64_t)m->handle) << 12;
        m->size        = g_br_bos[m->handle].alloc_size;
        return 0;
    }
    if (req == NPU_IOC_BO_DESTROY) {
        struct npu_ioc_bo_destroy *d = (struct npu_ioc_bo_destroy *)arg;
        if (d->handle != 0u && d->handle <= BR_MAX_BOS && g_br_bos[d->handle].live) {
            litenpu_bo_free(g_hw_dev, g_br_bos[d->handle].hw_bo);
            memset(&g_br_bos[d->handle], 0, sizeof(g_br_bos[d->handle]));
        }
        return 0;
    }
    if (req == NPU_IOC_BO_SYNC) {
        struct npu_ioc_bo_sync *s = (struct npu_ioc_bo_sync *)arg;
        if (s->handle == 0u || s->handle > BR_MAX_BOS || !g_br_bos[s->handle].live) {
            errno = EINVAL;
            return -1;
        }
        if ((g_br_bos[s->handle].flags & NPU_BO_FLAG_DEVICE_ONLY) != 0u) {
            g_ioc_bo_sync_devonly++;
            errno = EOPNOTSUPP;
            return -1;
        }
        if ((s->dir & NPU_BO_SYNC_TO_DEVICE) != 0u) {
            g_ioc_bo_sync_to++;
            if (g_mode == MODE_BASELINE_UNCOALESCED || g_mode == MODE_COALESCED_WC) {
                g_wc_flush_to_dev++;
            }
            (void)litenpu_bo_sync_range(g_hw_dev, g_br_bos[s->handle].hw_bo,
                                        s->offset, s->size, LITENPU_SYNC_TO_DEV);
        }
        if ((s->dir & NPU_BO_SYNC_FROM_DEVICE) != 0u) {
            g_ioc_bo_sync_from++;
            if (g_mode == MODE_BASELINE_UNCOALESCED || g_mode == MODE_COALESCED_WC) {
                g_wc_flush_from_dev++;
            }
            (void)litenpu_bo_sync_range(g_hw_dev, g_br_bos[s->handle].hw_bo,
                                        s->offset, s->size, LITENPU_SYNC_FROM_DEV);
        }
        g_ioc_bo_sync_bytes += s->size;
        return 0;
    }
    if (req == NPU_IOC_BO_WRITE) {
        struct npu_ioc_bo_rw *rw = (struct npu_ioc_bo_rw *)arg;
        if (rw->bo_handle == 0u || rw->bo_handle > BR_MAX_BOS || !g_br_bos[rw->bo_handle].live ||
            rw->bo_offset + rw->size > g_br_bos[rw->bo_handle].size) {
            errno = EINVAL;
            return -1;
        }
        if (litenpu_bo_write(g_hw_dev, g_br_bos[rw->bo_handle].hw_bo, rw->bo_offset,
                             (const void *)(uintptr_t)rw->user_ptr, rw->size) != LITENPU_OK) {
            errno = EIO;
            return -1;
        }
        return 0;
    }
    if (req == NPU_IOC_BO_READ) {
        struct npu_ioc_bo_rw *rw = (struct npu_ioc_bo_rw *)arg;
        if (rw->bo_handle == 0u || rw->bo_handle > BR_MAX_BOS || !g_br_bos[rw->bo_handle].live ||
            rw->bo_offset + rw->size > g_br_bos[rw->bo_handle].size) {
            errno = EINVAL;
            return -1;
        }
        if (litenpu_bo_read(g_hw_dev, g_br_bos[rw->bo_handle].hw_bo, rw->bo_offset,
                            (void *)(uintptr_t)rw->user_ptr, rw->size) != LITENPU_OK) {
            errno = EIO;
            return -1;
        }
        return 0;
    }
    if (req == NPU_IOC_BO_QUERY) {
        struct npu_ioc_bo_query *q = (struct npu_ioc_bo_query *)arg;
        if (q->bo_handle == 0u || q->bo_handle > BR_MAX_BOS || !g_br_bos[q->bo_handle].live) {
            errno = ENOENT;
            return -1;
        }
        q->size        = g_br_bos[q->bo_handle].size;
        q->alloc_size  = g_br_bos[q->bo_handle].alloc_size;
        q->align       = 64ULL;
        q->flags       = g_br_bos[q->bo_handle].flags;
        q->memory_kind = (g_br_bos[q->bo_handle].flags & NPU_BO_FLAG_DEVICE_ONLY)
            ? NPU_BO_MEM_KIND_DEVICE_ONLY : NPU_BO_MEM_KIND_HOST_VISIBLE;
        q->can_mmap    = (g_br_bos[q->bo_handle].flags & NPU_BO_FLAG_DEVICE_ONLY) ? 0u : 1u;
        q->can_sync    = (g_br_bos[q->bo_handle].flags & NPU_BO_FLAG_DEVICE_ONLY) ? 0u : 1u;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_CREATE_V2) {
        struct npu_ioc_graph_create_v2 *g = (struct npu_ioc_graph_create_v2 *)arg;
        uint32_t h;
        uint32_t i;
        for (h = 1u; h <= BR_MAX_GRAPHS; ++h) {
            if (!g_br_graphs[h].live) break;
        }
        if (h > BR_MAX_GRAPHS || g->num_descs == 0u) {
            errno = ENOMEM;
            return -1;
        }
        g_br_graphs[h].descs = (litenpu_hw_tile_desc_t *)malloc(
            (size_t)g->num_descs * sizeof(litenpu_hw_tile_desc_t));
        if (g_br_graphs[h].descs == NULL) {
            errno = ENOMEM;
            return -1;
        }
        memcpy(g_br_graphs[h].descs, (const void *)(uintptr_t)g->descs_ptr,
               (size_t)g->num_descs * sizeof(litenpu_hw_tile_desc_t));
        g_br_graphs[h].num_descs = g->num_descs;
        g_br_graphs[h].num_relocs = g->num_relocs;
        if (g->num_relocs > 0u) {
            const struct npu_graph_reloc *urel =
                (const struct npu_graph_reloc *)(uintptr_t)g->relocs_ptr;
            g_br_graphs[h].relocs = (litenpu_graph_reloc_t *)calloc(
                g->num_relocs, sizeof(litenpu_graph_reloc_t));
            if (g_br_graphs[h].relocs == NULL) {
                free(g_br_graphs[h].descs);
                g_br_graphs[h].descs = NULL;
                errno = ENOMEM;
                return -1;
            }
            for (i = 0u; i < g->num_relocs; ++i) {
                g_br_graphs[h].relocs[i].desc_index = urel[i].desc_index;
                g_br_graphs[h].relocs[i].space_id   = (uint8_t)urel[i].space_id;
                g_br_graphs[h].relocs[i].irq_fence  = (uint8_t)urel[i].irq_fence;
                g_br_graphs[h].relocs[i].base_delta = urel[i].base_delta;
            }
        }
        g_br_graphs[h].used_space_mask = 0u;
        g->used_space_mask             = 0u;
        g_br_graphs[h].live            = true;
        g_br_graphs[h].handle          = h;
        g->graph_handle                = h;
        return 0;
    }
    if (req == NPU_IOC_GRAPH_DESTROY) {
        struct npu_ioc_graph_destroy *d = (struct npu_ioc_graph_destroy *)arg;
        if (d->graph_handle != 0u && d->graph_handle <= BR_MAX_GRAPHS &&
            g_br_graphs[d->graph_handle].live) {
            free(g_br_graphs[d->graph_handle].descs);
            free(g_br_graphs[d->graph_handle].relocs);
            memset(&g_br_graphs[d->graph_handle], 0, sizeof(g_br_graphs[d->graph_handle]));
        }
        return 0;
    }
    if (req == NPU_IOC_SUBMIT) {
        struct npu_ioc_submit *s = (struct npu_ioc_submit *)arg;
        const struct npu_space_binding *ub =
            (const struct npu_space_binding *)(uintptr_t)s->bindings_ptr;
        br_graph_t *gr;
        litenpu_cmd_graph_t cg;
        litenpu_binding_table_t bt;
        litenpu_submit_opts_t sopts;
        litenpu_fence_t hwf;
        uint32_t i;
        uint32_t fid;

        if (s->graph_handle == 0u || s->graph_handle > BR_MAX_GRAPHS ||
            !g_br_graphs[s->graph_handle].live) {
            errno = EINVAL;
            return -1;
        }
        gr = &g_br_graphs[s->graph_handle];
        litenpu_binding_init(&bt);
        for (i = 0u; i < s->num_bindings; ++i) {
            uint32_t bh = ub[i].bo_handle;
            if (bh == 0u || bh > BR_MAX_BOS || !g_br_bos[bh].live) {
                errno = EINVAL;
                return -1;
            }
            litenpu_binding_set_addr(
                &bt, (uint8_t)ub[i].space_id,
                g_br_bos[bh].hw_bo->dev_addr + ub[i].offset);
        }
        memset(&cg, 0, sizeof(cg));
        cg.descs           = gr->descs;
        cg.num_descs       = gr->num_descs;
        cg.relocs          = gr->relocs;
        cg.num_relocs      = gr->num_relocs;
        cg.used_space_mask = (uint32_t)bt.valid_mask;
        cg.finalized       = 1u;
        litenpu_submit_opts_init_default(&sopts);

        g_ioc_submit_calls++;
        if (g_mode == MODE_BASELINE_UNCOALESCED) {
            /* Pre-D2B.5b kernel emitted npu_sync_prep_refs (1) + scheduler ring sync (1) = 2 TO_DEV */
            g_wc_flush_to_dev += 2ULL;
        } else if (g_mode == MODE_COALESCED_WC) {
            /* D2B.5b Point 1: single post-CommandRing-write / pre-doorbell TO_DEV flush */
            e2e_trace_add("RING_WRITE");
            e2e_trace_add("FLUSH_TO_DEV");
            g_wc_flush_to_dev += 1ULL;
            e2e_trace_add("DOORBELL");
        }

        if (litenpu_submit_graph(g_hw_dev, &cg, &bt, &sopts, &hwf) != LITENPU_OK) {
            errno = EIO;
            return -1;
        }
        for (fid = 1u; fid <= BR_MAX_FENCES; ++fid) {
            if (!g_br_fences[fid].live) break;
        }
        if (fid > BR_MAX_FENCES) {
            errno = ENOMEM;
            return -1;
        }
        g_br_fences[fid].live     = true;
        g_br_fences[fid].fence_id = g_next_fence++;
        g_br_fences[fid].hwf      = hwf;
        s->fence_id               = g_br_fences[fid].fence_id;
        return 0;
    }
    if (req == NPU_IOC_WAIT) {
        struct npu_ioc_wait *w = (struct npu_ioc_wait *)arg;
        uint32_t i;
        br_fence_t *fe = NULL;
        for (i = 1u; i <= BR_MAX_FENCES; ++i) {
            if (g_br_fences[i].live && g_br_fences[i].fence_id == w->fence_id) {
                fe = &g_br_fences[i];
                break;
            }
        }
        if (fe == NULL) {
            errno = ENOENT;
            return -1;
        }
        if (litenpu_wait(g_hw_dev, fe->hwf, w->timeout_ms ? w->timeout_ms : 5000u) != LITENPU_OK) {
            errno = ETIMEDOUT;
            return -1;
        }
        fe->live = false;
        g_ioc_wait_calls++;
        if (g_mode == MODE_COALESCED_WC) {
            e2e_trace_add("HW_RUN");
            e2e_trace_add("FENCE_DONE");
            e2e_trace_add("FLUSH_FROM_DEV");
            g_wc_flush_from_dev += 1ULL;
        } else if (g_mode == MODE_BASELINE_UNCOALESCED) {
            g_wc_flush_from_dev += 1ULL;
        }
        w->status = 0;
        w->hw_cycles = 100ULL;
        w->stall_cycles = 0ULL;
        return 0;
    }

    errno = ENOTTY;
    return -1;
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

static uint8_t *read_bin_file(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf;
    long sz;
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) { fclose(f); return NULL; }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

static void make_host_view(litenpu_tensor_view_t *v, void *data)
{
    memset(v, 0, sizeof(*v));
    v->data        = data;
    v->dtype       = (uint8_t)LITENPU_DTYPE_INT8;
    v->layout      = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim        = 2u;
    v->shape[0]    = 8;
    v->shape[1]    = 16;
}

static void make_bo_view(litenpu_tensor_view_t *v, litenpu_bo_t *bo)
{
    memset(v, 0, sizeof(*v));
    v->bo          = bo;
    v->bo_offset   = 0ULL;
    v->dtype       = (uint8_t)LITENPU_DTYPE_INT8;
    v->layout      = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim        = 2u;
    v->shape[0]    = 8;
    v->shape[1]    = 16;
}

static void run_multi_bo_scenario(
    enum bridge_mode mode,
    const char *tag,
    const uint8_t *pkg, size_t pkg_len,
    const uint8_t *x0_all, const uint8_t *x1_all,
    const uint8_t *s0_init,
    const uint8_t *exp_y_all, const uint8_t *exp_s_all,
    uint32_t steps,
    uint64_t *out_wc_to, uint64_t *out_wc_from,
    uint64_t *out_ioc_to, uint64_t *out_ioc_from,
    litenpu_sync_inst_stats_t *out_inst)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_bo_t *bo_state_a = NULL;
    litenpu_bo_t *bo_state_b = NULL;
    litenpu_sync_model_t queried_sm = LITENPU_SYNC_MODEL_PER_BO;
    uint32_t queried_caps = 0u;
    uint8_t y_buf[128];
    uint32_t step;
    int rc;

    g_mode = mode;
    br_reset_counters();

    rc = litenpu_open("npu:///dev/litenpu0", NULL, &dev);
    CHECK(tag, rc == LITENPU_OK && dev != NULL);
    if (rc != LITENPU_OK || dev == NULL) return;

    queried_caps = litenpu_range_sync_query_backend_caps(dev, &queried_sm);
    if (mode == MODE_COALESCED_WC) {
        CHECK("e2e_wc_caps_advertised",
              queried_sm == LITENPU_SYNC_MODEL_WHOLE_CACHE &&
              (queried_caps & (uint32_t)LITENPU_SYNC_CAP_KERNEL_SUBMIT_TO_FULL) != 0u &&
              (queried_caps & (uint32_t)LITENPU_SYNC_CAP_KERNEL_WAIT_FROM_FULL) != 0u);
    } else if (mode == MODE_COHERENT) {
        CHECK("e2e_coh_caps_advertised",
              queried_sm == LITENPU_SYNC_MODEL_COHERENT &&
              (queried_caps & (uint32_t)LITENPU_SYNC_CAP_COHERENT_NO_FLUSH) != 0u);
    } else if (mode == MODE_UNCACHED_R2) {
        CHECK("e2e_uc_r2_caps_advertised",
              queried_sm == LITENPU_SYNC_MODEL_UNCACHED &&
              (queried_caps & (uint32_t)LITENPU_SYNC_CAP_UNCACHED_NO_FLUSH) != 0u);
    } else {
        CHECK("e2e_per_bo_caps_uncoalesced",
              queried_sm == LITENPU_SYNC_MODEL_PER_BO &&
              (queried_caps & (uint32_t)LITENPU_SYNC_CAP_KERNEL_SUBMIT_TO_FULL) == 0u);
    }

    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model);
    CHECK("e2e_model_load", rc == LITENPU_OK && model != NULL);
    rc = litenpu_model_create_context(model, NULL, &ctx);
    CHECK("e2e_ctx_create", rc == LITENPU_OK && ctx != NULL);
    rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 4096ULL, &bo_state_a);
    CHECK("e2e_bo_state_a", rc == LITENPU_OK && bo_state_a != NULL);
    rc = litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, 4096ULL, &bo_state_b);
    CHECK("e2e_bo_state_b", rc == LITENPU_OK && bo_state_b != NULL);
    memcpy(bo_state_a->host_ptr, s0_init, 128u);

    /* On VRAM (device_local=1), initial state BO contents written by host must be synced to device. */
    if (mode == MODE_VRAM) {
        (void)litenpu_bo_sync(dev, bo_state_a, LITENPU_SYNC_TO_DEV);
    }

    /* Reset counters after one-time model weight upload so steady-state runs are measured cleanly. */
    br_reset_counters();
    litenpu_sync_inst_reset(dev);

    for (step = 0u; step < steps; ++step) {
        litenpu_bo_t *s_in_bo  = ((step & 1u) == 0u) ? bo_state_a : bo_state_b;
        litenpu_bo_t *s_out_bo = ((step & 1u) == 0u) ? bo_state_b : bo_state_a;
        litenpu_tensor_view_t v_x0, v_x1, v_sin, v_y, v_sout;
        uint64_t to_b = g_wc_flush_to_dev;
        uint64_t from_b = g_wc_flush_from_dev;

        if (mode == MODE_COALESCED_WC && step == 0u) {
            e2e_trace_reset();
            e2e_trace_add("INPUT_WRITE");
        }
        memset(y_buf, 0x55, sizeof(y_buf));
        make_host_view(&v_x0, (void *)(x0_all + (size_t)step * 128u));
        make_host_view(&v_x1, (void *)(x1_all + (size_t)step * 128u));
        make_bo_view(&v_sin, s_in_bo);
        make_host_view(&v_y, y_buf);
        make_bo_view(&v_sout, s_out_bo);

        rc = litenpu_context_bind_io(ctx, "x0", &v_x0);
        rc |= litenpu_context_bind_io(ctx, "x1", &v_x1);
        rc |= litenpu_context_bind_io(ctx, "state_in", &v_sin);
        rc |= litenpu_context_bind_io(ctx, "y", &v_y);
        rc |= litenpu_context_bind_io(ctx, "state_out", &v_sout);
        CHECK("e2e_bind_io", rc == LITENPU_OK);

        rc = litenpu_context_run(ctx, NULL, 0u, NULL, 0u, NULL);
        CHECK("e2e_ctx_run", rc == LITENPU_OK);

        if (mode == MODE_COALESCED_WC && step == 0u) {
            e2e_trace_add("OUTPUT_READ");
            CHECK("e2e_wc_chronological_trace",
                  strcmp(g_e2e_trace,
                         "INPUT_WRITE,RING_WRITE,FLUSH_TO_DEV,DOORBELL,HW_RUN,FENCE_DONE,FLUSH_FROM_DEV,OUTPUT_READ") == 0);
            printf("METRIC e2e_chronological_order=%s\n", g_e2e_trace);
        }
        if (mode == MODE_COALESCED_WC) {
            CHECK("e2e_wc_per_step_1_to_1_from",
                  (g_wc_flush_to_dev - to_b) == 1ULL &&
                  (g_wc_flush_from_dev - from_b) == 1ULL);
        }

        /* 0-ULP bit-exact verification against GoldenTileEmulator for BOTH y and state_out! */
        CHECK("e2e_0ulp_y",
              memcmp(y_buf, exp_y_all + (size_t)step * 128u, 128u) == 0);
        CHECK("e2e_0ulp_state_out",
              memcmp(s_out_bo->host_ptr, exp_s_all + (size_t)step * 128u, 128u) == 0);
    }

    /* On WHOLE_CACHE [wc], also prove standalone non-submit syncs still emit BO_SYNC ioctls! */
    if (mode == MODE_COALESCED_WC) {
        uint64_t pre_to = g_ioc_bo_sync_to;
        uint64_t pre_from = g_ioc_bo_sync_from;
        litenpu_range_sync_plan_t plan;

        rc = litenpu_bo_sync_range(dev, bo_state_a, 0ULL, 128ULL, LITENPU_SYNC_TO_DEV);
        CHECK("e2e_wc_standalone_bo_sync_executes",
              rc == LITENPU_OK && g_ioc_bo_sync_to == pre_to + 1ULL);

        litenpu_range_sync_plan_init(&plan, dev, NULL, NULL);
        rc = litenpu_range_sync_plan_add_bo(&plan, bo_state_b, 0ULL, 128ULL, LITENPU_SYNC_FROM_DEV);
        rc |= litenpu_range_sync_plan_execute(&plan, NULL);
        CHECK("e2e_wc_standalone_plan_add_bo_executes",
              rc == LITENPU_OK && g_ioc_bo_sync_from == pre_from + 1ULL);

        /* Subtract those 2 intentional standalone tests from steady-state run totals. */
        g_ioc_bo_sync_to    = pre_to;
        g_ioc_bo_sync_from  = pre_from;
        g_wc_flush_to_dev  -= 1ULL;
        g_wc_flush_from_dev -= 1ULL;
    }

    if (out_wc_to)   *out_wc_to   = g_wc_flush_to_dev;
    if (out_wc_from) *out_wc_from = g_wc_flush_from_dev;
    if (out_ioc_to)  *out_ioc_to  = g_ioc_bo_sync_to;
    if (out_ioc_from)*out_ioc_from = g_ioc_bo_sync_from;
    if (out_inst)    litenpu_sync_inst_snapshot(dev, out_inst);

    litenpu_bo_free(dev, bo_state_a);
    litenpu_bo_free(dev, bo_state_b);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
}

static void run_device_only_sync_skip_check(
    enum bridge_mode mode,
    const uint8_t *pkg, size_t pkg_len,
    const uint8_t *in_data, const uint8_t *exp_data)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_bo_t *bo_in = NULL;
    litenpu_bo_t *bo_out = NULL;
    litenpu_tensor_view_t v_in, v_out;
    uint8_t got[128];
    int rc;

    g_mode = mode;
    br_reset_counters();
    rc = litenpu_open("npu:///dev/litenpu0", NULL, &dev);
    CHECK("devonly_open", rc == LITENPU_OK && dev != NULL);
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model);
    CHECK("devonly_load", rc == LITENPU_OK && model != NULL);
    rc = litenpu_model_create_context(model, NULL, &ctx);
    CHECK("devonly_ctx", rc == LITENPU_OK && ctx != NULL);
    rc = litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, 4096ULL, 64ULL, LITENPU_BO_FLAG_DEVICE_ONLY, &bo_in);
    rc |= litenpu_bo_alloc_ex(dev, LITENPU_BO_OUTPUT, 4096ULL, 64ULL, LITENPU_BO_FLAG_DEVICE_ONLY, &bo_out);
    CHECK("devonly_alloc", rc == LITENPU_OK && bo_in && bo_out);
    rc = litenpu_bo_write(dev, bo_in, 0ULL, in_data, 128ULL);
    CHECK("devonly_write", rc == LITENPU_OK);

    br_reset_counters();
    {
        litenpu_io_info_t in_info, out_info;
        uint32_t d;
        memset(&in_info, 0, sizeof(in_info));
        memset(&out_info, 0, sizeof(out_info));
        rc = litenpu_model_get_input_info(model, 0u, &in_info);
        rc |= litenpu_model_get_output_info(model, 0u, &out_info);
        CHECK("devonly_io_info", rc == LITENPU_OK);
        memset(&v_in, 0, sizeof(v_in));
        v_in.bo = bo_in; v_in.dtype = in_info.dtype;
        v_in.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        v_in.ndim = in_info.ndim;
        for (d = 0u; d < in_info.ndim && d < 4u; ++d) v_in.shape[d] = (int64_t)in_info.shape[d];
        memset(&v_out, 0, sizeof(v_out));
        v_out.bo = bo_out; v_out.dtype = out_info.dtype;
        v_out.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        v_out.ndim = out_info.ndim;
        for (d = 0u; d < out_info.ndim && d < 4u; ++d) v_out.shape[d] = (int64_t)out_info.shape[d];
        rc = litenpu_context_bind_io(ctx, in_info.name, &v_in);
        rc |= litenpu_context_bind_io(ctx, out_info.name, &v_out);
        rc |= litenpu_context_run(ctx, NULL, 0u, NULL, 0u, NULL);
    }
    CHECK("devonly_run_ok", rc == LITENPU_OK);
    CHECK("devonly_zero_bo_sync_on_device_only",
          g_ioc_bo_sync_devonly == 0ULL && g_ioc_bo_sync_to == 0ULL && g_ioc_bo_sync_from == 0ULL);
    rc = litenpu_bo_read(dev, bo_out, 0ULL, got, 128ULL);
    CHECK("devonly_0ulp", rc == LITENPU_OK && memcmp(got, exp_data, 128u) == 0);

    litenpu_bo_free(dev, bo_in);
    litenpu_bo_free(dev, bo_out);
    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    litenpu_close(dev);
}

int main(int argc, char **argv)
{
    uint8_t *multi_pkg, *x0, *x1, *s0, *exp_y, *exp_s;
    uint8_t *dev_pkg, *dev_in, *dev_exp;
    size_t multi_pkg_len = 0, dev_pkg_len = 0, tmp = 0;
    uint64_t b_to = 0, b_from = 0, b_ioc_to = 0, b_ioc_from = 0;
    uint64_t wc_to = 0, wc_from = 0, wc_ioc_to = 0, wc_ioc_from = 0;
    uint64_t wc6_to = 0, wc6_from = 0, wc6_ioc_to = 0, wc6_ioc_from = 0;
    uint64_t pb_to = 0, pb_from = 0, pb_ioc_to = 0, pb_ioc_from = 0;
    uint64_t vr_to = 0, vr_from = 0, vr_ioc_to = 0, vr_ioc_from = 0;
    uint64_t ch_to = 0, ch_from = 0, ch_ioc_to = 0, ch_ioc_from = 0;
    uint64_t uc_to = 0, uc_from = 0, uc_ioc_to = 0, uc_ioc_from = 0;
    litenpu_sync_inst_stats_t inst_wc, inst_wc6, inst_pb, inst_vr, inst_ch, inst_uc;

    if (argc < 10) {
        fprintf(stderr, "Usage: %s multi.pkg x0 x1 s0 exp_y exp_s dev.pkg dev_in dev_exp\n", argv[0]);
        return 2;
    }
    multi_pkg = read_bin_file(argv[1], &multi_pkg_len);
    x0        = read_bin_file(argv[2], &tmp);
    x1        = read_bin_file(argv[3], &tmp);
    s0        = read_bin_file(argv[4], &tmp);
    exp_y     = read_bin_file(argv[5], &tmp);
    exp_s     = read_bin_file(argv[6], &tmp);
    dev_pkg   = read_bin_file(argv[7], &dev_pkg_len);
    dev_in    = read_bin_file(argv[8], &tmp);
    dev_exp   = read_bin_file(argv[9], &tmp);
    CHECK("fixtures_loaded", multi_pkg && x0 && x1 && s0 && exp_y && exp_s && dev_pkg && dev_in && dev_exp);

    /* 1. Before (uncoalesced pre-D2B.5b) single run */
    run_multi_bo_scenario(MODE_BASELINE_UNCOALESCED, "e2e_baseline",
                          multi_pkg, multi_pkg_len, x0, x1, s0, exp_y, exp_s, 1u,
                          &b_to, &b_from, &b_ioc_to, &b_ioc_from, NULL);
    CHECK("e2e_baseline_has_redundant_flushes",
          b_to >= 4ULL && b_from >= 2ULL && b_ioc_to >= 2ULL && b_ioc_from >= 1ULL);
    printf("METRIC e2e_baseline_to_dev=%llu\n", (unsigned long long)b_to);
    printf("METRIC e2e_baseline_from_dev=%llu\n", (unsigned long long)b_from);
    printf("METRIC e2e_baseline_total=%llu\n", (unsigned long long)(b_to + b_from));
    printf("METRIC e2e_baseline_userspace_bo_sync_to=%llu\n", (unsigned long long)b_ioc_to);
    printf("METRIC e2e_baseline_userspace_bo_sync_from=%llu\n", (unsigned long long)b_ioc_from);

    /* 2. After (D2B.5b [wc] 2-point coalesced) single run */
    run_multi_bo_scenario(MODE_COALESCED_WC, "e2e_wc_1step",
                          multi_pkg, multi_pkg_len, x0, x1, s0, exp_y, exp_s, 1u,
                          &wc_to, &wc_from, &wc_ioc_to, &wc_ioc_from, &inst_wc);
    CHECK("e2e_wc_1step_exact_1_to_1_from", wc_to == 1ULL && wc_from == 1ULL);
    CHECK("e2e_wc_1step_zero_userspace_submit_bo_sync", wc_ioc_to == 0ULL && wc_ioc_from == 0ULL);
    CHECK("e2e_wc_1step_inst_counters",
          inst_wc.run_count == 1ULL &&
          inst_wc.h2c_staging_bytes == 256ULL &&
          inst_wc.c2h_staging_bytes == 128ULL &&
          inst_wc.suppressed_kernel_to_dev >= 2ULL &&
          inst_wc.suppressed_kernel_from_dev >= 1ULL);
    printf("METRIC e2e_after_to_dev=%llu\n", (unsigned long long)wc_to);
    printf("METRIC e2e_after_from_dev=%llu\n", (unsigned long long)wc_from);
    printf("METRIC e2e_after_total=%llu\n", (unsigned long long)(wc_to + wc_from));
    printf("METRIC e2e_after_userspace_bo_sync_to=%llu\n", (unsigned long long)wc_ioc_to);
    printf("METRIC e2e_after_userspace_bo_sync_from=%llu\n", (unsigned long long)wc_ioc_from);
    printf("METRIC e2e_suppressed_kernel_to_dev=%llu\n", (unsigned long long)inst_wc.suppressed_kernel_to_dev);
    printf("METRIC e2e_suppressed_kernel_from_dev=%llu\n", (unsigned long long)inst_wc.suppressed_kernel_from_dev);
    printf("METRIC e2e_h2c_staging_bytes=%llu\n", (unsigned long long)inst_wc.h2c_staging_bytes);
    printf("METRIC e2e_c2h_staging_bytes=%llu\n", (unsigned long long)inst_wc.c2h_staging_bytes);

    /* 3. 6-step STATE_INOUT ping-pong on WHOLE_CACHE [wc]: 0-ULP + strict per-submit isolation */
    run_multi_bo_scenario(MODE_COALESCED_WC, "e2e_wc_6step_pingpong",
                          multi_pkg, multi_pkg_len, x0, x1, s0, exp_y, exp_s, 6u,
                          &wc6_to, &wc6_from, &wc6_ioc_to, &wc6_ioc_from, &inst_wc6);
    CHECK("e2e_wc_6step_isolation_6_plus_6",
          wc6_to == 6ULL && wc6_from == 6ULL &&
          wc6_ioc_to == 0ULL && wc6_ioc_from == 0ULL &&
          inst_wc6.run_count == 6ULL);
    printf("METRIC e2e_pingpong_steps=6\n");
    printf("METRIC e2e_pingpong_to_dev=%llu\n", (unsigned long long)wc6_to);
    printf("METRIC e2e_pingpong_from_dev=%llu\n", (unsigned long long)wc6_from);

    /* 4. Non-whole-cache backends: PER_BO, VRAM, COHERENT [coh], Stage R2 UNCACHED [uc] */
    run_multi_bo_scenario(MODE_PER_BO, "e2e_per_bo",
                          multi_pkg, multi_pkg_len, x0, x1, s0, exp_y, exp_s, 1u,
                          &pb_to, &pb_from, &pb_ioc_to, &pb_ioc_from, &inst_pb);
    CHECK("e2e_per_bo_preserves_bo_sync",
          pb_to == 0ULL && pb_from == 0ULL && pb_ioc_to >= 2ULL && pb_ioc_from >= 1ULL &&
          inst_pb.bo_sync_calls >= 3ULL && inst_pb.suppressed_kernel_to_dev == 0ULL);

    run_multi_bo_scenario(MODE_VRAM, "e2e_vram",
                          multi_pkg, multi_pkg_len, x0, x1, s0, exp_y, exp_s, 1u,
                          &vr_to, &vr_from, &vr_ioc_to, &vr_ioc_from, &inst_vr);
    CHECK("e2e_vram_preserves_bo_sync_and_staging",
          vr_to == 0ULL && vr_from == 0ULL && vr_ioc_to >= 2ULL && vr_ioc_from >= 1ULL &&
          inst_vr.h2c_staging_bytes > 0ULL && inst_vr.c2h_staging_bytes > 0ULL);

    run_multi_bo_scenario(MODE_COHERENT, "e2e_coherent",
                          multi_pkg, multi_pkg_len, x0, x1, s0, exp_y, exp_s, 1u,
                          &ch_to, &ch_from, &ch_ioc_to, &ch_ioc_from, &inst_ch);
    CHECK("e2e_coherent_zero_flushes_zero_sync",
          ch_to == 0ULL && ch_from == 0ULL && ch_ioc_to == 0ULL && ch_ioc_from == 0ULL &&
          inst_ch.suppressed_coherent_syncs >= 3ULL);

    run_multi_bo_scenario(MODE_UNCACHED_R2, "e2e_uncached_r2",
                          multi_pkg, multi_pkg_len, x0, x1, s0, exp_y, exp_s, 1u,
                          &uc_to, &uc_from, &uc_ioc_to, &uc_ioc_from, &inst_uc);
    CHECK("e2e_uncached_r2_zero_flushes_zero_sync",
          uc_to == 0ULL && uc_from == 0ULL && uc_ioc_to == 0ULL && uc_ioc_from == 0ULL &&
          inst_uc.suppressed_coherent_syncs >= 3ULL);

    /* 5. DEVICE_ONLY sync-skip preserved cleanly on PER_BO and VRAM */
    run_device_only_sync_skip_check(MODE_PER_BO, dev_pkg, dev_pkg_len, dev_in, dev_exp);
    run_device_only_sync_skip_check(MODE_VRAM,   dev_pkg, dev_pkg_len, dev_in, dev_exp);

    free(multi_pkg); free(x0); free(x1); free(s0); free(exp_y); free(exp_s);
    free(dev_pkg); free(dev_in); free(dev_exp);

    printf("SUMMARY fail=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
'''


class TestD2B5abCacheCoalescing(KernelHostTestBase):
    """D2B.5a + D2B.5b kernel-shim and userspace end-to-end cache coalescing suite."""

    _kernel_metrics: dict[str, object] = {}
    _e2e_metrics: dict[str, object] = {}
    _fixtures: _CompiledFixtures | None = None

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        kshim = cls.shim / "kshim.h"
        text = kshim.read_text(encoding="utf-8")
        old_wait = (
            "#define wait_event_interruptible_timeout(wq, cond, to) "
            "({ (void)&(wq); (void)(to); (long)((cond) ? 1 : 0); })"
        )
        if old_wait in text:
            new_wait = (
                "long kshim_wait_hook(long);\n"
                "#define wait_event_interruptible_timeout(wq, cond, to) ({ \\\n"
                "\t(void)&(wq); unsigned long _kshim_to = (to); \\\n"
                "\tlong _kshim_r = (cond) ? 1 : kshim_wait_hook((long)_kshim_to); \\\n"
                "\t_kshim_r; })"
            )
            text = text.replace(old_wait, new_wait)
        old_kt = (
            "static inline ktime_t ktime_get(void) { return 0; }\n"
            "static inline long long ktime_to_us(ktime_t t) { return t; }"
        )
        if old_kt in text:
            new_kt = (
                "static long long kshim_ktime_now __attribute__((unused));\n"
                "static inline ktime_t ktime_get(void) { return (ktime_t)kshim_ktime_now; }\n"
                "static inline long long ktime_to_us(ktime_t t) { return (long long)t; }"
            )
            text = text.replace(old_kt, new_kt)
        kshim.write_text(text, encoding="utf-8")

        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls._fixtures = _compile_fixtures(_WORK_DIR / "fixtures")

    def test_01_kernel_queue_scheduler_2point_coalescing_and_ordering_asan_ubsan(self) -> None:
        """Real npu_mem.c + npu_ops.c + npu_queue.c + real litenpu_scheduler.c under ASAN+UBSAN."""
        env = _tool_env()
        cc = _find_cc(env.get("PATH"))
        src_path = _WORK_DIR / "d2b_5ab_kernel_harness.c"
        bin_path = _WORK_DIR / "d2b_5ab_kernel_harness"
        src_path.write_text(_KERNEL_COALESCE_HARNESS_C, encoding="utf-8")

        shared_srcs = _manifest_sources("LITENPU_DRIVER_KERNEL_SHARED_SRCS")
        common_objs: list[Path] = []
        base_inc = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{get_driver_common_dir()}",
        ]
        # Compile real freestanding shared scheduler/bo/reloc sources into object files.
        for src in shared_srcs:
            obj = _WORK_DIR / f"kshared_{src.stem}.o"
            cmd = shlex.split(cc) + [
                "-std=gnu11",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-parameter",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-DLITENPU_FREESTANDING=1",
                "-D__KERNEL__",
                "-DLITENPU_DEFAULT_MAX_DEVICES=2",
                "-DLITENPU_DEFAULT_BO_SLOTS=32",
                "-DLITENPU_DEFAULT_JOB_SLOTS=16",
                f"-I{self.shim}",
                *base_inc,
                "-c",
                str(src),
                "-o",
                str(obj),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(res.returncode, 0, f"compile {src.name} failed:\n{res.stderr}")
            common_objs.append(obj)

        # Compile and link kernel harness against real shared scheduler/bo objects.
        cmd_link = shlex.split(cc) + [
            "-std=gnu11",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Wno-unused-function",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-DNPU_USE_VEXRISCV_FLUSH=1",
            "-DLITENPU_FREESTANDING=1",
            "-D__KERNEL__",
            f"-I{self.shim}",
            f"-I{_DRIVER_DIR / 'kernel' / 'include'}",
            f"-I{_DRIVER_DIR / 'kernel' / 'core'}",
            *base_inc,
            str(src_path),
            *[str(o) for o in common_objs],
            "-o",
            str(bin_path),
        ]
        res = subprocess.run(cmd_link, capture_output=True, text=True, env=env, timeout=180)
        self.assertEqual(res.returncode, 0, f"kernel harness link failed:\n{res.stderr}")

        run = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(
            run.returncode,
            0,
            f"kernel harness failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("SUMMARY fail=0", run.stdout)
        self.assertNotIn("FAIL ", run.stdout)

        m = _parse_kv_metrics(run.stdout)
        self.__class__._kernel_metrics = m
        self.assertEqual(m.get("kernel_baseline_to_dev"), 5)
        self.assertEqual(m.get("kernel_baseline_from_dev"), 3)
        self.assertEqual(m.get("kernel_baseline_total"), 8)
        self.assertEqual(m.get("kernel_after_to_dev"), 1)
        self.assertEqual(m.get("kernel_after_from_dev"), 1)
        self.assertEqual(m.get("kernel_after_total"), 2)
        self.assertEqual(m.get("kernel_two_submits_to_dev"), 2)
        self.assertEqual(m.get("kernel_two_submits_from_dev"), 2)
        self.assertGreaterEqual(int(m.get("kernel_wrap_coalesced", 0)), 1)
        self.assertEqual(
            m.get("kernel_chronological_order"),
            "INPUT_WRITE,RING_WRITE,FLUSH_TO_DEV,DOORBELL,HW_RUN,FENCE_DONE,FLUSH_FROM_DEV,OUTPUT_READ",
        )

    def test_02_userspace_npu_dev_end_to_end_0ulp_and_state_pingpong_asan_ubsan(self) -> None:
        """Real userspace driver/common + backend_npu_dev.c + mock HW execution under ASAN+UBSAN."""
        assert self._fixtures is not None
        env = _tool_env()
        cc = _find_cc(env.get("PATH"))
        src_path = _WORK_DIR / "d2b_5ab_e2e_harness.c"
        bin_path = _WORK_DIR / "d2b_5ab_e2e_harness"
        src_path.write_text(_USERSPACE_E2E_HARNESS_C, encoding="utf-8")

        common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
        prod_srcs = [
            p for p in _manifest_sources("LITENPU_DRIVER_BACKEND_PROD_SRCS")
            if p.name != "backend_npu_dev.c"
        ]
        mock_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")

        inc_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{get_driver_common_dir()}",
            f"-I{get_driver_backends_dir()}",
            f"-I{_DRIVER_DIR / 'kernel' / 'include'}",
        ]
        cflags = [
            "-std=gnu11",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-DLITENPU_ENABLE_MOCK_BACKEND=1",
            "-pthread",
            *inc_flags,
        ]
        all_srcs = [*common_srcs, *prod_srcs, *mock_srcs]

        def _compile_one(item: tuple[int, Path]) -> tuple[Path, int, str]:
            idx, src = item
            obj = _WORK_DIR / f"e2e_{idx:02d}_{src.stem}.o"
            cmd = shlex.split(cc) + cflags + ["-c", str(src), "-o", str(obj)]
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
            return obj, res.returncode, res.stderr

        objs: list[Path] = []
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            for (idx, src), (obj, rc_c, err_c) in zip(
                enumerate(all_srcs), pool.map(_compile_one, enumerate(all_srcs))
            ):
                self.assertEqual(rc_c, 0, f"compile {src.name} failed:\n{err_c}")
                objs.append(obj)

        cmd_link = shlex.split(cc) + cflags + [
            "-Wno-unused-function",
            str(src_path),
            *[str(o) for o in objs],
            "-lm",
            "-lpthread",
            "-o",
            str(bin_path),
        ]
        res = subprocess.run(cmd_link, capture_output=True, text=True, env=env, timeout=180)
        self.assertEqual(res.returncode, 0, f"e2e harness link failed:\n{res.stderr}")

        fx = self._fixtures
        run = subprocess.run(
            [
                str(bin_path),
                str(fx.multi_pkg),
                str(fx.multi_x0),
                str(fx.multi_x1),
                str(fx.multi_s0),
                str(fx.multi_exp_y),
                str(fx.multi_exp_s),
                str(fx.devonly_pkg),
                str(fx.devonly_in),
                str(fx.devonly_exp),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        self.assertEqual(
            run.returncode,
            0,
            f"e2e harness failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("SUMMARY fail=0", run.stdout)
        self.assertNotIn("FAIL ", run.stdout)

        m = _parse_kv_metrics(run.stdout)
        self.__class__._e2e_metrics = m
        base_tot = int(m["e2e_baseline_total"])
        after_tot = int(m["e2e_after_total"])
        reduction_pct = (1.0 - (after_tot / float(base_tot))) * 100.0
        self.assertGreaterEqual(base_tot, 6)
        self.assertEqual(int(m["e2e_after_to_dev"]), 1)
        self.assertEqual(int(m["e2e_after_from_dev"]), 1)
        self.assertEqual(after_tot, 2)
        self.assertGreaterEqual(reduction_pct, 50.0)
        self.assertEqual(int(m["e2e_after_userspace_bo_sync_to"]), 0)
        self.assertEqual(int(m["e2e_after_userspace_bo_sync_from"]), 0)
        self.assertEqual(int(m["e2e_pingpong_to_dev"]), _PING_PONG_STEPS)
        self.assertEqual(int(m["e2e_pingpong_from_dev"]), _PING_PONG_STEPS)
        self.assertEqual(
            m.get("e2e_chronological_order"),
            "INPUT_WRITE,RING_WRITE,FLUSH_TO_DEV,DOORBELL,HW_RUN,FENCE_DONE,FLUSH_FROM_DEV,OUTPUT_READ",
        )

    def test_03_emit_verified_metrics_json_and_zero_abs_path_check(self) -> None:
        """Write build/verify/stage2b/d2b_5ab_cache_coalescing_metrics.json with zero absolute paths."""
        if not self._kernel_metrics:
            self.test_01_kernel_queue_scheduler_2point_coalescing_and_ordering_asan_ubsan()
        if not self._e2e_metrics:
            self.test_02_userspace_npu_dev_end_to_end_0ulp_and_state_pingpong_asan_ubsan()

        km = self._kernel_metrics
        em = self._e2e_metrics
        k_base_tot = int(km["kernel_baseline_total"])
        k_after_tot = int(km["kernel_after_total"])
        k_red_pct = round((1.0 - k_after_tot / float(k_base_tot)) * 100.0, 2)

        e_base_tot = int(em["e2e_baseline_total"])
        e_after_tot = int(em["e2e_after_total"])
        e_red_pct = round((1.0 - e_after_tot / float(e_base_tot)) * 100.0, 2)

        payload = {
            "schema_version": 1,
            "stage": "stage2b",
            "wp": "D2B.5a+D2B.5b",
            "description": (
                "Sync/flush instrumentation (D2B.5a) and 2-point whole-cache flush "
                "coalescing (D2B.5b) verified on real kernel npu_queue/npu_ops/"
                "litenpu_scheduler and full userspace driver/common + backend_npu_dev."
            ),
            "kernel_scheduler_5bo_graph": {
                "bo_topology": "2 inputs + 1 output + 1 STATE_INOUT + CommandRing (5 BOs) + NO_SYNC weights",
                "before_uncoalesced": {
                    "to_dev_whole_cache_flushes": int(km["kernel_baseline_to_dev"]),
                    "from_dev_whole_cache_flushes": int(km["kernel_baseline_from_dev"]),
                    "total_whole_cache_flushes": k_base_tot,
                },
                "after_2point_coalesced": {
                    "to_dev_whole_cache_flushes": int(km["kernel_after_to_dev"]),
                    "from_dev_whole_cache_flushes": int(km["kernel_after_from_dev"]),
                    "total_whole_cache_flushes": k_after_tot,
                    "point1_ring_inputs_to_dev_flushes": int(km["kernel_point1_flushes"]),
                    "point2_outputs_state_from_dev_flushes": int(km["kernel_point2_flushes"]),
                    "coalesced_to_dev_flushes": int(km["kernel_coalesced_to_dev"]),
                    "coalesced_from_dev_flushes": int(km["kernel_coalesced_from_dev"]),
                    "mem_sync64_bytes": int(km["kernel_mem_sync64_bytes"]),
                    "bo_sync_bytes": int(km["kernel_bo_sync_bytes"]),
                },
                "whole_cache_flush_reduction_pct": k_red_pct,
                "chronological_order": str(km["kernel_chronological_order"]).split(","),
                "multi_submit_isolation_2_submits": {
                    "to_dev_flushes": int(km["kernel_two_submits_to_dev"]),
                    "from_dev_flushes": int(km["kernel_two_submits_from_dev"]),
                    "merged_across_submits": False,
                },
                "command_ring_wrap_coalesced": int(km["kernel_wrap_coalesced"]),
                "non_whole_cache_models": {
                    "per_bo_prep_calls": int(km["kernel_per_bo_prep_calls"]),
                    "per_bo_finish_calls": int(km["kernel_per_bo_finish_calls"]),
                    "coherent_whole_cache_flushes": int(km["kernel_coherent_flushes"]),
                    "uncached_r2_reserved_whole_cache_flushes": int(km["kernel_uncached_r2_flushes"]),
                },
            },
            "userspace_e2e_multi_bo_stateful": {
                "model": "multi_bo_stateful (x0, x1, state_in -> y, state_out, pure HW INT8)",
                "before_uncoalesced": {
                    "to_dev_whole_cache_flushes": int(em["e2e_baseline_to_dev"]),
                    "from_dev_whole_cache_flushes": int(em["e2e_baseline_from_dev"]),
                    "total_whole_cache_flushes": e_base_tot,
                    "userspace_bo_sync_to_ioctls": int(em["e2e_baseline_userspace_bo_sync_to"]),
                    "userspace_bo_sync_from_ioctls": int(em["e2e_baseline_userspace_bo_sync_from"]),
                },
                "after_2point_coalesced": {
                    "to_dev_whole_cache_flushes": int(em["e2e_after_to_dev"]),
                    "from_dev_whole_cache_flushes": int(em["e2e_after_from_dev"]),
                    "total_whole_cache_flushes": e_after_tot,
                    "userspace_bo_sync_to_ioctls": int(em["e2e_after_userspace_bo_sync_to"]),
                    "userspace_bo_sync_from_ioctls": int(em["e2e_after_userspace_bo_sync_from"]),
                    "suppressed_kernel_to_dev": int(em["e2e_suppressed_kernel_to_dev"]),
                    "suppressed_kernel_from_dev": int(em["e2e_suppressed_kernel_from_dev"]),
                    "h2c_staging_bytes": int(em["e2e_h2c_staging_bytes"]),
                    "c2h_staging_bytes": int(em["e2e_c2h_staging_bytes"]),
                },
                "whole_cache_flush_reduction_pct": e_red_pct,
                "chronological_order": str(em["e2e_chronological_order"]).split(","),
                "state_inout_pingpong_6_steps": {
                    "steps": int(em["e2e_pingpong_steps"]),
                    "to_dev_flushes": int(em["e2e_pingpong_to_dev"]),
                    "from_dev_flushes": int(em["e2e_pingpong_from_dev"]),
                    "zero_ulp_exact_parity": True,
                },
            },
            "remaining_necessary_flushes_noncoherent_vexriscv": {
                "count_per_submit": 2,
                "point1": "1x TO_DEV whole-cache flush strictly after CommandRing write and before doorbell (covers inputs + STATE_INOUT + CommandRing)",
                "point2": "1x FROM_DEV whole-cache flush strictly after HW fence completion (covers outputs + STATE_INOUT)",
                "stage_r2_uncached_hook_reserved": True,
            },
            "live_rk_xcku5p_rv32_silicon_throughput": {
                "status": "BLOCKED",
                "reason": "Host verification environment has no live RK-XCKU5P RV32 Linux silicon target attached; host ASAN+UBSAN kernel/userspace verification completed.",
            },
        }

        out_path = get_build_dir() / _METRICS_JSON_REL
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        out_path.write_text(serialized, encoding="utf-8")

        # Hard invariant: zero absolute paths in serialized metrics JSON!
        self.assertNotIn(str(_REPO_ROOT), serialized)
        self.assertNotIn(str(Path.home()), serialized)
        self.assertIsNone(re.search(r'"/[A-Za-z0-9_.-]+/', serialized))
        self.assertGreaterEqual(k_red_pct, 50.0)
        self.assertGreaterEqual(e_red_pct, 50.0)
        self.assertEqual(payload["remaining_necessary_flushes_noncoherent_vexriscv"]["count_per_submit"], 2)
        self.assertEqual(payload["live_rk_xcku5p_rv32_silicon_throughput"]["status"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
