#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Point 1b precomputed exact-range sync schedule cache regressions.

Builds two deterministic v6 packages (a pure-HW single-segment synthetic GEMM
and the compiler's hybrid parametric deconv model), compiles a host C probe
against the canonical driver common sources + mock backend with test-only
executor/runtime counters enabled, and verifies:

* cold static-binding sync computes the exact-range schedule once and caches it;
* warm sync calls hit the schedule cache with zero tracker resolve / provenance
  range / first-validation-loop / per-slot stale-lookup calls, while syncing
  bit-identical BO_SYNC ranges (metrics calls/bytes/range/skip counters equal);
* pure-HW single-segment plans use the direct input/output fast path with zero
  tracker provenance scans even on the cold first use;
* workspace `grow_slices` binding-generation changes invalidate and rebuild the
  cache without changing synced bytes;
* direct-IO slot overrides participate in the static schedule cache keyed by an
  override binding signature: the first use builds an override schedule, warm
  repeats hit with zero tracker resolves and identical BO_SYNC metrics, and an
  override BO/offset change deterministically misses and rebuilds;
* repeated runner runs (per-segment TO/FROM phases) produce identical outputs
  on warm cache hits with zero tracker calls;
* workspace BO invalidation/lifecycle recovery, stale-BO grow and workspace reinit
  preserve exact sync metrics and warm cache-hit/zero-tracker/stale-scan counters.


P6.S2 verified the shared runtime.h full caller-allocated types and narrow
sync/model/workspace accessor/mutator declarations; P6.S3 migrates all probe
field accesses to those accessors while preserving stack allocation.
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

from litenpu.common import HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.mock_plan_runtime import build_synthetic_gemm_package
from test.harness.models import build_parametric_deconv_onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = get_build_dir("fix_p1b", "test_exec_sync_cache")
_PURE_PKG = _WORK_DIR / "pure_gemm.pkg.bin"
_HYBRID_PKG = _WORK_DIR / "hybrid_deconv.pkg.bin"
_PROBE_SRC = _WORK_DIR / "exec_sync_cache_probe.c"
_PROBE_BIN = _WORK_DIR / "exec_sync_cache_probe"

_HW_CFG = HardwareConfig(
    tile_m=16,
    tile_n=16,
    tile_k=16,
    simd_k=8,
    lanes_n=8,
    dma_bus_width=128,
    onchip_arena_bytes=0,
    features=HWFeature.FULL,
)


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if argv and shutil.which(argv[0]) is None:
            raise AssertionError(f"configured CC {argv[0]!r} not found")
        return cc
    for name in ("gcc", "cc", "clang"):
        found = shutil.which(name)
        if found:
            return found
    raise AssertionError("host C compiler required for sync schedule cache probe")


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_]+\.c", match.group(1))
    if not rels:
        raise AssertionError(f"{var_name} lists no C source in canonical driver/sources.mk")
    return [manifest_path.parent / rel for rel in rels]


def _compile_probe() -> Path:
    cc = _find_cc()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _PROBE_SRC.write_text(_PROBE_C, encoding="utf-8")
    env = get_tool_env(include_vivado=False)
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = _REPO_ROOT / "driver" / "kernel" / "include"
    manifest = _REPO_ROOT / "driver" / "sources.mk"
    common_srcs = sorted(com_dir.glob("*.c"))
    backend_srcs = _manifest_source_paths(manifest, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    all_srcs = [_PROBE_SRC, *common_srcs, *backend_srcs]
    obj_dir = _WORK_DIR / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    base_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-DLITENPU_TEST_EXEC_SYNC_COUNTERS",
        "-DLITENPU_TEST_BO_EPOCH_HOOKS",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
        f"-I{kernel_inc}",
    ]

    def _compile_one(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        is_backend = src.parent.resolve() == bak_dir.resolve()
        std = "-std=gnu99" if is_backend else "-std=c99"
        proc = subprocess.run(
            [cc, std, *base_flags, "-c", str(src), "-o", str(obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        return obj, proc

    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(8, len(all_srcs))) as pool:
        for src, (obj, proc) in zip(all_srcs, pool.map(_compile_one, all_srcs)):
            if proc.returncode != 0:
                raise AssertionError(
                    f"sync cache probe compile failed for {src.name}:\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            objs.append(obj)
    link = subprocess.run(
        [cc, "-pthread", *[str(o) for o in objs], "-lm", "-o", str(_PROBE_BIN)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if link.returncode != 0:
        raise AssertionError(
            f"sync cache probe link failed:\nSTDOUT:\n{link.stdout}\nSTDERR:\n{link.stderr}"
        )
    return _PROBE_BIN


def _build_fixtures() -> None:
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    syn = build_synthetic_gemm_package(
        num_steps=2, m=8, n=16, k=16, tile_m=16, tile_n=16, tile_k=16,
        simd_k=8, seed=20261217,
    )
    _PURE_PKG.write_bytes(syn.pkg_bytes)
    comp = pb.compile_onnx_to_v6_package(build_parametric_deconv_onnx(), hw_config=_HW_CFG)
    _HYBRID_PKG.write_bytes(bytes(comp.pkg_bytes))


def _run_probe(*args: str) -> dict[str, int]:
    proc = subprocess.run(
        [str(_PROBE_BIN), *args],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"sync cache probe failed rc={proc.returncode} args={args}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    fields: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        for token in line.split():
            if "=" in token:
                key, value = token.split("=", 1)
                try:
                    fields[key] = int(value, 0)
                except ValueError:
                    pass
    return fields


class TestExecSyncScheduleCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _build_fixtures()
        _compile_probe()

    def test_01_hybrid_static_cache_warm_counters_and_metrics(self) -> None:
        f = _run_probe("hybrid", str(_HYBRID_PKG))
        self.assertEqual(f.get("pure"), 0, f)
        self.assertEqual(f.get("to_rc1"), 0, f)
        self.assertEqual(f.get("to_rc2"), 0, f)
        self.assertEqual(f.get("to_metrics_equal"), 1, f)
        self.assertEqual(f.get("to_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("to_warm_cache_misses"), 0, f)
        self.assertEqual(f.get("to_warm_trk_resolve"), 0, f)
        self.assertEqual(f.get("to_warm_trk_to"), 0, f)
        self.assertEqual(f.get("to_warm_trk_from"), 0, f)
        self.assertEqual(f.get("to_warm_first_validation"), 0, f)
        self.assertEqual(f.get("to_warm_plan_add_slot"), 0, f)
        self.assertEqual(f.get("to_warm_steps_calls"), 1, f)
        self.assertEqual(f.get("to_warm_sync_begin"), 1, f)
        self.assertEqual(f.get("to_warm_slot_bo_ex"), 0, f)
        self.assertGreater(f.get("to_bytes", 0), 0, f)

        self.assertEqual(f.get("from_rc1"), 0, f)
        self.assertEqual(f.get("from_rc2"), 0, f)
        self.assertEqual(f.get("from_metrics_equal"), 1, f)
        self.assertEqual(f.get("from_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("from_warm_cache_misses"), 0, f)
        self.assertEqual(f.get("from_warm_trk_resolve"), 0, f)
        self.assertEqual(f.get("from_warm_trk_to"), 0, f)
        self.assertEqual(f.get("from_warm_trk_from"), 0, f)
        self.assertEqual(f.get("from_warm_first_validation"), 0, f)
        self.assertEqual(f.get("from_warm_plan_add_slot"), 0, f)
        self.assertEqual(f.get("from_warm_steps_calls"), 1, f)
        self.assertEqual(f.get("from_warm_sync_begin"), 1, f)
        self.assertEqual(f.get("from_warm_slot_bo_ex"), 0, f)
        self.assertGreater(f.get("from_bytes", 0), 0, f)
        self.assertEqual(f.get("side_linked"), 1, f)
        self.assertEqual(f.get("side_warm_rc"), 0, f)
        self.assertEqual(f.get("side_warm_rc2"), 0, f)
        self.assertEqual(f.get("side_warm_metrics_equal"), 1, f)
        self.assertEqual(f.get("side_warm_hits"), 1, f)
        self.assertEqual(f.get("side_warm_misses"), 0, f)
        self.assertEqual(f.get("side_warm_bind_stable"), 1, f)
        self.assertEqual(f.get("side_warm_mut_stable"), 1, f)
        self.assertEqual(f.get("side_warm_cbv_stable"), 1, f)
        self.assertEqual(f.get("side_warm_range_stable"), 1, f)

    def test_02_grow_slices_invalidates_and_direct_override_cache(self) -> None:
        f = _run_probe("hybrid", str(_HYBRID_PKG))
        self.assertEqual(f.get("grow_rc"), 0, f)
        self.assertEqual(f.get("grow_rc_sync"), 0, f)
        self.assertEqual(f.get("grow_cache_hits"), 0, f)
        self.assertEqual(f.get("grow_cache_misses"), 1, f)
        self.assertEqual(f.get("grow_bytes_equal"), 1, f)
        self.assertEqual(f.get("grow_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("grow_warm_metrics_equal"), 1, f)
        self.assertEqual(f.get("grow_warm_trk_resolve"), 0, f)

        self.assertEqual(f.get("ov_rc1"), 0, f)
        self.assertEqual(f.get("ov1_cache_hits"), 0, f)
        self.assertEqual(f.get("ov1_cache_misses"), 1, f)
        self.assertGreater(f.get("ov1_trk_resolve"), 0, f)
        self.assertGreater(f.get("ov1_bytes"), 0, f)

        self.assertEqual(f.get("ov_rc2"), 0, f)
        self.assertEqual(f.get("ov2_cache_hits"), 1, f)
        self.assertEqual(f.get("ov2_cache_misses"), 0, f)
        self.assertEqual(f.get("ov2_trk_resolve"), 0, f)
        self.assertEqual(f.get("ov2_trk_to"), 0, f)
        self.assertEqual(f.get("ov2_trk_from"), 0, f)
        self.assertEqual(f.get("ov2_first_validation"), 0, f)
        self.assertEqual(f.get("ov2_plan_add_slot"), 0, f)
        self.assertEqual(f.get("ov2_metrics_equal"), 1, f)
        self.assertEqual(f.get("ov2_bytes"), f.get("ov1_bytes"), f)
        self.assertEqual(f.get("ov2_calls"), f.get("ov1_calls"), f)

        # Changed override BO (new incarnation/size) invalidates the cached
        # override schedule and rebuilds exact ranges.
        self.assertEqual(f.get("ov3_rc"), 0, f)
        self.assertEqual(f.get("ov3_cache_hits"), 0, f)
        self.assertEqual(f.get("ov3_cache_misses"), 1, f)
        self.assertGreater(f.get("ov3_trk_resolve"), 0, f)

        # Changing only the override slot offset also invalidates and
        # rebuilds exact ranges (step 0 accesses slot 4 at logical offset
        # 1024, so base offset 64 maps cleanly to BO offset 960).
        self.assertEqual(f.get("ov4_base_rc"), 0, f)
        self.assertEqual(f.get("ov4_base_hits"), 0, f)
        self.assertEqual(f.get("ov4_base_misses"), 1, f)
        self.assertEqual(f.get("ov4_warm_rc"), 0, f)
        self.assertEqual(f.get("ov4_warm_hits"), 1, f)
        self.assertEqual(f.get("ov4_warm_misses"), 0, f)
        self.assertEqual(f.get("ov4_rc"), 0, f)
        self.assertEqual(f.get("ov4_cache_hits"), 0, f)
        self.assertEqual(f.get("ov4_cache_misses"), 1, f)
        self.assertGreater(f.get("ov4_trk_resolve"), 0, f)
        self.assertEqual(f.get("ov4_bytes_equal"), 1, f)

    def test_03_pure_hw_single_segment_fast_path(self) -> None:
        f = _run_probe("pure", str(_PURE_PKG))
        self.assertEqual(f.get("pure"), 1, f)
        self.assertEqual(f.get("to_rc1"), 0, f)
        self.assertEqual(f.get("to_rc2"), 0, f)
        self.assertEqual(f.get("to_cold_trk_resolve"), 0, f)
        self.assertEqual(f.get("to_cold_trk_to"), 0, f)
        self.assertEqual(f.get("to_cold_trk_from"), 0, f)
        self.assertEqual(f.get("to_cold_first_validation"), 1, f)
        self.assertEqual(f.get("to_cold_cache_misses"), 1, f)
        self.assertEqual(f.get("to_metrics_equal"), 1, f)
        self.assertEqual(f.get("to_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("to_warm_trk_resolve"), 0, f)
        self.assertEqual(f.get("to_warm_first_validation"), 0, f)
        self.assertGreater(f.get("to_bytes", 0), 0, f)

        self.assertEqual(f.get("from_rc1"), 0, f)
        self.assertEqual(f.get("from_rc2"), 0, f)
        self.assertEqual(f.get("from_cold_trk_resolve"), 0, f)
        self.assertEqual(f.get("from_cold_trk_from"), 0, f)
        self.assertEqual(f.get("from_metrics_equal"), 1, f)
        self.assertEqual(f.get("from_warm_cache_hits"), 1, f)
        self.assertEqual(f.get("from_warm_trk_resolve"), 0, f)
        self.assertGreater(f.get("from_bytes", 0), 0, f)

    def test_04_runner_warm_segment_phases_zero_tracker_and_0ulp(self) -> None:
        f = _run_probe("runner", str(_HYBRID_PKG))
        self.assertEqual(f.get("open_rc"), 0, f)
        self.assertEqual(f.get("create_rc"), 0, f)
        self.assertEqual(f.get("run_rc0"), 0, f)
        self.assertEqual(f.get("run_rc1"), 0, f)
        self.assertEqual(f.get("mismatch"), 0, f)
        self.assertGreater(f.get("warm_cache_hits"), 0, f)
        self.assertEqual(f.get("warm_cache_misses"), 0, f)
        self.assertEqual(f.get("warm_trk_resolve"), 0, f)
        self.assertEqual(f.get("warm_trk_to"), 0, f)
        self.assertEqual(f.get("warm_trk_from"), 0, f)
        self.assertEqual(f.get("warm_first_validation"), 0, f)

    def test_05_epoch_snapshot_ordering_concurrent_bump_and_warm_invalidation(self) -> None:
        f = _run_probe("epoch", str(_PURE_PKG))
        self.assertEqual(f.get("load_rc"), 0, f)
        self.assertEqual(f.get("rt_warm_rc"), 0, f)
        self.assertEqual(f.get("rt_bump_rc"), 0, f)
        self.assertEqual(f.get("rt_scan_inj"), 1, f)
        self.assertEqual(f.get("rt_scan_seen"), f.get("rt_scan_pre"), f)
        self.assertEqual(f.get("rt_scan_post"), f.get("rt_scan_pre", 0) + 1, f)
        self.assertEqual(f.get("rt_scan_slot_ok"), 1, f)
        self.assertEqual(f.get("rt_scan_seen_valid"), 1, f)
        self.assertEqual(f.get("rt_next_scans"), 1, f)
        self.assertEqual(f.get("rt_next_seen"), f.get("rt_next_cur"), f)
        self.assertEqual(f.get("rt_next_slot_ok"), 1, f)
        self.assertEqual(f.get("rt_sync_warm_rc"), 0, f)
        self.assertEqual(f.get("rt_sync_rc"), 0, f)
        self.assertEqual(f.get("rt_sync_inj"), 1, f)
        self.assertEqual(f.get("rt_sync_p2"), 1, f)
        self.assertEqual(f.get("rt_sync_seen"), f.get("rt_sync_base"), f)
        self.assertEqual(f.get("rt_sync_post"), f.get("rt_sync_base", 0) + 1, f)
        self.assertEqual(f.get("rt_sync_valid"), 1, f)
        self.assertEqual(f.get("rt_sync_next_rc"), 0, f)
        self.assertEqual(f.get("rt_sync_next_ok"), 1, f)
        self.assertEqual(f.get("rt_warm_inv_rc"), 0, f)
        self.assertEqual(f.get("rt_warm_inv_bump"), 0, f)
        self.assertEqual(f.get("rt_warm_inv_seen_ok"), 1, f)
        self.assertGreaterEqual(f.get("rt_warm_inv_scans", 0), 1, f)
        self.assertEqual(f.get("rt_warm_inv2_rc"), 0, f)
        self.assertEqual(f.get("rt_warm_inv2_scans"), 0, f)
        self.assertEqual(f.get("rt_conc_err"), 0, f)
        self.assertEqual(f.get("rt_conc_bad"), 0, f)
        self.assertEqual(f.get("rt_conc_slot_ok"), 1, f)
        self.assertEqual(f.get("rt_conc_stale"), 0, f)
        self.assertEqual(f.get("rt_conc_valid"), 1, f)
        self.assertEqual(f.get("rb_open_rc"), 0, f)
        self.assertEqual(f.get("rb_create_rc"), 0, f)
        self.assertEqual(f.get("rb_pure"), 1, f)
        self.assertEqual(f.get("rb_prep_rc"), 0, f)
        self.assertEqual(f.get("rb_build_inj"), 1, f)
        self.assertEqual(f.get("rb_build_p5"), 1, f)
        self.assertGreaterEqual(f.get("rb_cap1", 0), 1, f)
        self.assertGreaterEqual(f.get("rb_build_next_p4", 0), 1, f)
        self.assertGreaterEqual(f.get("rb_cap2", 0), 1, f)
        self.assertEqual(f.get("rb_build_warm_p4"), 0, f)
        self.assertEqual(f.get("rb_val_after"), f.get("rb_val_before", 0) + 1, f)
        self.assertEqual(f.get("rb_val_inj"), 1, f)
        self.assertEqual(f.get("rb_val_p4"), 1, f)
        self.assertGreaterEqual(f.get("rb_cap3", 0), 1, f)
        self.assertGreaterEqual(f.get("rb_val_next_p4", 0), 1, f)
        self.assertGreaterEqual(f.get("rb_cap4", 0), 1, f)
        self.assertEqual(f.get("rb_val_third_p4"), 0, f)
        self.assertEqual(f.get("epoch_probe_done"), 1, f)

    def test_06_workspace_recovery_sync_metrics_warm_counters_grow_reinit(self) -> None:
        proc = subprocess.run(
            [str(_PROBE_BIN), "recovery", str(_PURE_PKG), str(_HYBRID_PKG)],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"recovery probe failed rc={proc.returncode}:\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        fields: dict[str, int] = {}
        for line in proc.stdout.splitlines():
            for token in line.split():
                if "=" in token:
                    key, value = token.split("=", 1)
                    try:
                        fields[key] = int(value, 0)
                    except ValueError:
                        pass
        self.assertEqual(fields.get("recovery_probe_done"), 1, fields)
        for tag in ("pure", "hybrid"):
            for key in (
                "base_ok", "rec_scan", "slot_ok", "active_ok", "state_ok",
                "rec_metrics_ok", "warm_ok", "grow_ok", "grow_metrics_ok",
                "grow_warm_ok", "reinit_ok", "reinit_metrics_ok",
                "side_linked", "side_recovery_ok", "side_reinit_ok",
                "side_fini_check",
            ):
                self.assertEqual(fields.get(f"{tag}_{key}"), 1,
                                 f"{tag}_{key}: {fields}")
            self.assertEqual(fields.get(f"{tag}_warm_hits"), 1, fields)
            self.assertEqual(fields.get(f"{tag}_warm_misses"), 0, fields)
            self.assertEqual(fields.get(f"{tag}_warm_trk"), 0, fields)
            self.assertEqual(fields.get(f"{tag}_warm_stale"), 0, fields)
            self.assertEqual(fields.get(f"{tag}_warm_slot_ex"), 0, fields)
            self.assertEqual(fields.get(f"{tag}_grow_hits"), 1, fields)
            self.assertEqual(fields.get(f"{tag}_grow_trk"), 0, fields)

    def test_07_executor_stateless_and_workspace_sidecar_guards(self) -> None:
        def strip_c(text: str) -> str:
            text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
            text = re.sub(r"//[^\n]*", " ", text)
            return text

        exec_src = strip_c(
            (_REPO_ROOT / "driver" / "common" / "litenpu_executor.c").read_text(
                encoding="utf-8"
            )
        )
        runtime_hdr = strip_c(
            (_REPO_ROOT / "driver" / "include" / "internal" / "litenpu_runtime.h")
            .read_text(encoding="utf-8")
        )
        # Executor never owns sync cache state, never mutates workspace sync
        # fields, and only carries the test-only counter block as globals.
        for token in (
            "litenpu_rt_workspace_t *mws",
            "mws",
            "ws->sync_bind",
            "ws->sync_cache",
            "ws->sync_ranges",
            "ws->sync_slot",
            "sync_cache[",
            "sync_ranges[",
            "static litenpu_rt_sync_state_t",
        ):
            self.assertNotIn(token, exec_src)
        no_counters = re.sub(
            r"#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS.*?#endif",
            " ",
            exec_src,
            flags=re.S,
        )
        # Static file-scope/block-scope mutable objects are forbidden.
        self.assertIsNone(
            re.search(r"\bstatic\b[^;{()]*[;=]", no_counters),
            "litenpu_executor.c must not own static mutable state",
        )
        self.assertIsNone(
            re.search(r"(?m)^(?:unsigned\s+|signed\s+)?[A-Za-z_][A-Za-z0-9_\s\*]*\b"
                      r"[A-Za-z_][A-Za-z0-9_]*\s*(?:\[[^\]]*\])?\s*=",
                      no_counters),
            "litenpu_executor.c must not define file-scope mutable state",
        )
        # Sync cache/ranges live only in the runtime sync sidecar, not the
        # workspace struct; the workspace links it by pointer.
        self.assertIn("litenpu_rt_sync_state_t", runtime_hdr)
        self.assertIn("sync_state", runtime_hdr)
        for token in ("sync_cache[", "sync_ranges[", "sync_slot_bo[",
                      "sync_bind_valid", "sync_bind_epoch_seen",
                      "sync_bind_slot_count", "sync_cache_bind_version",
                      "sync_range_used", "sync_slot_generation["):
            self.assertNotIn(token, runtime_hdr)
        # P6.S2 H1 / P6.S3: complete caller-allocated sync/model/workspace types
        # remain in runtime.h and the narrow accessor/mutator API is declared
        # there; the stateless executor and migrated probes read/mutate the
        # runtime structs only through it (no test field-exposing headers/macros).
        for token in (
            "struct litenpu_rt_sync_state {",
            "struct litenpu_rt_model {",
            "struct litenpu_rt_workspace {",
            "litenpu_rt_sync_state_bind_version(",
            "litenpu_rt_sync_state_mutation_generation(",
            "litenpu_rt_sync_state_cache_bind_version(",
            "litenpu_rt_sync_state_range_used(",
            "litenpu_rt_sync_state_bind_valid(",
            "litenpu_rt_sync_state_bind_epoch_seen(",
            "litenpu_rt_sync_state_bind_epoch_valid(",
            "litenpu_rt_sync_state_cache_entries_const(",
            "litenpu_rt_sync_state_ranges_const(",
            "litenpu_rt_sync_state_cache_prepare(",
            "litenpu_rt_sync_state_cache_reserve(",
            "litenpu_rt_sync_state_cache_entry_store(",
            "litenpu_rt_sync_state_cache_entry_invalidate(",
            "litenpu_rt_sync_state_range_store(",
            "litenpu_rt_sync_state_set_range_used(",
            "litenpu_rt_sync_state_set_bind_valid(",
            "litenpu_rt_workspace_sync_state(",
            "litenpu_rt_workspace_sync_state_const(",
            "litenpu_rt_workspace_sync_bind_version(",
            "litenpu_rt_workspace_mutation_generation(",
            "litenpu_rt_workspace_is_initialized(",
            "litenpu_rt_workspace_get_lifecycle_state(",
            "litenpu_rt_workspace_get_bo_epoch_seen(",
            "litenpu_rt_workspace_get_bo_epoch_valid(",
            "litenpu_rt_workspace_get_diag(",
            "litenpu_rt_model_get_loaded(",
            "litenpu_rt_model_get_plan_cache(",
            "litenpu_rt_model_is_initialized(",
            "litenpu_rt_model_slot_count(",
        ):
            self.assertIn(token, runtime_hdr, token)
        for token in (
            "litenpu_rt_model_get_loaded(",
            "litenpu_rt_model_is_initialized(",
            "litenpu_rt_workspace_is_initialized(",
            # P6.S2 hot-path composite view performs prepare + entries/ranges/bind views.
            "litenpu_rt_sync_state_cache_view(",
            "litenpu_rt_sync_state_cache_reserve(",
            "litenpu_rt_sync_state_ranges_const(",
            "litenpu_rt_sync_state_range_store(",
            "litenpu_rt_sync_state_cache_entry_store(",
            "litenpu_rt_sync_state_set_range_used(",
        ):
            self.assertIn(token, exec_src, token)


_PROBE_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_bo.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"
#include "litenpu_executor.h"
#include "litenpu_range_sync.h"

static uint8_t g_scratch[262144];

/* BO Epoch Snapshot Injection Probe ------------------------------------------------------------ */

static uint32_t g_epoch_inject_point = 0u;
static uint32_t g_epoch_inject_armed = 0u;
static uint32_t g_epoch_inject_count = 0u;
static uint32_t g_epoch_point_counts[8];

static void probe_epoch_snapshot_cb(const litenpu_device_t *dev, uint32_t point)
{
    if (point < 8u) {
        g_epoch_point_counts[point] += 1u;
    }
    if (g_epoch_inject_armed != 0u && point == g_epoch_inject_point && dev != NULL) {
        g_epoch_inject_armed = 0u;
        g_epoch_inject_count += 1u;
        (void)litenpu_dev_bo_epoch_bump((litenpu_device_t *)(uintptr_t)dev);
    }
}

static void probe_epoch_arm_inject(uint32_t point)
{
    g_epoch_inject_point = point;
    g_epoch_inject_armed = 1u;
    g_epoch_inject_count = 0u;
}

static void probe_epoch_reset_points(void)
{
    memset(g_epoch_point_counts, 0, sizeof(g_epoch_point_counts));
}

static uint32_t probe_epoch_point_count(uint32_t point)
{
    return (point < 8u) ? g_epoch_point_counts[point] : 0u;
}

typedef struct {
    litenpu_device_t *dev;
    uint32_t          iters;
    int               err;
} probe_epoch_writer_t;

static void *probe_epoch_writer_fn(void *arg)
{
    probe_epoch_writer_t *wr = (probe_epoch_writer_t *)arg;
    uint32_t i;

    for (i = 0u; i < wr->iters; ++i) {
        litenpu_bo_t *b = NULL;
        if (litenpu_bo_alloc(wr->dev, LITENPU_BO_INPUT, 64u, &b) != LITENPU_OK ||
            b == NULL) {
            wr->err = 1;
            break;
        }
        if (litenpu_bo_free(wr->dev, b) != LITENPU_OK) {
            wr->err = 2;
            break;
        }
    }
    return NULL;
}

static int probe_epoch_bump_via_bo(litenpu_device_t *dev)
{
    litenpu_bo_t *b = NULL;
    int rc = litenpu_bo_alloc(dev, LITENPU_BO_INPUT, 64u, &b);
    if (rc != LITENPU_OK || b == NULL) {
        return -1;
    }
    return litenpu_bo_free(dev, b);
}

/* Runner Batch Kernel-Backend Wrapper Probe ---------------------------------------------------- */

typedef struct {
    void    *inner;
    uint32_t next_handle;
} probe_run_wrap_t;

static const litenpu_backend_ops_t *g_probe_run_inner = NULL;

static uint32_t probe_run_num_cores(void *bctx)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    return g_probe_run_inner->get_num_cores(w->inner);
}

static int probe_run_get_core_topology(void *bctx, uint32_t core_id,
                                       litenpu_core_caps_t *out)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    return g_probe_run_inner->get_core_topology(w->inner, core_id, out);
}

static uint32_t probe_run_reg_read32(void *bctx, uint32_t core_id, uint32_t off)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    return g_probe_run_inner->reg_read32(w->inner, core_id, off);
}

static void probe_run_reg_write32(void *bctx, uint32_t core_id, uint32_t off,
                                  uint32_t val)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    g_probe_run_inner->reg_write32(w->inner, core_id, off, val);
}

static int probe_run_mem_alloc64(void *bctx, uint64_t size, uint64_t align,
                                 litenpu_dev_addr_t *dev_addr_out,
                                 void **host_ptr_out)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    return g_probe_run_inner->mem_alloc64(w->inner, size, align,
                                          dev_addr_out, host_ptr_out);
}

static void probe_run_mem_free64(void *bctx, litenpu_dev_addr_t dev_addr,
                                 void *host_ptr, uint64_t size)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    g_probe_run_inner->mem_free64(w->inner, dev_addr, host_ptr, size);
}

static int probe_run_mem_sync64(void *bctx, litenpu_dev_addr_t dev_addr,
                                void *host_ptr, uint64_t size, uint32_t dir)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    return g_probe_run_inner->mem_sync64(w->inner, dev_addr, host_ptr, size, dir);
}

static int probe_run_wait_irq(void *bctx, uint32_t core_mask,
                              uint32_t *ready_mask_out, uint32_t timeout_ms)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    return g_probe_run_inner->wait_irq(w->inner, core_mask, ready_mask_out,
                                       timeout_ms);
}

static uint64_t probe_run_now_us(void *bctx)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    return g_probe_run_inner->now_us(w->inner);
}

static const litenpu_backend_ops_t g_probe_run_wrap_ops = {
    "probe-run-wrap",
    NULL,
    NULL,
    probe_run_num_cores,
    probe_run_get_core_topology,
    probe_run_reg_read32,
    probe_run_reg_write32,
    probe_run_mem_alloc64,
    probe_run_mem_free64,
    probe_run_mem_sync64,
    probe_run_wait_irq,
    probe_run_now_us
};

static int probe_run_query_device_info(void *bctx, void *info_out)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    litenpu_device_info_t *info = (litenpu_device_info_t *)info_out;
    litenpu_core_caps_t caps;
    uint32_t ncores;

    if (w == NULL || info_out == NULL || g_probe_run_inner == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    litenpu_drv_memzero(&caps, sizeof(caps));
    ncores = g_probe_run_inner->get_num_cores(w->inner);
    if (ncores == 0u ||
        g_probe_run_inner->get_core_topology(w->inner, 0u, &caps) != LITENPU_OK) {
        return LITENPU_ERR_BACKEND;
    }
    litenpu_drv_memzero(info, sizeof(*info));
    info->abi_version = caps.abi_version;
    info->drv_version = (uint32_t)LITENPU_DRV_VERSION;
    info->num_cores = ncores;
    info->tile_m = caps.tile_m;
    info->tile_n = caps.tile_n;
    info->tile_k = caps.tile_k;
    info->simd_k = caps.simd_k;
    info->lanes_n = caps.lanes_n;
    info->dma_bytes = caps.dma_bytes;
    info->feature_mask = caps.feature_mask;
    info->feature_mask_any = caps.feature_mask;
    info->dtype_mask = caps.dtype_mask;
    info->mem_is_device_local = caps.mem_is_device_local;
    info->phys_addr_bits = caps.phys_addr_bits;
    info->mem_total_bytes = caps.vram_bytes;
    info->mem_free_bytes = caps.vram_bytes;
    info->onchip_total_bytes = caps.onchip_bytes;
    snprintf(info->name, sizeof(info->name), "%s", "probe-run-wrap");
    return LITENPU_OK;
}

static int probe_run_graph_create(void *bctx, const void *cmd_graph,
                                  uint32_t *handle_out)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)bctx;
    (void)cmd_graph;
    if (w == NULL || handle_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    w->next_handle += 1u;
    if (w->next_handle == 0u) {
        w->next_handle = 1u;
    }
    *handle_out = w->next_handle;
    return LITENPU_OK;
}

static void probe_run_graph_destroy(void *bctx, uint32_t handle)
{
    (void)bctx;
    (void)handle;
}

static int probe_run_submit_graph_ext(void *bctx, uint32_t graph_handle,
                                      const void *bindings,
                                      const void *submit_opts,
                                      void *fence_out)
{
    (void)bctx;
    (void)graph_handle;
    (void)bindings;
    (void)submit_opts;
    (void)fence_out;
    return LITENPU_OK;
}

static int probe_run_wait_fence_ext(void *bctx, const void *fence,
                                    uint32_t timeout_ms,
                                    uint64_t *hw_cycles_out,
                                    uint64_t *stall_cycles_out)
{
    (void)bctx;
    (void)fence;
    (void)timeout_ms;
    if (hw_cycles_out != NULL) *hw_cycles_out = 0ULL;
    if (stall_cycles_out != NULL) *stall_cycles_out = 0ULL;
    return LITENPU_OK;
}

static const litenpu_kernel_backend_ops_t g_probe_run_kops = {
    probe_run_query_device_info,
    NULL,
    probe_run_graph_create,
    probe_run_graph_destroy,
    probe_run_submit_graph_ext,
    NULL,
    NULL,
    probe_run_wait_fence_ext
};

static const litenpu_kernel_backend_ops_t *probe_run_match_kops(
    const litenpu_backend_ops_t *ops)
{
    return (ops == &g_probe_run_wrap_ops) ? &g_probe_run_kops : NULL;
}

static const litenpu_backend_ops_t *probe_run_wrap_ops_get(void)
{
    return &g_probe_run_wrap_ops;
}

static const litenpu_backend_registration_t g_probe_run_reg
    LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION) = {
        "probe_run_wrap", probe_run_wrap_ops_get, probe_run_match_kops
    };

static void *probe_run_host_alloc(void *user_ctx, size_t size, size_t align)
{
    void *p = NULL;
    (void)user_ctx;
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    if (posix_memalign(&p, align, size > 0u ? size : 1u) != 0) {
        return NULL;
    }
    return p;
}

static void probe_run_host_free(void *user_ctx, void *ptr)
{
    (void)user_ctx;
    free(ptr);
}

static litenpu_device_t *probe_open_runner_batch_dev(void **inner_ctx_out)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)calloc(1u, sizeof(*w));
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;

    if (inner_ctx_out != NULL) {
        *inner_ctx_out = NULL;
    }
    if (w == NULL) {
        return NULL;
    }
    g_probe_run_inner = litenpu_backend_mock_ops();
    if (g_probe_run_inner == NULL ||
        g_probe_run_inner->open("mock://?cores=1&features=0xf&onchip_kb=0",
                                NULL, &w->inner) != LITENPU_OK) {
        free(w);
        return NULL;
    }
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.platform_hooks.host_alloc = probe_run_host_alloc;
    dcfg.platform_hooks.host_free = probe_run_host_free;
    dcfg.platform_hooks.user_ctx = NULL;
    if (litenpu_open_with_backend(&g_probe_run_wrap_ops, w, false,
                                  &dcfg, &dev) != LITENPU_OK || dev == NULL) {
        g_probe_run_inner->close(w->inner);
        free(w);
        return NULL;
    }
    if (inner_ctx_out != NULL) {
        *inner_ctx_out = w;
    }
    return dev;
}

static void probe_close_runner_batch_dev(litenpu_device_t *dev, void *inner_ctx)
{
    probe_run_wrap_t *w = (probe_run_wrap_t *)inner_ctx;

    if (dev != NULL) {
        litenpu_close(dev);
    }
    if (w != NULL) {
        if (g_probe_run_inner != NULL && w->inner != NULL) {
            g_probe_run_inner->close(w->inner);
        }
        free(w);
    }
}

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    fp = fopen(path, "rb");
    if (fp == NULL) return NULL;
    if (fseek(fp, 0L, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0L) { fclose(fp); return NULL; }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static litenpu_device_t *probe_open_mock(uint8_t device_local)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;
    litenpu_device_t *dev = NULL;
    int rc;

    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = 1u;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = 0xFu;
    mcfg.tile_m = 16u;
    mcfg.tile_n = 16u;
    mcfg.tile_k = 16u;
    mcfg.simd_k = 8u;
    mcfg.lanes_n = 8u;
    mcfg.dma_bytes = 16u;
    mcfg.use_zero_onchip = true;
    mcfg.onchip_kb = 0u;
    mcfg.has_mem_local = true;
    mcfg.mem_is_device_local = device_local;
    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.backend_cfg = &mcfg;
    rc = litenpu_open_uri("mock://", &dcfg, &dev);
    if (rc != LITENPU_OK || dev == NULL) return NULL;
    return dev;
}

static void reset_counters(void)
{
#ifdef LITENPU_TEST_EXEC_SYNC_COUNTERS
    litenpu_test_exec_sync_workspace_steps_calls = 0u;
    litenpu_test_exec_sync_cache_hits = 0u;
    litenpu_test_exec_sync_cache_misses = 0u;
    litenpu_test_exec_sync_first_validation_calls = 0u;
    litenpu_test_exec_trk_resolve_access_calls = 0u;
    litenpu_test_exec_trk_to_range_calls = 0u;
    litenpu_test_exec_trk_from_range_calls = 0u;
    litenpu_test_exec_sync_plan_add_slot_calls = 0u;
    litenpu_test_runtime_workspace_sync_begin_calls = 0u;
    litenpu_test_runtime_stale_full_scans = 0u;
    litenpu_test_runtime_slot_bo_ex_calls = 0u;
#endif
}

static int metrics_equal(const litenpu_range_sync_metrics_t *a,
                         const litenpu_range_sync_metrics_t *b)
{
    return a->range_count_before == b->range_count_before &&
           a->range_count_after == b->range_count_after &&
           a->bytes_synced == b->bytes_synced &&
           a->bo_sync_calls == b->bo_sync_calls &&
           a->skipped_immutable == b->skipped_immutable &&
           a->skipped_onchip == b->skipped_onchip &&
           a->skipped_zero == b->skipped_zero &&
           a->skipped_unused == b->skipped_unused &&
           a->first_error == b->first_error;
}

static int probe_load_rt(const char *path,
                         litenpu_device_t **dev_out,
                         uint8_t **pkg_out,
                         litenpu_rt_model_t *rt,
                         litenpu_rt_workspace_t *ws,
                         litenpu_rt_sync_state_t *ws_sync)
{
    size_t pkg_len = 0u;
    uint8_t *pkg;
    litenpu_rt_model_cfg_t mcfg;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_device_t *dev;
    int rc;

    *pkg_out = NULL;
    *dev_out = NULL;
    pkg = probe_read_file(path, &pkg_len);
    if (pkg == NULL || pkg_len == 0u) {
        free(pkg);
        return -1;
    }
    dev = probe_open_mock(1u);
    if (dev == NULL) {
        free(pkg);
        return -1;
    }
    litenpu_drv_memzero(rt, sizeof(*rt));
    litenpu_drv_memzero(ws, sizeof(*ws));
    litenpu_rt_model_cfg_init_default(&mcfg);
    mcfg.preferred_core = 0u;
    mcfg.copy_pkg_blob = false;
    rc = litenpu_rt_model_init(rt, dev, pkg, pkg_len, &mcfg);
    if (rc != LITENPU_OK) {
        litenpu_close(dev);
        free(pkg);
        return rc;
    }
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = 0u;
    wcfg.static_scratch_buf = g_scratch;
    wcfg.static_scratch_bytes = sizeof(g_scratch);
    wcfg.sync_state = ws_sync;
    rc = litenpu_rt_workspace_init(ws, dev, rt, &wcfg);
    if (rc != LITENPU_OK) {
        litenpu_rt_model_fini(rt);
        litenpu_close(dev);
        free(pkg);
        return rc;
    }
    *dev_out = dev;
    *pkg_out = pkg;
    return LITENPU_OK;
}

static void probe_unload_rt(litenpu_device_t *dev, uint8_t *pkg,
                            litenpu_rt_model_t *rt, litenpu_rt_workspace_t *ws)
{
    litenpu_rt_workspace_fini(ws);
    litenpu_rt_model_fini(rt);
    if (dev != NULL) litenpu_close(dev);
    free(pkg);
}

static int probe_case_hybrid(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_range_sync_metrics_t m1, m2, m3, m4, mo, mrep1, mrep2;
    uint32_t steps;
    int rc_load;
    int rc;
    uint32_t pure = 0u;
    litenpu_rt_slot_overrides_t ov;
    litenpu_bo_t *slot0;
    litenpu_bo_t *ovbo = NULL;
    uint64_t bytes_from;
    uint32_t side_bind, side_mut, side_cbv, side_range;

    rc_load = probe_load_rt(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d\n", rc_load);
        return 1;
    }
    steps = litenpu_rt_model_get_loaded(&rt)->step_count;
    if (litenpu_rt_model_get_plan_cache(&rt) != NULL) {
        pure = litenpu_rt_model_get_plan_cache(&rt)->plan_info.pure_hw_single_seg ? 1u : 0u;
    }

    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m1);
    printf("to_rc1=%d\n", rc);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m2);
    printf("to_rc2=%d to_metrics_equal=%d to_bytes=%llu to_calls=%llu\n",
           rc, metrics_equal(&m1, &m2),
           (unsigned long long)m2.bytes_synced,
           (unsigned long long)m2.bo_sync_calls);
    printf("to_warm_cache_hits=%u to_warm_cache_misses=%u "
           "to_warm_trk_resolve=%u to_warm_trk_to=%u to_warm_trk_from=%u "
           "to_warm_first_validation=%u to_warm_plan_add_slot=%u "
           "to_warm_steps_calls=%u to_warm_sync_begin=%u to_warm_slot_bo_ex=%u\n",
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_sync_plan_add_slot_calls,
           litenpu_test_exec_sync_workspace_steps_calls,
           litenpu_test_runtime_workspace_sync_begin_calls,
           litenpu_test_runtime_slot_bo_ex_calls);

    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m1);
    printf("from_rc1=%d\n", rc);
    bytes_from = m1.bytes_synced;
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m2);
    printf("from_rc2=%d from_metrics_equal=%d from_bytes=%llu from_calls=%llu\n",
           rc, metrics_equal(&m1, &m2),
           (unsigned long long)m2.bytes_synced,
           (unsigned long long)m2.bo_sync_calls);
    printf("from_warm_cache_hits=%u from_warm_cache_misses=%u "
           "from_warm_trk_resolve=%u from_warm_trk_to=%u from_warm_trk_from=%u "
           "from_warm_first_validation=%u from_warm_plan_add_slot=%u "
           "from_warm_steps_calls=%u from_warm_sync_begin=%u from_warm_slot_bo_ex=%u\n",
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_sync_plan_add_slot_calls,
           litenpu_test_exec_sync_workspace_steps_calls,
           litenpu_test_runtime_workspace_sync_begin_calls,
           litenpu_test_runtime_slot_bo_ex_calls);

    /* Repeated warm inference must not increment workspace sync sidecar
     * version/range counters or rebuild cache entries. */
    side_bind = litenpu_rt_workspace_sync_bind_version(&ws);
    side_mut  = litenpu_rt_workspace_mutation_generation(&ws);
    side_cbv  = litenpu_rt_sync_state_cache_bind_version(litenpu_rt_workspace_sync_state(&ws));
    side_range = litenpu_rt_sync_state_range_used(litenpu_rt_workspace_sync_state(&ws));
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &mrep1);
    reset_counters();
    {
        int rc2 = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                                    (uint32_t)LITENPU_SYNC_FROM_DEV, &mrep2);
        printf("side_linked=%d side_warm_rc=%d side_warm_rc2=%d "
               "side_warm_metrics_equal=%d side_warm_hits=%u side_warm_misses=%u "
               "side_warm_bind_stable=%d side_warm_mut_stable=%d "
               "side_warm_cbv_stable=%d side_warm_range_stable=%d\n",
               (litenpu_rt_workspace_sync_state(&ws) == &ws_sync) ? 1 : 0, rc, rc2,
               metrics_equal(&mrep1, &mrep2),
               litenpu_test_exec_sync_cache_hits,
               litenpu_test_exec_sync_cache_misses,
               (litenpu_rt_workspace_sync_bind_version(&ws) == side_bind) ? 1 : 0,
               (litenpu_rt_workspace_mutation_generation(&ws) == side_mut) ? 1 : 0,
               (litenpu_rt_sync_state_cache_bind_version(litenpu_rt_workspace_sync_state(&ws)) == side_cbv) ? 1 : 0,
               (litenpu_rt_sync_state_range_used(litenpu_rt_workspace_sync_state(&ws)) == side_range) ? 1 : 0);
    }

    rc = litenpu_rt_workspace_grow_slices(&ws, 2u);
    printf("grow_rc=%d\n", rc);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m3);
    printf("grow_rc_sync=%d grow_cache_hits=%u grow_cache_misses=%u "
           "grow_bytes_equal=%d\n",
           rc, litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           (m3.bytes_synced == bytes_from && m3.bo_sync_calls == m2.bo_sync_calls)
               ? 1 : 0);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m4);
    printf("grow_warm_rc=%d grow_warm_cache_hits=%u grow_warm_metrics_equal=%d "
           "grow_warm_trk_resolve=%u\n",
           rc, litenpu_test_exec_sync_cache_hits,
           metrics_equal(&m3, &m4),
           litenpu_test_exec_trk_resolve_access_calls);

    slot0 = litenpu_rt_slot_bo(&rt, &ws, 0u);
    litenpu_rt_slot_overrides_init(&ov);
    if (slot0 != NULL &&
        litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                         (size_t)slot0->size_bytes + 64u, &ovbo) == LITENPU_OK &&
        ovbo != NULL) {
        ov.slot_bos[0] = ovbo;
        ov.slot_offsets[0] = 0ULL;
    }
    reset_counters();
    litenpu_drv_memzero(&mo, sizeof(mo));
    rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                              (uint32_t)LITENPU_SYNC_TO_DEV,
                                              &ov, &mo);
    printf("ov_rc1=%d ov1_cache_hits=%u ov1_cache_misses=%u "
           "ov1_trk_resolve=%u ov1_bytes=%llu ov1_calls=%llu\n",
           rc, litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_trk_resolve_access_calls,
           (unsigned long long)mo.bytes_synced,
           (unsigned long long)mo.bo_sync_calls);
    {
        litenpu_range_sync_metrics_t mo1 = mo;
        reset_counters();
        litenpu_drv_memzero(&mo, sizeof(mo));
        rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                                  (uint32_t)LITENPU_SYNC_TO_DEV,
                                                  &ov, &mo);
        printf("ov_rc2=%d ov2_cache_hits=%u ov2_cache_misses=%u "
               "ov2_trk_resolve=%u ov2_trk_to=%u ov2_trk_from=%u "
               "ov2_first_validation=%u ov2_plan_add_slot=%u "
               "ov2_metrics_equal=%d ov2_bytes=%llu ov2_calls=%llu\n",
               rc, litenpu_test_exec_sync_cache_hits,
               litenpu_test_exec_sync_cache_misses,
               litenpu_test_exec_trk_resolve_access_calls,
               litenpu_test_exec_trk_to_range_calls,
               litenpu_test_exec_trk_from_range_calls,
               litenpu_test_exec_sync_first_validation_calls,
               litenpu_test_exec_sync_plan_add_slot_calls,
               metrics_equal(&mo1, &mo),
               (unsigned long long)mo.bytes_synced,
               (unsigned long long)mo.bo_sync_calls);
    }
    if (slot0 != NULL) {
        litenpu_bo_t *ovbo2 = NULL;
        litenpu_rt_slot_overrides_t ov2;
        if (litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                             (size_t)slot0->size_bytes + 64u,
                             &ovbo2) == LITENPU_OK && ovbo2 != NULL) {
            litenpu_rt_slot_overrides_init(&ov2);
            ov2.slot_bos[0] = ovbo2;
            ov2.slot_offsets[0] = 0ULL;
            reset_counters();
            litenpu_drv_memzero(&mo, sizeof(mo));
            rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                                      (uint32_t)LITENPU_SYNC_TO_DEV,
                                                      &ov2, &mo);
            printf("ov3_rc=%d ov3_cache_hits=%u ov3_cache_misses=%u "
                   "ov3_trk_resolve=%u\n",
                   rc, litenpu_test_exec_sync_cache_hits,
                   litenpu_test_exec_sync_cache_misses,
                   litenpu_test_exec_trk_resolve_access_calls);
            (void)litenpu_bo_free(dev, ovbo2);
        }
    }
    {
        litenpu_rt_slot_overrides_t ov4;
        litenpu_bo_t *slot4 = litenpu_rt_slot_bo(&rt, &ws, 4u);
        litenpu_bo_t *ovbo4 = NULL;
        uint64_t ov4_bytes = 0ULL;

        litenpu_rt_slot_overrides_init(&ov4);
        if (slot4 != NULL &&
            litenpu_bo_alloc(dev, LITENPU_BO_INPUT,
                             (size_t)slot4->size_bytes + 64u,
                             &ovbo4) == LITENPU_OK && ovbo4 != NULL) {
            ov4.slot_bos[4] = ovbo4;
            ov4.slot_offsets[4] = 0ULL;
            reset_counters();
            litenpu_drv_memzero(&mo, sizeof(mo));
            rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, 1u,
                                                      (uint32_t)LITENPU_SYNC_TO_DEV,
                                                      &ov4, &mo);
            ov4_bytes = mo.bytes_synced;
            printf("ov4_base_rc=%d ov4_base_hits=%u ov4_base_misses=%u\n",
                   rc, litenpu_test_exec_sync_cache_hits,
                   litenpu_test_exec_sync_cache_misses);
            reset_counters();
            litenpu_drv_memzero(&mo, sizeof(mo));
            rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, 1u,
                                                      (uint32_t)LITENPU_SYNC_TO_DEV,
                                                      &ov4, &mo);
            printf("ov4_warm_rc=%d ov4_warm_hits=%u ov4_warm_misses=%u\n",
                   rc, litenpu_test_exec_sync_cache_hits,
                   litenpu_test_exec_sync_cache_misses);
            ov4.slot_offsets[4] = 64ULL;
            reset_counters();
            litenpu_drv_memzero(&mo, sizeof(mo));
            rc = litenpu_exec_sync_workspace_steps_ex(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, 1u,
                                                      (uint32_t)LITENPU_SYNC_TO_DEV,
                                                      &ov4, &mo);
            printf("ov4_rc=%d ov4_cache_hits=%u ov4_cache_misses=%u "
                   "ov4_trk_resolve=%u ov4_bytes_equal=%d\n",
                   rc, litenpu_test_exec_sync_cache_hits,
                   litenpu_test_exec_sync_cache_misses,
                   litenpu_test_exec_trk_resolve_access_calls,
                   (mo.bytes_synced == ov4_bytes) ? 1 : 0);
        }
        if (ovbo4 != NULL) {
            (void)litenpu_bo_free(dev, ovbo4);
        }
    }
    if (ovbo != NULL) {
        (void)litenpu_bo_free(dev, ovbo);
    }

    printf("pure=%u\n", pure);
    probe_unload_rt(dev, pkg, &rt, &ws);
    return 0;
}

static int probe_case_pure(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_range_sync_metrics_t m1, m2;
    uint32_t steps;
    uint32_t pure = 0u;
    int rc_load;
    int rc;

    rc_load = probe_load_rt(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d\n", rc_load);
        return 1;
    }
    steps = litenpu_rt_model_get_loaded(&rt)->step_count;
    if (litenpu_rt_model_get_plan_cache(&rt) != NULL) {
        pure = litenpu_rt_model_get_plan_cache(&rt)->plan_info.pure_hw_single_seg ? 1u : 0u;
    }

    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m1);
    printf("to_rc1=%d to_cold_trk_resolve=%u to_cold_trk_to=%u "
           "to_cold_trk_from=%u to_cold_first_validation=%u "
           "to_cold_cache_misses=%u to_cold_cache_hits=%u\n",
           rc, litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_sync_cache_hits);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m2);
    printf("to_rc2=%d to_metrics_equal=%d to_warm_cache_hits=%u "
           "to_warm_trk_resolve=%u to_warm_first_validation=%u "
           "to_warm_plan_add_slot=%u to_bytes=%llu\n",
           rc, metrics_equal(&m1, &m2),
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_sync_first_validation_calls,
           litenpu_test_exec_sync_plan_add_slot_calls,
           (unsigned long long)m2.bytes_synced);

    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m1);
    printf("from_rc1=%d from_cold_trk_resolve=%u from_cold_trk_from=%u\n",
           rc, litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_from_range_calls);
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_FROM_DEV, &m2);
    printf("from_rc2=%d from_metrics_equal=%d from_warm_cache_hits=%u "
           "from_warm_trk_resolve=%u from_bytes=%llu\n",
           rc, metrics_equal(&m1, &m2),
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_trk_resolve_access_calls,
           (unsigned long long)m2.bytes_synced);

    printf("pure=%u\n", pure);
    probe_unload_rt(dev, pkg, &rt, &ws);
    return 0;
}

static int probe_case_runner(const char *pkg_path)
{
    size_t pkg_len = 0u;
    uint8_t *pkg = NULL;
    litenpu_device_t *dev = NULL;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_runner_in_t in_d;
    litenpu_runner_out_t out_d;
    uint8_t *in_buf = NULL;
    uint8_t *out0 = NULL;
    uint8_t *out1 = NULL;
    int rc_open = 1, rc_create = -1, rc0 = -1, rc1 = -1;
    uint32_t mismatch = 0u;
    uint32_t i;

    pkg = probe_read_file(pkg_path, &pkg_len);
    if (pkg == NULL || pkg_len == 0u) {
        free(pkg);
        printf("open_rc=1\n");
        return 0;
    }
    dev = probe_open_mock(1u);
    if (dev == NULL) {
        free(pkg);
        printf("open_rc=1\n");
        return 0;
    }
    rc_open = 0;
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.preferred_core = LITENPU_CORE_ANY;
    rc_create = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (rc_create == LITENPU_OK && runner != NULL) {
        if (litenpu_runner_get_input_info(runner, 0u, &in_info) != LITENPU_OK ||
            litenpu_runner_get_output_info(runner, 0u, &out_info) != LITENPU_OK) {
            rc_create = -1;
        }
    }
    if (rc_create == LITENPU_OK && runner != NULL) {
        in_buf = (uint8_t *)calloc(1u, (size_t)in_info.byte_size);
        out0 = (uint8_t *)calloc(1u, (size_t)out_info.byte_size);
        out1 = (uint8_t *)calloc(1u, (size_t)out_info.byte_size);
        if (in_buf == NULL || out0 == NULL || out1 == NULL) {
            rc_create = -1;
        } else {
            for (i = 0u; i < in_info.byte_size; ++i) {
                in_buf[i] = (uint8_t)((i * 13u + 7u) & 0xFFu);
            }
            litenpu_drv_memzero(&in_d, sizeof(in_d));
            litenpu_drv_memzero(&out_d, sizeof(out_d));
            in_d.data = in_buf;
            in_d.byte_size = in_info.byte_size;
            out_d.data = out0;
            out_d.byte_size = out_info.byte_size;
            rc0 = litenpu_runner_run_multi(runner, &in_d, 1u, &out_d, 1u, NULL);
            out_d.data = out1;
            reset_counters();
            rc1 = litenpu_runner_run_multi(runner, &in_d, 1u, &out_d, 1u, NULL);
            for (i = 0u; i < out_info.byte_size; ++i) {
                if (out0[i] != out1[i]) mismatch += 1u;
            }
        }
    }
    printf("open_rc=%d create_rc=%d run_rc0=%d run_rc1=%d mismatch=%u "
           "warm_cache_hits=%u warm_cache_misses=%u warm_trk_resolve=%u "
           "warm_trk_to=%u warm_trk_from=%u warm_first_validation=%u\n",
           rc_open, rc_create, rc0, rc1, mismatch,
           litenpu_test_exec_sync_cache_hits,
           litenpu_test_exec_sync_cache_misses,
           litenpu_test_exec_trk_resolve_access_calls,
           litenpu_test_exec_trk_to_range_calls,
           litenpu_test_exec_trk_from_range_calls,
           litenpu_test_exec_sync_first_validation_calls);
    if (runner != NULL) litenpu_runner_destroy(runner);
    if (dev != NULL) litenpu_close(dev);
    free(in_buf);
    free(out0);
    free(out1);
    free(pkg);
    return 0;
}

static int probe_case_epoch(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_bo_t *slot0 = NULL;
    pthread_t th;
    probe_epoch_writer_t wr;
    int rc_load;
    int rc_sync;
    int rc_sync2;
    int rc_bump;
    uint32_t epoch0;
    uint32_t scan_pre;
    uint32_t scan_post;
    uint32_t next_scans;
    uint32_t sync_base;
    uint32_t sync_post;
    uint32_t sync_next_ok;
    uint32_t warm_base;
    uint32_t warm_scans;
    uint32_t warm_warm_scans;
    uint32_t warm_seen_ok;
    uint32_t conc_bad = 0u;
    int conc_err = 0;
    uint32_t i;

    rc_load = probe_load_rt(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    printf("load_rc=%d\n", rc_load);
    if (rc_load != LITENPU_OK) {
        return 0;
    }
    litenpu_test_bo_epoch_hook = NULL;
    litenpu_test_bo_epoch_snapshot_hook = probe_epoch_snapshot_cb;
    g_epoch_inject_armed = 0u;
    g_epoch_inject_count = 0u;

    rc_sync = litenpu_rt_workspace_sync_begin(&ws) ? 0 : 1;
    epoch0 = litenpu_dev_bo_epoch_load(dev);

    /* Point 1: full stale scan; injected bump after scanning must not be stored. */
    rc_bump = probe_epoch_bump_via_bo(dev);
    scan_pre = litenpu_dev_bo_epoch_load(dev);
    probe_epoch_arm_inject(1u);
    slot0 = litenpu_rt_slot_bo(&rt, &ws, 0u);
    scan_post = litenpu_dev_bo_epoch_load(dev);
    printf("rt_warm_rc=%d rt_bump_rc=%d rt_epoch0=%u rt_scan_pre=%u "
           "rt_scan_post=%u rt_scan_seen=%u rt_scan_inj=%u "
           "rt_scan_slot_ok=%d rt_scan_seen_valid=%d\n",
           rc_sync, rc_bump, epoch0, scan_pre, scan_post, litenpu_rt_workspace_get_bo_epoch_seen(&ws),
           g_epoch_inject_count, (slot0 != NULL) ? 1 : 0,
           litenpu_rt_workspace_get_bo_epoch_valid(&ws) ? 1 : 0);
    litenpu_test_runtime_stale_full_scans = 0u;
    slot0 = litenpu_rt_slot_bo(&rt, &ws, 0u);
    next_scans = litenpu_test_runtime_stale_full_scans;
    printf("rt_next_scans=%u rt_next_seen=%u rt_next_cur=%u "
           "rt_next_slot_ok=%d\n",
           next_scans, litenpu_rt_workspace_get_bo_epoch_seen(&ws), litenpu_dev_bo_epoch_load(dev),
           (slot0 != NULL) ? 1 : 0);

    /* Point 2: sync-bind rebuild; injected bump after rebuild must not be stored. */
    rc_sync2 = litenpu_rt_workspace_sync_begin(&ws) ? 0 : 1;
    sync_base = litenpu_dev_bo_epoch_load(dev);
    litenpu_rt_sync_state_set_bind_valid(litenpu_rt_workspace_sync_state(&ws), false);
    g_epoch_inject_armed = 0u;
    probe_epoch_reset_points();
    probe_epoch_arm_inject(2u);
    rc_sync = litenpu_rt_workspace_sync_begin(&ws) ? 0 : 1;
    sync_post = litenpu_dev_bo_epoch_load(dev);
    printf("rt_sync_warm_rc=%d rt_sync_rc=%d rt_sync_base=%u rt_sync_post=%u "
           "rt_sync_seen=%u rt_sync_inj=%u rt_sync_valid=%d rt_sync_p2=%u\n",
           rc_sync2, rc_sync, sync_base, sync_post,
           litenpu_rt_sync_state_bind_epoch_seen(litenpu_rt_workspace_sync_state(&ws)), g_epoch_inject_count,
           litenpu_rt_sync_state_bind_epoch_valid(litenpu_rt_workspace_sync_state(&ws)) ? 1 : 0,
           probe_epoch_point_count(2u));
    rc_sync2 = litenpu_rt_workspace_sync_begin(&ws) ? 0 : 1;
    sync_next_ok = (litenpu_rt_sync_state_bind_epoch_seen(litenpu_rt_workspace_sync_state(&ws)) ==
                        litenpu_dev_bo_epoch_load(dev) &&
                    litenpu_rt_workspace_get_bo_epoch_seen(&ws) == litenpu_dev_bo_epoch_load(dev)) ? 1u : 0u;
    printf("rt_sync_next_rc=%d rt_sync_next_ok=%u\n", rc_sync2, sync_next_ok);

    /* Warm cache invalidation after a real BO alloc/free epoch bump. */
    litenpu_test_runtime_stale_full_scans = 0u;
    rc_bump = probe_epoch_bump_via_bo(dev);
    warm_base = litenpu_dev_bo_epoch_load(dev);
    rc_sync = litenpu_rt_workspace_sync_begin(&ws) ? 0 : 1;
    warm_scans = litenpu_test_runtime_stale_full_scans;
    warm_seen_ok = (litenpu_rt_workspace_get_bo_epoch_seen(&ws) == warm_base &&
                    litenpu_rt_sync_state_bind_epoch_seen(litenpu_rt_workspace_sync_state(&ws)) == warm_base) ? 1u : 0u;
    litenpu_test_runtime_stale_full_scans = 0u;
    rc_sync2 = litenpu_rt_workspace_sync_begin(&ws) ? 0 : 1;
    warm_warm_scans = litenpu_test_runtime_stale_full_scans;
    printf("rt_warm_inv_rc=%d rt_warm_inv_bump=%d rt_warm_inv_base=%u "
           "rt_warm_inv_seen_ok=%u rt_warm_inv_scans=%u "
           "rt_warm_inv2_rc=%d rt_warm_inv2_scans=%u\n",
           rc_sync, rc_bump, warm_base, warm_seen_ok, warm_scans,
           rc_sync2, warm_warm_scans);

    /* Concurrent real BO alloc/free bumps vs active stale-cache/sync_begin loop. */
    memset(&wr, 0, sizeof(wr));
    wr.dev = dev;
    wr.iters = 400u;
    wr.err = 0;
    if (pthread_create(&th, NULL, probe_epoch_writer_fn, &wr) != 0) {
        conc_err = -1;
    } else {
        for (i = 0u; i < 400u; ++i) {
            if (litenpu_rt_slot_bo(&rt, &ws, 0u) == NULL) conc_bad += 1u;
            if (!litenpu_rt_workspace_sync_begin(&ws)) conc_bad += 1u;
        }
        (void)pthread_join(th, NULL);
        if (wr.err != 0) conc_err = wr.err;
    }
    slot0 = litenpu_rt_slot_bo(&rt, &ws, 0u);
    printf("rt_conc_err=%d rt_conc_bad=%u rt_conc_slot_ok=%d "
           "rt_conc_stale=%d rt_conc_valid=%d\n",
           conc_err, conc_bad, (slot0 != NULL) ? 1 : 0,
           (litenpu_rt_workspace_get_lifecycle_state(&ws) != (uint8_t)LITENPU_RT_WS_STATE_READY) ? 1 : 0,
           litenpu_rt_workspace_get_bo_epoch_valid(&ws) ? 1 : 0);

    litenpu_test_bo_epoch_snapshot_hook = NULL;
    probe_unload_rt(dev, pkg, &rt, &ws);
    dev = NULL;
    pkg = NULL;

    /* Runner batch slice signature build/validate snapshot ordering. */
    {
        litenpu_device_t *rdev = NULL;
        void *rctx = NULL;
        uint8_t *rpkg = NULL;
        size_t rlen = 0u;
        litenpu_runner_cfg_t rcfg;
        litenpu_runner_t *runner = NULL;
        litenpu_io_info_t in_info;
        litenpu_io_info_t out_info;
        litenpu_runner_in_t rin;
        litenpu_runner_out_t rout;
        litenpu_runner_async_t req;
        uint8_t *in_buf = NULL;
        uint8_t *out_buf = NULL;
        uint32_t pure = 0u;
        int rc_open = 1;
        int rc_create = -1;
        int rc_prep = -1;
        uint32_t build_inj = 0u;
        uint32_t build_p5 = 0u;
        uint32_t build_next_p4 = 0u;
        uint32_t build_warm_p4 = 0u;
        uint32_t val_inj = 0u;
        uint32_t val_p4 = 0u;
        uint32_t val_before = 0u;
        uint32_t val_after = 0u;
        uint32_t val_next_p4 = 0u;
        uint32_t val_third_p4 = 0u;
        uint32_t cap1 = 0u;
        uint32_t cap2 = 0u;
        uint32_t cap3 = 0u;
        uint32_t cap4 = 0u;

        rpkg = probe_read_file(pkg_path, &rlen);
        rdev = (rpkg != NULL && rlen > 0u)
            ? probe_open_runner_batch_dev(&rctx) : NULL;
        if (rdev != NULL) {
            rc_open = 0;
            litenpu_runner_cfg_init_default(&rcfg);
            rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
            rcfg.preferred_core = LITENPU_CORE_ANY;
            rc_create = litenpu_runner_create(rdev, rpkg, rlen, &rcfg, &runner);
            if (rc_create == LITENPU_OK && runner != NULL) {
                pure = litenpu_runner_is_pure_hw_single_seg(runner) ? 1u : 0u;
                if (litenpu_runner_get_input_info(runner, 0u, &in_info) != LITENPU_OK ||
                    litenpu_runner_get_output_info(runner, 0u, &out_info) != LITENPU_OK) {
                    rc_create = -1;
                } else {
                    in_buf = (uint8_t *)calloc(1u, in_info.byte_size ? in_info.byte_size : 1u);
                    out_buf = (uint8_t *)calloc(1u, out_info.byte_size ? out_info.byte_size : 1u);
                    if (in_buf == NULL || out_buf == NULL) {
                        rc_create = -1;
                    }
                }
            }
        }
        if (rc_create == LITENPU_OK && runner != NULL) {
            litenpu_test_bo_epoch_hook = NULL;
            litenpu_test_bo_epoch_snapshot_hook = probe_epoch_snapshot_cb;
            memset(&rin, 0, sizeof(rin));
            memset(&rout, 0, sizeof(rout));
            memset(&req, 0, sizeof(req));
            rin.data = in_buf;
            rin.byte_size = in_info.byte_size;
            rout.data = out_buf;
            rout.byte_size = out_info.byte_size;
            litenpu_runner_batch_request_slices(runner, 2u);
            g_epoch_inject_armed = 0u;
            probe_epoch_reset_points();
            probe_epoch_arm_inject(5u);
            rc_prep = litenpu_runner_prepare_batch_item(
                runner, 0u, &rin, 1u, &rout, 1u, 0u, &req);
            build_inj = g_epoch_inject_count;
            build_p5 = probe_epoch_point_count(5u);
            litenpu_runner_abort_batch_all(runner);
            probe_epoch_reset_points();
            cap1 = litenpu_runner_batch_capacity(runner);
            build_next_p4 = probe_epoch_point_count(4u);
            probe_epoch_reset_points();
            cap2 = litenpu_runner_batch_capacity(runner);
            build_warm_p4 = probe_epoch_point_count(4u);

            (void)probe_epoch_bump_via_bo(rdev);
            val_before = litenpu_dev_bo_epoch_load(rdev);
            g_epoch_inject_armed = 0u;
            probe_epoch_reset_points();
            probe_epoch_arm_inject(4u);
            cap3 = litenpu_runner_batch_capacity(runner);
            val_inj = g_epoch_inject_count;
            val_p4 = probe_epoch_point_count(4u);
            val_after = litenpu_dev_bo_epoch_load(rdev);
            probe_epoch_reset_points();
            cap4 = litenpu_runner_batch_capacity(runner);
            val_next_p4 = probe_epoch_point_count(4u);
            probe_epoch_reset_points();
            (void)litenpu_runner_batch_capacity(runner);
            val_third_p4 = probe_epoch_point_count(4u);
        }
        printf("rb_open_rc=%d rb_create_rc=%d rb_pure=%u rb_prep_rc=%d "
               "rb_build_inj=%u rb_build_p5=%u rb_cap1=%u rb_build_next_p4=%u "
               "rb_cap2=%u rb_build_warm_p4=%u rb_val_before=%u "
               "rb_val_after=%u rb_val_inj=%u rb_val_p4=%u rb_cap3=%u "
               "rb_val_next_p4=%u rb_cap4=%u rb_val_third_p4=%u\n",
               rc_open, rc_create, pure, rc_prep, build_inj, build_p5,
               cap1, build_next_p4, cap2, build_warm_p4, val_before,
               val_after, val_inj, val_p4, cap3, val_next_p4, cap4,
               val_third_p4);
        litenpu_test_bo_epoch_snapshot_hook = NULL;
        if (runner != NULL) {
            litenpu_runner_destroy(runner);
        }
        probe_close_runner_batch_dev(rdev, rctx);
        free(in_buf);
        free(out_buf);
        free(rpkg);
    }
    printf("epoch_probe_done=1\n");
    return 0;
}

static uint32_t probe_recovery_active_bos(const litenpu_device_t *dev)
{
    uint32_t n = 0u;
    uint32_t i;
    if (dev == NULL) {
        return 0u;
    }
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != 0u) {
                    n += 1u;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != 0u) {
                n += 1u;
            }
        }
    }
    return n;
}

static int probe_recovery_one(const char *path, const char *tag)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_range_sync_metrics_t m_base, m2, m_rec, m_grow;
    uint32_t steps;
    uint32_t active0, active1, active_rec;
    uint32_t gen0;
    uint32_t rec_hits = 0u, rec_misses = 0u, rec_begin = 0u;
    uint32_t warm_hits = 0u, warm_misses = 0u, warm_trk = 0u;
    uint32_t warm_stale = 0u, warm_slot_ex = 0u;
    uint32_t grow_hits = 0u, grow_misses = 0u, grow_trk = 0u;
    uint32_t bind_before_free = 0u;
    litenpu_bo_t *s0;
    litenpu_bo_t *s0n;
    int rc;
    int rc_free;
    int side_linked0;
    int side_recovery_ok;
    int side_reinit_ok;
    int side_fini_ok;
    int base_ok;
    int rec_scan;
    int slot_ok;
    int active_ok;
    int state_ok;
    int rec_metrics_ok;
    int warm_ok;
    int grow_ok;
    int grow_metrics_ok;
    int grow_warm_ok;
    int reinit_ok;
    int reinit_metrics_ok;

    rc = probe_load_rt(path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc != LITENPU_OK) {
        return 1;
    }
    side_linked0 = (litenpu_rt_workspace_sync_state(&ws) == &ws_sync &&
                    litenpu_rt_workspace_sync_state(&ws) ==
                        litenpu_rt_workspace_sync_state_const(&ws) &&
                    litenpu_rt_workspace_sync_state_const(&ws) == &ws_sync) ? 1 : 0;
    steps = litenpu_rt_model_get_loaded(&rt)->step_count;
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m_base);
    reset_counters();
    rc_free = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                                (uint32_t)LITENPU_SYNC_TO_DEV, &m2);
    base_ok = (rc == LITENPU_OK && rc_free == LITENPU_OK &&
               metrics_equal(&m_base, &m2)) ? 1 : 0;

    s0 = litenpu_rt_slot_bo(&rt, &ws, 0u);
    if (s0 == NULL || !s0->in_use) {
        probe_unload_rt(dev, pkg, &rt, &ws);
        return 1;
    }
    gen0 = s0->generation;
    bind_before_free = litenpu_rt_workspace_sync_bind_version(&ws);
    active0 = probe_recovery_active_bos(dev);
    rc_free = litenpu_bo_free(dev, s0);
    active1 = probe_recovery_active_bos(dev);
    rec_scan = litenpu_rt_workspace_sync_begin(&ws) ? 1 : 0;
    s0n = litenpu_rt_slot_bo(&rt, &ws, 0u);
    active_rec = probe_recovery_active_bos(dev);
    slot_ok = (s0n != NULL && s0n->in_use != 0u &&
               s0n->generation > gen0) ? 1 : 0;
    active_ok = (active1 + 1u == active0 && active_rec == active0) ? 1 : 0;
    state_ok = (litenpu_rt_workspace_state(&ws) == LITENPU_RT_WS_STATE_READY &&
                litenpu_rt_workspace_get_diag(&ws)->code == LITENPU_OK && litenpu_rt_workspace_get_lifecycle_state(&ws) ==
                    (uint8_t)LITENPU_RT_WS_STATE_READY) ? 1 : 0;
    side_recovery_ok = (litenpu_rt_workspace_sync_state(&ws) == &ws_sync &&
                        litenpu_rt_sync_state_bind_valid(litenpu_rt_workspace_sync_state(&ws)) &&
                        litenpu_rt_workspace_sync_bind_version(&ws) != bind_before_free) ? 1 : 0;
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m_rec);
    rec_hits = litenpu_test_exec_sync_cache_hits;
    rec_misses = litenpu_test_exec_sync_cache_misses;
    rec_begin = litenpu_test_runtime_workspace_sync_begin_calls;
    rec_metrics_ok = (rc == LITENPU_OK && metrics_equal(&m_base, &m_rec)) ? 1 : 0;
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m2);
    warm_hits = litenpu_test_exec_sync_cache_hits;
    warm_misses = litenpu_test_exec_sync_cache_misses;
    warm_trk = litenpu_test_exec_trk_resolve_access_calls;
    warm_stale = litenpu_test_runtime_stale_full_scans;
    warm_slot_ex = litenpu_test_runtime_slot_bo_ex_calls;
    warm_ok = (rc == LITENPU_OK && metrics_equal(&m_rec, &m2) &&
               warm_hits == 1u && warm_misses == 0u && warm_trk == 0u &&
               warm_stale == 0u && warm_slot_ex == 0u) ? 1 : 0;

    s0n = litenpu_rt_slot_bo(&rt, &ws, 0u);
    rc_free = (s0n != NULL && litenpu_bo_free(dev, s0n) == LITENPU_OK) ? 1 : 0;
    rc = litenpu_rt_workspace_grow_slices(&ws, 2u);
    grow_ok = (rc_free == 1 && rc == LITENPU_OK &&
               litenpu_rt_workspace_state(&ws) == LITENPU_RT_WS_STATE_READY &&
               probe_recovery_active_bos(dev) == active0) ? 1 : 0;
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m_grow);
    grow_metrics_ok = (rc == LITENPU_OK && metrics_equal(&m_base, &m_grow)) ? 1 : 0;
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m2);
    grow_hits = litenpu_test_exec_sync_cache_hits;
    grow_misses = litenpu_test_exec_sync_cache_misses;
    grow_trk = litenpu_test_exec_trk_resolve_access_calls;
    grow_warm_ok = (rc == LITENPU_OK && metrics_equal(&m_grow, &m2) &&
                    grow_hits == 1u && grow_misses == 0u &&
                    grow_trk == 0u) ? 1 : 0;

    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = 0u;
    wcfg.static_scratch_buf = g_scratch;
    wcfg.static_scratch_bytes = sizeof(g_scratch);
    wcfg.sync_state = &ws_sync;
    rc = litenpu_rt_workspace_reinit(&ws, dev, &rt, &wcfg);
    reinit_ok = (rc == LITENPU_OK && litenpu_rt_workspace_is_initialized(&ws) &&
                 litenpu_rt_workspace_state(&ws) == LITENPU_RT_WS_STATE_READY &&
                 probe_recovery_active_bos(dev) == active0) ? 1 : 0;
    side_reinit_ok = (litenpu_rt_workspace_sync_state(&ws) == &ws_sync &&
                      !litenpu_rt_sync_state_bind_valid(litenpu_rt_workspace_sync_state(&ws)) &&
                      litenpu_rt_workspace_mutation_generation(&ws) == 1u &&
                      litenpu_rt_sync_state_cache_bind_version(litenpu_rt_workspace_sync_state(&ws)) == 0u) ? 1 : 0;
    reset_counters();
    rc = litenpu_exec_sync_workspace_steps(&rt, &ws, litenpu_rt_workspace_sync_state(&ws), 0u, steps,
                                           (uint32_t)LITENPU_SYNC_TO_DEV, &m2);
    reinit_metrics_ok = (rc == LITENPU_OK && metrics_equal(&m_base, &m2)) ? 1 : 0;

    printf("%s_base_ok=%d %s_free_rc=%d %s_rec_scan=%d %s_slot_ok=%d "
           "%s_active_ok=%d %s_state_ok=%d %s_rec_metrics_ok=%d "
           "%s_rec_hits=%u %s_rec_misses=%u %s_rec_begin=%u %s_warm_ok=%d "
           "%s_warm_hits=%u %s_warm_misses=%u %s_warm_trk=%u %s_warm_stale=%u "
           "%s_warm_slot_ex=%u %s_grow_ok=%d %s_grow_metrics_ok=%d "
           "%s_grow_warm_ok=%d %s_grow_hits=%u %s_grow_trk=%u "
           "%s_reinit_ok=%d %s_reinit_metrics_ok=%d "
           "%s_side_linked=%d %s_side_recovery_ok=%d %s_side_reinit_ok=%d\n",
           tag, base_ok, tag, rc_free, tag, rec_scan, tag, slot_ok,
           tag, active_ok, tag, state_ok, tag, rec_metrics_ok,
           tag, rec_hits, tag, rec_misses, tag, rec_begin, tag, warm_ok,
           tag, warm_hits, tag, warm_misses, tag, warm_trk, tag, warm_stale,
           tag, warm_slot_ex, tag, grow_ok, tag, grow_metrics_ok,
           tag, grow_warm_ok, tag, grow_hits, tag, grow_trk,
           tag, reinit_ok, tag, reinit_metrics_ok,
           tag, side_linked0, tag, side_recovery_ok, tag, side_reinit_ok);
    probe_unload_rt(dev, pkg, &rt, &ws);
    side_fini_ok = (litenpu_rt_workspace_sync_state(&ws) == NULL) ? 1 : 0;
    {
        const uint8_t *sp = (const uint8_t *)&ws_sync;
        size_t si;
        for (si = 0u; si < sizeof(ws_sync); ++si) {
            if (sp[si] != 0u) {
                side_fini_ok = 0;
                break;
            }
        }
    }
    printf("%s_side_fini_check=%d\n", tag, side_fini_ok);
    return 0;
}

static int probe_case_recovery(const char *pure_path, const char *hybrid_path)
{
    if (probe_recovery_one(pure_path, "pure") != 0) return 1;
    if (probe_recovery_one(hybrid_path, "hybrid") != 0) return 1;
    printf("recovery_probe_done=1\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 4 && strcmp(argv[1], "recovery") == 0) {
        return probe_case_recovery(argv[2], argv[3]);
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s hybrid|pure|runner|epoch|recovery <pkg> [hybrid_pkg]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "hybrid") == 0) return probe_case_hybrid(argv[2]);
    if (strcmp(argv[1], "pure") == 0) return probe_case_pure(argv[2]);
    if (strcmp(argv[1], "runner") == 0) return probe_case_runner(argv[2]);
    if (strcmp(argv[1], "epoch") == 0) return probe_case_epoch(argv[2]);
    return 2;
}
"""


if __name__ == "__main__":
    unittest.main()
