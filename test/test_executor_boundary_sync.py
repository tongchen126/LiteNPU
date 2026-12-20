#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Focused Phase 5 C-BLOCK-1 order/liveness-aware boundary sync regressions.

Compiles a host C probe against the canonical driver manifest and the opt-in
mock backend, plus synthetic frozen v6 packages derived from a compiled hybrid
model. Verifies:

* stale host-dirty bytes are not copied TO_DEV over newer device data after
  arena reuse across a non-HW segment boundary (C-BLOCK-1 reproduction);
* mixed partial TO_DEV/FROM_DEV overlaps sync only exact needed subranges;
* hybrid CPU/HW positive transitions still sync host-dirty TO_DEV and
  device-dirty FROM_DEV, including end-to-end 0-ULP on device-local and shared
  memory mock configurations;
* pure-HW plans keep boundary-only sync savings (no intermediate ARENA syncs or
  duplicate input syncs);
* access-less COMPUTE_HW steps retain conservative fallback behavior without
  reintroducing stale host overwrites.

All test artifacts remain under the repository ``build/`` directory.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

import numpy as np

from litenpu.common import HWFeature, HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import GoldenTileEmulator, plan_builder as pb, plan_payload as pp, plan_schema as ps
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.models import build_parametric_deconv_onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_DIR = Path(get_build_dir("refactor", "P5", "FIX_C_BLOCK1", "test_artifacts"))
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_PROBE_SRC = _WORK_DIR / "boundary_sync_probe.c"
_PROBE_BIN = _WORK_DIR / "boundary_sync_probe"

_HW_FEATURES = int(HWFeature.FULL)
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
    raise AssertionError("host C compiler required for boundary sync probe")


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
                    f"boundary sync probe compile failed for {src.name}:\n"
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
            f"boundary sync probe link failed:\nSTDOUT:\n{link.stdout}\nSTDERR:\n{link.stderr}"
        )
    return _PROBE_BIN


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
            f"boundary sync probe failed rc={proc.returncode} args={args}:\n"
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


def _plan_single_span(parsed: ps.ParsedPackage, slot: int) -> tuple[int, int]:
    spans = {
        (int(s.byte_offset), int(s.byte_len))
        for t in parsed.tensors
        for s in t.spans
        if int(s.buffer_slot) == int(slot)
    }
    if len(spans) != 1:
        raise AssertionError(f"expected one unique span in slot {slot}, got {sorted(spans)}")
    return next(iter(spans))


def _oracle_output_bytes(pkg_bytes: bytes, input_bytes: bytes) -> bytes:
    emu = GoldenTileEmulator(pkg_bytes, hw_config=_HW_CFG)
    q_in = np.frombuffer(input_bytes, dtype=np.int8).copy()
    out = np.asarray(emu.run(q_in), dtype=np.int8)
    return out.view(np.uint8).reshape(-1).tobytes()


def _acc(
    slot: int,
    mode: int,
    offset: int = 0,
    length: int = 64,
) -> ps.Access:
    return ps.Access(
        buffer_slot=int(slot),
        mode=int(mode),
        flags=0,
        byte_offset=int(offset),
        byte_len=int(length),
        reserved=0,
    )


def _derive_synthetic_package(
    base_parsed: ps.ParsedPackage,
    specs: list[tuple[bool, tuple[ps.Access, ...]]],
) -> bytes:
    """Build a valid v6 package replacing steps/accesses while preserving templates."""
    cpu_templates = [
        s for s in base_parsed.steps if int(s.kind) != int(ps.StepKind.COMPUTE_HW)
    ]
    hw_templates = [
        s for s in base_parsed.steps if int(s.kind) == int(ps.StepKind.COMPUTE_HW)
    ]
    if not cpu_templates or len(hw_templates) < 2:
        raise AssertionError("base package lacks hybrid CPU/HW step templates")
    cpu_idx = 0
    hw_idx = 0
    new_steps: list[ps.Step] = []
    for is_hw, accesses in specs:
        if is_hw:
            tmpl = hw_templates[hw_idx % len(hw_templates)]
            hw_idx += 1
        else:
            tmpl = cpu_templates[cpu_idx % len(cpu_templates)]
            cpu_idx += 1
        new_steps.append(replace(tmpl, access=tuple(accesses), waits_on=()))
    waits = ps.derive_waits_from_access(new_steps)
    chdr = pp.unpack_constants_header(base_parsed.constants)
    op_records_offset = int(chdr.op_records_offset)
    finalized = tuple(
        replace(
            step,
            waits_on=tuple(int(w) for w in waits[i]),
            payload_offset=(
                op_records_offset + i * int(pp.OP_RECORD_BYTES)
                if int(step.payload_kind) == int(ps.PayloadKind.NONE)
                else int(step.payload_offset)
            ),
        )
        for i, step in enumerate(new_steps)
    )
    owned_ranges = [
        (int(step.template_offset), int(step.template_offset) + int(step.template_size))
        for step in finalized
        if int(step.template_size) > 0
    ]

    def _reloc_owned(reloc: ps.Reloc) -> bool:
        start = int(reloc.template_byte_offset)
        end = start + int(reloc.width) // 8
        return any(lo <= start and end <= hi for lo, hi in owned_ranges)

    relocs = tuple(r for r in base_parsed.relocs if _reloc_owned(r))
    tile_total = sum(
        int(step.tile_loop.tile_count) for step in finalized if step.tile_loop.active
    )
    pkg = ps.build_v6_package(
        replace(base_parsed.plan, steps=finalized, relocs=relocs),
        tile_count_total=tile_total,
    )
    ps.parse_v6_package(pkg)
    return pkg


_READ = int(ps.AccessMode.READ)
_WRITE = int(ps.AccessMode.WRITE)


def _build_fixtures() -> dict[str, Path]:
    comp = pb.compile_onnx_to_v6_package(build_parametric_deconv_onnx(), hw_config=_HW_CFG)
    base_pkg = bytes(comp.pkg_bytes)
    parsed = comp.parsed
    in_span = _plan_single_span(parsed, 0)
    rng = np.random.default_rng(303)
    input_bytes = rng.integers(0, 256, size=in_span[1], dtype=np.uint8).tobytes()
    expected = _oracle_output_bytes(base_pkg, input_bytes)

    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["hybrid_pkg"] = _FIXTURE_DIR / "hybrid_pkg.bin"
    paths["hybrid_pkg"].write_bytes(base_pkg)
    paths["hybrid_input"] = _FIXTURE_DIR / "hybrid_input.bin"
    paths["hybrid_input"].write_bytes(input_bytes)
    paths["hybrid_expected"] = _FIXTURE_DIR / "hybrid_expected.bin"
    paths["hybrid_expected"].write_bytes(expected)

    specs: dict[str, list[tuple[bool, tuple[ps.Access, ...]]]] = {
        # C-BLOCK-1 reproduction: CPU write -> HW write (reused arena span) ->
        # non-HW boundary -> HW read. TO_DEV must be empty (device preserved).
        "stale": [
            (False, (_acc(4, _WRITE, 0, 64),)),
            (False, (_acc(4, _READ, 0, 64),)),
            (True, (_acc(4, _WRITE, 0, 64),)),
            (False, (_acc(0, _READ, 0, 64),)),
            (True, (_acc(4, _READ, 0, 64),)),
        ],
        # HW write full span then CPU write half then HW read full span:
        # TO_DEV must sync only the host-dirty [0,32) subrange.
        "partial_to": [
            (False, (_acc(4, _WRITE, 0, 64),)),
            (True, (_acc(4, _WRITE, 0, 64),)),
            (False, (_acc(4, _WRITE, 0, 32),)),
            (True, (_acc(4, _READ, 0, 64),)),
        ],
        # Positive hybrid crossing: CPU write then HW read -> exact TO_DEV.
        "to_positive": [
            (False, (_acc(4, _WRITE, 0, 64),)),
            (True, (_acc(4, _READ, 0, 64),)),
        ],
        # Positive hybrid crossing: HW write then CPU read -> exact FROM_DEV.
        "from_positive": [
            (True, (_acc(4, _WRITE, 0, 64),)),
            (False, (_acc(4, _READ, 0, 64),)),
        ],
        # HW write then CPU overwrite half then CPU read full span:
        # FROM_DEV must sync only [32,64) not overwritten before the read.
        "from_overwritten": [
            (True, (_acc(4, _WRITE, 0, 64),)),
            (False, (_acc(4, _WRITE, 0, 32),)),
            (False, (_acc(4, _READ, 0, 64),)),
        ],
        # Pure-HW two-step chain: only INPUT read TO_DEV and OUTPUT write
        # FROM_DEV; intermediate ARENA reuse needs no host sync.
        "pure_hw": [
            (True, (_acc(0, _READ, 0, 256), _acc(4, _WRITE, 1024, 1600))),
            (True, (_acc(4, _READ, 1024, 1600), _acc(5, _WRITE, 0, 256))),
        ],
        # Access-less HW step after CPU write -> known HW write reuse: fallback
        # still syncs INPUT conservatively, but filtered CPU span must not copy
        # stale host bytes over device data.
        "accessless_stale": [
            (False, (_acc(4, _WRITE, 0, 64),)),
            (True, (_acc(4, _WRITE, 0, 64),)),
            (True, ()),
        ],
        # Access-less HW step FROM fallback remains conservative: full OUTPUT
        # owner slot plus following CPU-read span.
        "accessless_from": [
            (True, ()),
            (False, (_acc(4, _READ, 0, 64),)),
        ],
    }
    for name, step_specs in specs.items():
        # Keep the base plan's six-step count so the frozen LCP2 constants
        # OpRecord count/header cardinalities remain consistent for the loader.
        padded = list(step_specs)
        while len(padded) < 6:
            padded.append((False, ()))
        path = _FIXTURE_DIR / f"{name}.pkg.bin"
        path.write_bytes(_derive_synthetic_package(parsed, padded))
        paths[name] = path
    return paths


class TestExecutorBoundarySync(unittest.TestCase):
    fixtures: dict[str, Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = _build_fixtures()
        _compile_probe()

    def _sync(self, case: str) -> dict[str, int]:
        fields = _run_probe("sync", case, str(self.fixtures[case]))
        self.assertEqual(fields.get("load_rc"), 0, fields)
        self.assertEqual(fields.get("dir_rc"), 0, fields)
        return fields

    def test_01_stale_host_overwrite_after_arena_reuse_preserved(self) -> None:
        f = self._sync("stale")
        self.assertEqual(f["to1_calls"], 0)
        self.assertEqual(f["to1_bytes"], 0)
        self.assertEqual(f["from1_calls"], 0)
        self.assertEqual(f["from1_bytes"], 0)
        self.assertEqual(f["to2_calls"], 0)
        self.assertEqual(f["to2_bytes"], 0)
        self.assertEqual(f["readback_rc"], 0)
        self.assertEqual(f["dev0"], 0x55)
        self.assertEqual(f["dev_ok"], 1)

    def test_02_hybrid_partial_exact_and_positive_sync(self) -> None:
        partial = self._sync("partial_to")
        self.assertEqual(partial["to_calls"], 1)
        self.assertEqual(partial["to_bytes"], 32)
        self.assertEqual(partial["region_ok"], 1)

        to_pos = self._sync("to_positive")
        self.assertEqual(to_pos["to_calls"], 1)
        self.assertEqual(to_pos["to_bytes"], 64)
        self.assertEqual(to_pos["pattern_ok"], 1)

        from_pos = self._sync("from_positive")
        self.assertEqual(from_pos["from_calls"], 1)
        self.assertEqual(from_pos["from_bytes"], 64)
        self.assertEqual(from_pos["pattern_ok"], 1)

        overwritten = self._sync("from_overwritten")
        self.assertEqual(overwritten["from_calls"], 1)
        self.assertEqual(overwritten["from_bytes"], 32)
        self.assertEqual(overwritten["split_ok"], 1)

    def test_03_pure_hw_boundary_savings_and_accessless_fallback(self) -> None:
        pure = self._sync("pure_hw")
        self.assertEqual(pure["to_calls"], 1)
        self.assertEqual(pure["to_bytes"], 256)
        self.assertEqual(pure["from_calls"], 1)
        self.assertEqual(pure["from_bytes"], 256)

        accessless_stale = self._sync("accessless_stale")
        self.assertEqual(accessless_stale["to_calls"], 1)
        self.assertEqual(accessless_stale["to_bytes"], 256)
        self.assertEqual(accessless_stale["dev0"], 0x55)
        self.assertEqual(accessless_stale["dev_ok"], 1)

        accessless_from = self._sync("accessless_from")
        self.assertEqual(accessless_from["from_calls"], 2)
        self.assertEqual(accessless_from["from_bytes"], 4096 + 64)

    def test_04_hybrid_runner_0ulp_device_local_and_shared(self) -> None:
        for local in ("1", "0"):
            proc = subprocess.run(
                [
                    str(_PROBE_BIN),
                    "run_hybrid",
                    str(self.fixtures["hybrid_pkg"]),
                    str(self.fixtures["hybrid_input"]),
                    str(self.fixtures["hybrid_expected"]),
                    local,
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0:
                self.fail(
                    f"hybrid runner probe failed local={local} rc={proc.returncode}:\n"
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
            self.assertEqual(fields.get("open_rc"), 0, fields)
            self.assertEqual(fields.get("create_rc"), 0, fields)
            self.assertEqual(fields.get("rc0"), 0, fields)
            self.assertEqual(fields.get("rc1"), 0, fields)
            self.assertEqual(fields.get("mism0"), 0, fields)
            self.assertEqual(fields.get("mism1"), 0, fields)


_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_runner.h"
#include "litenpu_runtime.h"
#include "litenpu_executor.h"
#include "litenpu_range_sync.h"

static uint8_t g_scratch[65536];

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;
    *len_out = 0u;
    if (path == NULL) return NULL;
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
    if (rc != LITENPU_OK || dev == NULL) {
        return NULL;
    }
    return dev;
}

static int probe_load_sync(
    const char *path,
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
    if (rc != LITENPU_OK || litenpu_rt_workspace_sync_state(ws) != ws_sync ||
        litenpu_rt_workspace_sync_state_const(ws) != ws_sync) {
        litenpu_rt_workspace_fini(ws);
        litenpu_rt_model_fini(rt);
        litenpu_close(dev);
        free(pkg);
        return (rc != LITENPU_OK) ? rc : LITENPU_ERR_INVALID_ARG;
    }
    *dev_out = dev;
    *pkg_out = pkg;
    return LITENPU_OK;
}

static void probe_unload_sync(
    litenpu_device_t *dev,
    uint8_t *pkg,
    litenpu_rt_model_t *rt,
    litenpu_rt_workspace_t *ws)
{
    litenpu_rt_workspace_fini(ws);
    litenpu_rt_model_fini(rt);
    if (dev != NULL) litenpu_close(dev);
    free(pkg);
}

static int probe_sync_steps(
    const litenpu_rt_model_t *rt,
    litenpu_rt_workspace_t *ws,
    uint32_t begin,
    uint32_t end,
    uint32_t dir,
    litenpu_range_sync_metrics_t *metrics)
{
    int rc;
    litenpu_drv_memzero(metrics, sizeof(*metrics));
    rc = litenpu_exec_sync_workspace_steps(rt, ws, litenpu_rt_workspace_sync_state(ws), begin, end, dir, metrics);
    return rc;
}

static int probe_case_stale(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_bo_t *bo4;
    uint8_t *host;
    litenpu_range_sync_metrics_t m_to1, m_from1, m_to2;
    int rc_load, rc_to1, rc_from1, rc_to2, rc_rb;
    int dev_ok;
    uint32_t i;
    int bad = 1;

    rc_load = probe_load_sync(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d dir_rc=1\n", rc_load);
        return 1;
    }
    bo4 = litenpu_rt_slot_bo(&rt, &ws, 4u);
    if (bo4 == NULL || bo4->host_ptr == NULL) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    host = (uint8_t *)bo4->host_ptr;
    memset(host, 0x55, 64u);
    if (litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    memset(host, 0xAA, 64u);

    rc_to1 = probe_sync_steps(&rt, &ws, 2u, 3u, (uint32_t)LITENPU_SYNC_TO_DEV, &m_to1);
    rc_from1 = probe_sync_steps(&rt, &ws, 2u, 3u, (uint32_t)LITENPU_SYNC_FROM_DEV, &m_from1);
    rc_to2 = probe_sync_steps(&rt, &ws, 4u, 5u, (uint32_t)LITENPU_SYNC_TO_DEV, &m_to2);

    memset(host, 0u, 64u);
    rc_rb = litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_FROM_DEV);
    dev_ok = 1;
    for (i = 0u; i < 64u; ++i) {
        if (host[i] != 0x55u) { dev_ok = 0; break; }
    }
    bad = !(rc_to1 == LITENPU_OK && rc_from1 == LITENPU_OK &&
            rc_to2 == LITENPU_OK && rc_rb == LITENPU_OK && dev_ok);
    printf("load_rc=%d dir_rc=%d to1_rc=%d from1_rc=%d to2_rc=%d readback_rc=%d "
           "to1_calls=%llu to1_bytes=%llu from1_calls=%llu from1_bytes=%llu "
           "to2_calls=%llu to2_bytes=%llu dev0=0x%02X dev_ok=%d\n",
           rc_load, bad, rc_to1, rc_from1, rc_to2, rc_rb,
           (unsigned long long)m_to1.bo_sync_calls,
           (unsigned long long)m_to1.bytes_synced,
           (unsigned long long)m_from1.bo_sync_calls,
           (unsigned long long)m_from1.bytes_synced,
           (unsigned long long)m_to2.bo_sync_calls,
           (unsigned long long)m_to2.bytes_synced,
           (unsigned)host[0], dev_ok);
    probe_unload_sync(dev, pkg, &rt, &ws);
    return bad;
}

static int probe_case_partial_to(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_bo_t *bo4;
    uint8_t *host;
    litenpu_range_sync_metrics_t m;
    int rc_load, rc_to, rc_rb;
    int region_ok = 1;
    uint32_t i;
    int bad = 1;

    rc_load = probe_load_sync(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d dir_rc=1\n", rc_load);
        return 1;
    }
    bo4 = litenpu_rt_slot_bo(&rt, &ws, 4u);
    if (bo4 == NULL || bo4->host_ptr == NULL) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    host = (uint8_t *)bo4->host_ptr;
    memset(host, 0x55, 64u);
    if (litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    memset(host, 0xEE, 64u);
    memset(host, 0xCC, 32u);

    rc_to = probe_sync_steps(&rt, &ws, 3u, 4u, (uint32_t)LITENPU_SYNC_TO_DEV, &m);
    memset(host, 0u, 64u);
    rc_rb = litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_FROM_DEV);
    for (i = 0u; i < 32u; ++i) {
        if (host[i] != 0xCCu) { region_ok = 0; break; }
    }
    for (i = 32u; i < 64u && region_ok; ++i) {
        if (host[i] != 0x55u) { region_ok = 0; break; }
    }
    bad = !(rc_to == LITENPU_OK && rc_rb == LITENPU_OK && region_ok);
    printf("load_rc=%d dir_rc=%d to_rc=%d readback_rc=%d "
           "to_calls=%llu to_bytes=%llu region_ok=%d\n",
           rc_load, bad, rc_to, rc_rb,
           (unsigned long long)m.bo_sync_calls,
           (unsigned long long)m.bytes_synced, region_ok);
    probe_unload_sync(dev, pkg, &rt, &ws);
    return bad;
}

static int probe_case_to_positive(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_bo_t *bo4;
    uint8_t *host;
    litenpu_range_sync_metrics_t m;
    uint8_t pattern[64];
    int rc_load, rc_to, rc_rb;
    int pattern_ok = 1;
    uint32_t i;
    int bad = 1;

    rc_load = probe_load_sync(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d dir_rc=1\n", rc_load);
        return 1;
    }
    bo4 = litenpu_rt_slot_bo(&rt, &ws, 4u);
    if (bo4 == NULL || bo4->host_ptr == NULL) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    host = (uint8_t *)bo4->host_ptr;
    memset(host, 0x11, 64u);
    if (litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    for (i = 0u; i < 64u; ++i) {
        pattern[i] = (uint8_t)(0x40u + i);
    }
    memcpy(host, pattern, 64u);
    rc_to = probe_sync_steps(&rt, &ws, 1u, 2u, (uint32_t)LITENPU_SYNC_TO_DEV, &m);
    memset(host, 0u, 64u);
    rc_rb = litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_FROM_DEV);
    for (i = 0u; i < 64u; ++i) {
        if (host[i] != pattern[i]) { pattern_ok = 0; break; }
    }
    bad = !(rc_to == LITENPU_OK && rc_rb == LITENPU_OK && pattern_ok);
    printf("load_rc=%d dir_rc=%d to_rc=%d readback_rc=%d "
           "to_calls=%llu to_bytes=%llu pattern_ok=%d\n",
           rc_load, bad, rc_to, rc_rb,
           (unsigned long long)m.bo_sync_calls,
           (unsigned long long)m.bytes_synced, pattern_ok);
    probe_unload_sync(dev, pkg, &rt, &ws);
    return bad;
}

static int probe_case_from_positive(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_bo_t *bo4;
    uint8_t *host;
    litenpu_range_sync_metrics_t m;
    uint8_t pattern[64];
    int rc_load, rc_from;
    int pattern_ok = 1;
    uint32_t i;
    int bad = 1;

    rc_load = probe_load_sync(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d dir_rc=1\n", rc_load);
        return 1;
    }
    bo4 = litenpu_rt_slot_bo(&rt, &ws, 4u);
    if (bo4 == NULL || bo4->host_ptr == NULL) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    host = (uint8_t *)bo4->host_ptr;
    for (i = 0u; i < 64u; ++i) {
        pattern[i] = (uint8_t)(0x80u + i);
    }
    memcpy(host, pattern, 64u);
    if (litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    memset(host, 0u, 64u);
    rc_from = probe_sync_steps(&rt, &ws, 0u, 1u, (uint32_t)LITENPU_SYNC_FROM_DEV, &m);
    for (i = 0u; i < 64u; ++i) {
        if (host[i] != pattern[i]) { pattern_ok = 0; break; }
    }
    bad = !(rc_from == LITENPU_OK && pattern_ok);
    printf("load_rc=%d dir_rc=%d from_rc=%d "
           "from_calls=%llu from_bytes=%llu pattern_ok=%d\n",
           rc_load, bad, rc_from,
           (unsigned long long)m.bo_sync_calls,
           (unsigned long long)m.bytes_synced, pattern_ok);
    probe_unload_sync(dev, pkg, &rt, &ws);
    return bad;
}

static int probe_case_from_overwritten(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_bo_t *bo4;
    uint8_t *host;
    litenpu_range_sync_metrics_t m;
    uint8_t pattern[64];
    int rc_load, rc_from;
    int split_ok = 1;
    uint32_t i;
    int bad = 1;

    rc_load = probe_load_sync(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d dir_rc=1\n", rc_load);
        return 1;
    }
    bo4 = litenpu_rt_slot_bo(&rt, &ws, 4u);
    if (bo4 == NULL || bo4->host_ptr == NULL) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    host = (uint8_t *)bo4->host_ptr;
    for (i = 0u; i < 64u; ++i) {
        pattern[i] = (uint8_t)(i + 1u);
    }
    memcpy(host, pattern, 64u);
    if (litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    memset(host, 0xAA, 64u);
    rc_from = probe_sync_steps(&rt, &ws, 0u, 1u, (uint32_t)LITENPU_SYNC_FROM_DEV, &m);
    for (i = 0u; i < 32u; ++i) {
        if (host[i] != 0xAAu) { split_ok = 0; break; }
    }
    for (i = 32u; i < 64u && split_ok; ++i) {
        if (host[i] != pattern[i]) { split_ok = 0; break; }
    }
    bad = !(rc_from == LITENPU_OK && split_ok);
    printf("load_rc=%d dir_rc=%d from_rc=%d "
           "from_calls=%llu from_bytes=%llu split_ok=%d\n",
           rc_load, bad, rc_from,
           (unsigned long long)m.bo_sync_calls,
           (unsigned long long)m.bytes_synced, split_ok);
    probe_unload_sync(dev, pkg, &rt, &ws);
    return bad;
}

static int probe_case_pure_hw(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_range_sync_metrics_t mto, mfrom;
    int rc_load, rc_to, rc_from;
    int bad;

    rc_load = probe_load_sync(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d dir_rc=1\n", rc_load);
        return 1;
    }
    rc_to = probe_sync_steps(&rt, &ws, 0u, 2u, (uint32_t)LITENPU_SYNC_TO_DEV, &mto);
    rc_from = probe_sync_steps(&rt, &ws, 0u, 2u, (uint32_t)LITENPU_SYNC_FROM_DEV, &mfrom);
    bad = !(rc_to == LITENPU_OK && rc_from == LITENPU_OK);
    printf("load_rc=%d dir_rc=%d to_rc=%d from_rc=%d "
           "to_calls=%llu to_bytes=%llu from_calls=%llu from_bytes=%llu\n",
           rc_load, bad, rc_to, rc_from,
           (unsigned long long)mto.bo_sync_calls,
           (unsigned long long)mto.bytes_synced,
           (unsigned long long)mfrom.bo_sync_calls,
           (unsigned long long)mfrom.bytes_synced);
    probe_unload_sync(dev, pkg, &rt, &ws);
    return bad;
}

static int probe_case_accessless_stale(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_bo_t *bo4;
    uint8_t *host;
    litenpu_range_sync_metrics_t m;
    int rc_load, rc_to, rc_rb;
    int dev_ok = 1;
    uint32_t i;
    int bad = 1;

    rc_load = probe_load_sync(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d dir_rc=1\n", rc_load);
        return 1;
    }
    bo4 = litenpu_rt_slot_bo(&rt, &ws, 4u);
    if (bo4 == NULL || bo4->host_ptr == NULL) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    host = (uint8_t *)bo4->host_ptr;
    memset(host, 0x55, 64u);
    if (litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_TO_DEV) != LITENPU_OK) {
        probe_unload_sync(dev, pkg, &rt, &ws);
        printf("load_rc=0 dir_rc=1\n");
        return 1;
    }
    memset(host, 0xAA, 64u);
    rc_to = probe_sync_steps(&rt, &ws, 2u, 3u, (uint32_t)LITENPU_SYNC_TO_DEV, &m);
    memset(host, 0u, 64u);
    rc_rb = litenpu_bo_sync_range(dev, bo4, 0ULL, 64ULL, LITENPU_SYNC_FROM_DEV);
    for (i = 0u; i < 64u; ++i) {
        if (host[i] != 0x55u) { dev_ok = 0; break; }
    }
    bad = !(rc_to == LITENPU_OK && rc_rb == LITENPU_OK && dev_ok);
    printf("load_rc=%d dir_rc=%d to_rc=%d readback_rc=%d "
           "to_calls=%llu to_bytes=%llu dev0=0x%02X dev_ok=%d\n",
           rc_load, bad, rc_to, rc_rb,
           (unsigned long long)m.bo_sync_calls,
           (unsigned long long)m.bytes_synced,
           (unsigned)host[0], dev_ok);
    probe_unload_sync(dev, pkg, &rt, &ws);
    return bad;
}

static int probe_case_accessless_from(const char *pkg_path)
{
    litenpu_device_t *dev = NULL;
    uint8_t *pkg = NULL;
    litenpu_rt_model_t rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t ws_sync;
    litenpu_range_sync_metrics_t m;
    int rc_load, rc_from;
    int bad;

    rc_load = probe_load_sync(pkg_path, &dev, &pkg, &rt, &ws, &ws_sync);
    if (rc_load != LITENPU_OK) {
        printf("load_rc=%d dir_rc=1\n", rc_load);
        return 1;
    }
    rc_from = probe_sync_steps(&rt, &ws, 0u, 1u, (uint32_t)LITENPU_SYNC_FROM_DEV, &m);
    bad = !(rc_from == LITENPU_OK);
    printf("load_rc=%d dir_rc=%d from_rc=%d "
           "from_calls=%llu from_bytes=%llu\n",
           rc_load, bad, rc_from,
           (unsigned long long)m.bo_sync_calls,
           (unsigned long long)m.bytes_synced);
    probe_unload_sync(dev, pkg, &rt, &ws);
    return bad;
}

static int probe_run_hybrid(
    const char *pkg_path,
    const char *in_path,
    const char *exp_path,
    uint8_t device_local)
{
    uint8_t *pkg = NULL, *in_buf = NULL, *exp_buf = NULL, *out_buf = NULL;
    size_t pkg_len = 0u, in_len = 0u, exp_len = 0u;
    litenpu_device_t *dev;
    litenpu_runner_cfg_t rcfg;
    litenpu_runner_t *runner = NULL;
    litenpu_io_info_t in_info, out_info;
    litenpu_runner_in_t in_d;
    litenpu_runner_out_t out_d;
    litenpu_run_stats_t stats;
    int rc_open = -1, rc_create = -1, rc0 = -1, rc1 = -1;
    uint32_t mism0 = 0u, mism1 = 0u;
    uint32_t i, run;

    pkg = probe_read_file(pkg_path, &pkg_len);
    in_buf = probe_read_file(in_path, &in_len);
    exp_buf = probe_read_file(exp_path, &exp_len);
    if (pkg == NULL || in_buf == NULL || exp_buf == NULL) {
        printf("open_rc=1\n");
        goto cleanup;
    }
    dev = probe_open_mock(device_local);
    if (dev == NULL) {
        printf("open_rc=1\n");
        goto cleanup;
    }
    rc_open = 0;
    litenpu_runner_cfg_init_default(&rcfg);
    rcfg.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rcfg.preferred_core = LITENPU_CORE_ANY;
    rc_create = litenpu_runner_create(dev, pkg, pkg_len, &rcfg, &runner);
    if (rc_create != LITENPU_OK || runner == NULL) {
        rc_create = (rc_create == LITENPU_OK) ? -1 : rc_create;
        litenpu_close(dev);
        goto cleanup;
    }
    rc_create = litenpu_runner_get_input_info(runner, 0u, &in_info);
    if (rc_create == LITENPU_OK) {
        rc_create = litenpu_runner_get_output_info(runner, 0u, &out_info);
    }
    if (rc_create != LITENPU_OK || in_len != (size_t)in_info.byte_size ||
        exp_len != (size_t)out_info.byte_size) {
        litenpu_runner_destroy(runner);
        litenpu_close(dev);
        goto cleanup;
    }
    out_buf = (uint8_t *)malloc(exp_len > 0u ? exp_len : 1u);
    if (out_buf == NULL) {
        litenpu_runner_destroy(runner);
        litenpu_close(dev);
        rc_create = -1;
        goto cleanup;
    }
    for (run = 0u; run < 2u; ++run) {
        int rc;
        uint32_t mism = 0u;
        memset(out_buf, 0, exp_len);
        memset(&in_d, 0, sizeof(in_d));
        memset(&out_d, 0, sizeof(out_d));
        memset(&stats, 0, sizeof(stats));
        in_d.data = in_buf;
        in_d.byte_size = (uint32_t)in_len;
        out_d.data = out_buf;
        out_d.byte_size = out_info.byte_size;
        rc = litenpu_runner_run_multi(runner, &in_d, 1u, &out_d, 1u, &stats);
        for (i = 0u; i < exp_len; ++i) {
            if (out_buf[i] != exp_buf[i]) ++mism;
        }
        if (run == 0u) { rc0 = rc; mism0 = mism; }
        else { rc1 = rc; mism1 = mism; }
    }
    litenpu_runner_destroy(runner);
    litenpu_close(dev);
    printf("open_rc=%d create_rc=%d rc0=%d rc1=%d mism0=%u mism1=%u\n",
           rc_open, rc_create, rc0, rc1, mism0, mism1);
    free(out_buf);
    free(exp_buf);
    free(in_buf);
    free(pkg);
    return (rc_open == 0 && rc_create == 0 && rc0 == 0 && rc1 == 0 &&
            mism0 == 0u && mism1 == 0u) ? 0 : 1;

cleanup:
    free(out_buf);
    free(exp_buf);
    free(in_buf);
    free(pkg);
    printf("open_rc=%d create_rc=%d rc0=%d rc1=%d mism0=%u mism1=%u\n",
           rc_open, rc_create, rc0, rc1, mism0, mism1);
    return 1;
}

int main(int argc, char **argv)
{
    const char *mode;
    if (argc < 3) {
        fprintf(stderr, "usage: %s sync <case> <pkg> | run_hybrid <pkg> <in> <exp> <local>\n", argv[0]);
        return 2;
    }
    mode = argv[1];
    if (strcmp(mode, "run_hybrid") == 0) {
        uint8_t local;
        if (argc != 6) return 2;
        local = (uint8_t)((strcmp(argv[5], "1") == 0) ? 1u : 0u);
        return probe_run_hybrid(argv[2], argv[3], argv[4], local);
    }
    if (strcmp(mode, "sync") != 0 || argc != 4) return 2;
    if (strcmp(argv[2], "stale") == 0) return probe_case_stale(argv[3]);
    if (strcmp(argv[2], "partial_to") == 0) return probe_case_partial_to(argv[3]);
    if (strcmp(argv[2], "to_positive") == 0) return probe_case_to_positive(argv[3]);
    if (strcmp(argv[2], "from_positive") == 0) return probe_case_from_positive(argv[3]);
    if (strcmp(argv[2], "from_overwritten") == 0) return probe_case_from_overwritten(argv[3]);
    if (strcmp(argv[2], "pure_hw") == 0) return probe_case_pure_hw(argv[3]);
    if (strcmp(argv[2], "accessless_stale") == 0) return probe_case_accessless_stale(argv[3]);
    if (strcmp(argv[2], "accessless_from") == 0) return probe_case_accessless_from(argv[3]);
    return 2;
}
"""


if __name__ == "__main__":
    unittest.main()
