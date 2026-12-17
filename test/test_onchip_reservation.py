#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 5 B-06 per-core ONCHIP affinity, cumulative reservation, binding, and reclaim tests.

Compiles a host C probe under ``build/refactor/P5/FIX_B06_RESET_ALIAS/`` against the
canonical ``driver/sources.mk`` source manifest with the opt-in ``mock://``
backend, then runs each contract case in its own subprocess. A compiled v6
package with a real compiler-emitted ONCHIP tensor layout is patched to require
32 KiB of the 64 KiB per-core on-chip arena so cumulative multi-context
reservation, exhaustion diagnostics, rollback, and affinity fallback are
deterministic and fast.

Covered:
  * deterministic slot/layout mapping: ONCHIP-layout slot resolves to space 7,
    workspace BO is allocated through ``litenpu_onchip_alloc`` on the affinity
    core, template relocation rewrites ONCHIP operand spaces to 7, binding table
    includes ONCHIP space 7, and two co-resident contexts on the same core run
    0-ULP (distinct on-chip offsets);
  * cumulative multi-context reservation on the same/different cores, deterministic
    required/available diagnostics, rollback on partial BO allocation failure
    (DDR slot allocated before ONCHIP failure), destroy reclaim, and core-reset
    reclaim after job retirement;
  * core affinity selection: model explicit preferred core recorded and inherited,
    context explicit core override, deterministic ``CORE_ANY`` fallback to another
    compatible core when the start core's onchip arena is full, invalid-core and
    over-capacity model admission rejection with onchip required/available fields;
  * scheduler ONCHIP binding acceptance (space 7 + ONCHIP BO, owner-core affinity,
    in-flight pin/free BUSY lifecycle) and deterministic rejection of invalid
    ownership/space pairings and cross-core explicit placement;
  * reset reclaim preserves still-manually-pinned BO reservations until retired;
  * reset-reclaim lifetime isolation: a live context/workspace on an ONCHIP core
    is reclaimed by core reset, a new context/workspace reuses the freed BO
    metadata slot on the same core, the stale old context run fails
    deterministically without aliasing/corrupting the new workspace, the new
    context executes 0-ULP, destroy/cleanup leaks no BO/pin/reservation, and
    stale ONCHIP binding tables are rejected by scheduler generation validation.

All test artifacts remain under the repository ``build/`` directory; no skips.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HardwareConfig, HWFeature, IO_DIR_INPUT, IO_DIR_OUTPUT, get_build_dir, get_tool_env
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DRIVER_DIR = _REPO_ROOT / "driver"
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
_WORK_DIR = Path(get_build_dir("refactor", "P5", "FIX_B06_RESET_ALIAS"))
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_PROBE_SRC = _WORK_DIR / "onchip_reservation_probe.c"

_ONCHIP_ARENA_BYTES = 64 * 1024
_ONCHIP_CTX_REQUIRED_BYTES = 32 * 1024
_ONCHIP_OVER_REQUIRED_BYTES = 2 * _ONCHIP_ARENA_BYTES


def _find_cc() -> list[str]:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if cc is None:
            raise AssertionError(
                "Host C compiler unavailable: set CC or install gcc/cc/clang on PATH "
                "(this suite must fail, not skip, without a compiler)"
            )
        argv = [cc]
    elif shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def _build_micro_gemm_onnx() -> onnx.ModelProto:
    rng = np.random.default_rng(102)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr) -> str:
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def qdq(src: str, tag: str, scale: float, zp: int) -> str:
        s = const(f"{tag}_s", np.float32(scale))
        z = const(f"{tag}_z", np.asarray(zp, dtype=np.int8))
        q = f"{tag}_q"
        dq = f"{tag}_dq"
        nodes.append(helper.make_node("QuantizeLinear", [src, s, z], [q], name=f"{tag}_ql"))
        nodes.append(helper.make_node("DequantizeLinear", [q, s, z], [dq], name=f"{tag}_dql"))
        return dq

    def linear(src: str, tag: str, k: int, n: int, *, act: str | None) -> str:
        w_fp = (rng.standard_normal((k, n)) * 0.16).astype(np.float32)
        sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
        zp = np.zeros((n,), dtype=np.int8)
        wq = np.clip(np.rint(w_fp / sc[None, :]) + zp[None, :], -127, 127).astype(np.int8)
        wqn = const(f"{tag}_wq", np.ascontiguousarray(wq.T))
        wsn = const(f"{tag}_ws", sc)
        wzn = const(f"{tag}_wz", zp)
        wdq = f"{tag}_wdq"
        nodes.append(helper.make_node("DequantizeLinear", [wqn, wsn, wzn], [wdq], axis=0, name=f"{tag}_dq"))
        b_i32 = rng.integers(-60, 61, size=(n,), dtype=np.int32)
        bs = (np.float64(0.035) * np.asarray(sc, dtype=np.float64)).astype(np.float32)
        bq = const(f"{tag}_bq", b_i32)
        bsn = const(f"{tag}_bs", bs)
        bzn = const(f"{tag}_bz", np.zeros((n,), dtype=np.int32))
        bdq = f"{tag}_bdq"
        nodes.append(helper.make_node("DequantizeLinear", [bq, bsn, bzn], [bdq], name=f"{tag}_bdql", axis=0))
        raw = f"{tag}_raw"
        nodes.append(helper.make_node("Gemm", [src, wdq, bdq], [raw], transB=1, name=tag))
        if act == "relu":
            r = f"{tag}_relu"
            nodes.append(helper.make_node("Relu", [raw], [r], name=r))
            return qdq(r, tag, 0.045, -128)
        return qdq(raw, tag, 0.045, 0)

    x = qdq("X", "in", 0.03, -6)
    h = linear(x, "fc0", 24, 24, act="relu")
    y = linear(h, "fc_out", 24, 12, act=None)
    nodes.append(helper.make_node("Identity", [y], ["Y"], name="param_gemm_out_id"))
    graph = helper.make_graph(
        nodes,
        "onchip_reservation_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 24])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 12])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    return model


def _write_fixtures() -> dict[str, object]:
    _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    model = _build_micro_gemm_onnx()
    cfg = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=_ONCHIP_ARENA_BYTES)
    res = pb.compile_onnx_to_v6_package(model, hw_config=cfg)
    parsed = ps.parse_v6_package(res.pkg_bytes)
    layouts = [int(t.layout_kind) for t in parsed.plan.tensors]
    assert int(ps.LayoutKind.ONCHIP) in layouts, "compiled fixture lacks ONCHIP tensor layout"
    orig_onchip = int(parsed.plan_header.total_onchip_bytes)
    assert 0 < orig_onchip <= _ONCHIP_CTX_REQUIRED_BYTES

    pkg_ctx = ps.build_v6_package(parsed.plan, total_onchip_bytes=_ONCHIP_CTX_REQUIRED_BYTES)
    ps.parse_v6_package(pkg_ctx)
    pkg_over = ps.build_v6_package(parsed.plan, total_onchip_bytes=_ONCHIP_OVER_REQUIRED_BYTES)
    ps.parse_v6_package(pkg_over)

    emu = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg)
    rng = np.random.default_rng(60601)
    in_binding = next(r for r in emu.io_bindings if int(r.direction) == int(IO_DIR_INPUT))
    out_binding = next(r for r in emu.io_bindings if int(r.direction) == int(IO_DIR_OUTPUT))
    in_bytes = int(in_binding.byte_size)
    out_bytes = int(out_binding.byte_size)
    q_in = rng.integers(-128, 128, size=in_bytes, dtype=np.int8)
    expected = np.asarray(emu.run(q_in), dtype=np.int8).reshape(-1)
    assert expected.size == out_bytes, "emulator output size mismatch"

    paths = {
        "pkg": _FIXTURE_DIR / "pkg_onchip_ctx32k.bin",
        "pkg_over": _FIXTURE_DIR / "pkg_onchip_over.bin",
        "input": _FIXTURE_DIR / "input.bin",
        "expected": _FIXTURE_DIR / "expected.bin",
    }
    paths["pkg"].write_bytes(pkg_ctx)
    paths["pkg_over"].write_bytes(pkg_over)
    paths["input"].write_bytes(np.ascontiguousarray(q_in).tobytes())
    paths["expected"].write_bytes(np.ascontiguousarray(expected).tobytes())

    # Mixed ONCHIP/DDR runtime fixture: representative CNN with slot 4 ONCHIP and
    # slot 6 DDR arena sibling (plus in-place CPU FLATTEN alias step). Patch the
    # declared per-core reservation to 32 KiB so two co-resident contexts fill 64 KiB.
    prep_spec = importlib.util.spec_from_file_location(
        "prepare_model_bundle_onchip_mixed_mod",
        _REPO_ROOT / "demo" / "riscv_linux" / "prepare_model_bundle.py",
    )
    assert prep_spec is not None and prep_spec.loader is not None
    prep_mod = importlib.util.module_from_spec(prep_spec)
    prep_spec.loader.exec_module(prep_mod)
    cnn_onnx = _FIXTURE_DIR / "mixed_cnn.onnx"
    prep_mod.build_representative_cnn_onnx(cnn_onnx)
    mixed_cfg = HardwareConfig(
        features=HWFeature.CORE_BASE,
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        dma_bus_width=128, onchip_arena_bytes=_ONCHIP_ARENA_BYTES,
    )
    mixed_res = pb.compile_onnx_to_v6_package(onnx.load(str(cnn_onnx)), hw_config=mixed_cfg)
    mixed_parsed = ps.parse_v6_package(mixed_res.pkg_bytes)
    assert len(mixed_parsed.plan.buffers) == 7, "mixed CNN fixture must use 7-slot layout"
    assert int(mixed_parsed.plan_header.total_onchip_bytes) > 0
    mixed_onchip = int(mixed_parsed.plan_header.total_onchip_bytes)
    assert 0 < mixed_onchip <= _ONCHIP_CTX_REQUIRED_BYTES
    mixed_pkg = ps.build_v6_package(
        mixed_parsed.plan, total_onchip_bytes=_ONCHIP_CTX_REQUIRED_BYTES,
    )
    ps.parse_v6_package(mixed_pkg)
    mixed_emu = GoldenTileEmulator(mixed_res.pkg_bytes, hw_config=mixed_cfg)
    mixed_in_b = next(
        r for r in mixed_emu.io_bindings if int(r.direction) == int(IO_DIR_INPUT)
    )
    mixed_rng = np.random.default_rng(60602)
    mixed_q_in = mixed_rng.integers(-128, 128, size=int(mixed_in_b.byte_size), dtype=np.int8)
    mixed_expected = np.asarray(mixed_emu.run(mixed_q_in), dtype=np.int8).reshape(-1)
    paths.update({
        "mixed_pkg": _FIXTURE_DIR / "pkg_mixed_onchip_ctx32k.bin",
        "mixed_input": _FIXTURE_DIR / "mixed_input.bin",
        "mixed_expected": _FIXTURE_DIR / "mixed_expected.bin",
    })
    paths["mixed_pkg"].write_bytes(mixed_pkg)
    paths["mixed_input"].write_bytes(np.ascontiguousarray(mixed_q_in).tobytes())
    paths["mixed_expected"].write_bytes(np.ascontiguousarray(mixed_expected).tobytes())

    # Pure all-ONCHIP CNN fixture (6-slot, ONCHIP TILE_BLOCKED root + in-place CPU
    # FLATTEN alias on ONCHIP slot 4) patched to a 32 KiB per-context reservation.
    pure_cfg = HardwareConfig(
        features=HWFeature.VIT,
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        dma_bus_width=128, onchip_arena_bytes=_ONCHIP_ARENA_BYTES,
    )
    pure_res = pb.compile_onnx_to_v6_package(onnx.load(str(cnn_onnx)), hw_config=pure_cfg)
    pure_parsed = ps.parse_v6_package(pure_res.pkg_bytes)
    assert len(pure_parsed.plan.buffers) == 6, "pure CNN fixture must use 6-slot layout"
    assert 0 < int(pure_parsed.plan_header.total_onchip_bytes) <= _ONCHIP_CTX_REQUIRED_BYTES
    pure_pkg = ps.build_v6_package(
        pure_parsed.plan, total_onchip_bytes=_ONCHIP_CTX_REQUIRED_BYTES,
    )
    ps.parse_v6_package(pure_pkg)
    pure_emu = GoldenTileEmulator(pure_res.pkg_bytes, hw_config=pure_cfg)
    pure_in_b = next(
        r for r in pure_emu.io_bindings if int(r.direction) == int(IO_DIR_INPUT)
    )
    pure_q_in = mixed_rng.integers(-128, 128, size=int(pure_in_b.byte_size), dtype=np.int8)
    pure_expected = np.asarray(pure_emu.run(pure_q_in), dtype=np.int8).reshape(-1)
    paths.update({
        "pure_pkg": _FIXTURE_DIR / "pkg_pure_onchip_ctx32k.bin",
        "pure_input": _FIXTURE_DIR / "pure_input.bin",
        "pure_expected": _FIXTURE_DIR / "pure_expected.bin",
    })
    paths["pure_pkg"].write_bytes(pure_pkg)
    paths["pure_input"].write_bytes(np.ascontiguousarray(pure_q_in).tobytes())
    paths["pure_expected"].write_bytes(np.ascontiguousarray(pure_expected).tobytes())

    # Capacity-limited mixed placement (VIT, 1024 B subset in slot 4, remaining roots in
    # slot 6) rebuilt with 64 KiB device geometry + a 32 KiB per-context reservation so the
    # C mock probe can execute HW steps reading/writing both slots 0-ULP.
    cap_cfg = HardwareConfig(
        features=HWFeature.VIT,
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        dma_bus_width=128, onchip_arena_bytes=1024,
    )
    cap_res = pb.compile_onnx_to_v6_package(onnx.load(str(cnn_onnx)), hw_config=cap_cfg)
    cap_parsed = ps.parse_v6_package(cap_res.pkg_bytes)
    assert len(cap_parsed.plan.buffers) == 7, "capacity-limited fixture must use 7-slot layout"
    assert int(cap_parsed.plan_header.total_onchip_bytes) == 1024
    cap_geom = ps.hw_geometry_from_hw_config(pure_cfg)
    cap_pkg = ps.build_v6_package(
        replace(cap_parsed.plan, hw_geometry=cap_geom),
        total_onchip_bytes=_ONCHIP_CTX_REQUIRED_BYTES,
    )
    ps.parse_v6_package(cap_pkg)
    cap_emu = GoldenTileEmulator(cap_pkg, hw_config=pure_cfg)
    cap_in_b = next(
        r for r in cap_emu.io_bindings if int(r.direction) == int(IO_DIR_INPUT)
    )
    cap_q_in = mixed_rng.integers(-128, 128, size=int(cap_in_b.byte_size), dtype=np.int8)
    cap_expected = np.asarray(cap_emu.run(cap_q_in), dtype=np.int8).reshape(-1)
    paths.update({
        "cap_pkg": _FIXTURE_DIR / "pkg_capacity_limited_onchip_ctx32k.bin",
        "cap_input": _FIXTURE_DIR / "capacity_input.bin",
        "cap_expected": _FIXTURE_DIR / "capacity_expected.bin",
    })
    paths["cap_pkg"].write_bytes(cap_pkg)
    paths["cap_input"].write_bytes(np.ascontiguousarray(cap_q_in).tobytes())
    paths["cap_expected"].write_bytes(np.ascontiguousarray(cap_expected).tobytes())

    # Deterministically invalid layouts: mixed ONCHIP/RAW spans in one slot and
    # multiple ONCHIP slots must be rejected by runtime model validation.
    bad_mixed_tensors = []
    flipped = False
    for t in mixed_parsed.plan.tensors:
        if (not flipped and int(t.layout_kind) == int(ps.LayoutKind.ONCHIP) and
                any(int(sp.buffer_slot) == 4 for sp in t.spans)):
            bad_mixed_tensors.append(replace(t, layout_kind=int(ps.LayoutKind.RAW)))
            flipped = True
        else:
            bad_mixed_tensors.append(t)
    assert flipped, "mixed fixture lacks ONCHIP slot4 tensor"
    bad_mixed_plan = replace(mixed_parsed.plan, tensors=tuple(bad_mixed_tensors))
    ps.validate_plan(bad_mixed_plan)
    bad_mixed_pkg = ps.build_v6_package(bad_mixed_plan)

    bad_multi_tensors = []
    flipped = False
    for t in mixed_parsed.plan.tensors:
        if (not flipped and int(t.layout_kind) != int(ps.LayoutKind.ONCHIP) and
                any(int(sp.buffer_slot) == 6 for sp in t.spans)):
            bad_multi_tensors.append(replace(t, layout_kind=int(ps.LayoutKind.ONCHIP)))
            flipped = True
        else:
            bad_multi_tensors.append(t)
    assert flipped, "mixed fixture lacks non-ONCHIP slot6 tensor"
    bad_multi_plan = replace(mixed_parsed.plan, tensors=tuple(bad_multi_tensors))
    ps.validate_plan(bad_multi_plan)
    bad_multi_pkg = ps.build_v6_package(bad_multi_plan)

    # ONCHIP tensor layout outside canonical slot 4 (slot 5 output).
    bad_wrong_slot_tensors = []
    has_slot5_onchip = False
    for t in pure_parsed.plan.tensors:
        if (int(t.layout_kind) == int(ps.LayoutKind.ONCHIP) and
                any(int(sp.buffer_slot) == 4 for sp in t.spans)):
            bad_wrong_slot_tensors.append(replace(t, layout_kind=int(ps.LayoutKind.RAW)))
        elif any(int(sp.buffer_slot) == 5 for sp in t.spans):
            bad_wrong_slot_tensors.append(replace(t, layout_kind=int(ps.LayoutKind.ONCHIP)))
            has_slot5_onchip = True
        else:
            bad_wrong_slot_tensors.append(t)
    assert has_slot5_onchip, "pure fixture lacks slot5 output tensor"
    bad_wrong_slot_plan = replace(
        pure_parsed.plan, tensors=tuple(bad_wrong_slot_tensors),
    )
    ps.validate_plan(bad_wrong_slot_plan)
    bad_wrong_slot_pkg = ps.build_v6_package(bad_wrong_slot_plan)

    # Slot 6 DDR sibling with non-ARENA owner.
    bad_slot6_bufs = list(mixed_parsed.plan.buffers)
    bad_slot6_bufs[6] = replace(
        bad_slot6_bufs[6], owner_class=int(ps.BufferOwner.OUTPUT),
    )
    bad_slot6_owner_plan = replace(
        mixed_parsed.plan, buffers=tuple(bad_slot6_bufs),
    )
    ps.validate_plan(bad_slot6_owner_plan)
    bad_slot6_owner_pkg = ps.build_v6_package(bad_slot6_owner_plan)

    # Slot 6 ARENA sibling without ONCHIP slot 4 (slot 4 relabeled non-ARENA).
    unpaired_tensors = [
        replace(t, layout_kind=int(ps.LayoutKind.RAW))
        if (int(t.layout_kind) == int(ps.LayoutKind.ONCHIP) and
            any(int(sp.buffer_slot) == 4 for sp in t.spans))
        else t
        for t in mixed_parsed.plan.tensors
    ]
    unpaired_bufs = list(mixed_parsed.plan.buffers)
    unpaired_bufs[4] = replace(
        unpaired_bufs[4], owner_class=int(ps.BufferOwner.OUTPUT),
    )
    bad_slot6_unpaired_plan = replace(
        mixed_parsed.plan,
        tensors=tuple(unpaired_tensors),
        buffers=tuple(unpaired_bufs),
    )
    ps.validate_plan(bad_slot6_unpaired_plan)
    bad_slot6_unpaired_pkg = ps.build_v6_package(bad_slot6_unpaired_plan)

    # Two non-ONCHIP ARENA owner slots (slot 4 + slot 6) after removing ONCHIP layouts.
    multi_ddr_tensors = [
        replace(t, layout_kind=int(ps.LayoutKind.RAW))
        if (int(t.layout_kind) == int(ps.LayoutKind.ONCHIP) and
            any(int(sp.buffer_slot) == 4 for sp in t.spans))
        else t
        for t in mixed_parsed.plan.tensors
    ]
    multi_ddr_plan = replace(mixed_parsed.plan, tensors=tuple(multi_ddr_tensors))
    ps.validate_plan(multi_ddr_plan)
    multi_ddr_pkg = ps.build_v6_package(multi_ddr_plan)

    paths.update({
        "mixed_bad_pkg": _FIXTURE_DIR / "pkg_mixed_bad_slot.bin",
        "multi_onchip_bad_pkg": _FIXTURE_DIR / "pkg_multi_onchip_bad.bin",
        "wrong_slot_bad_pkg": _FIXTURE_DIR / "pkg_onchip_wrong_slot.bin",
        "slot6_owner_bad_pkg": _FIXTURE_DIR / "pkg_slot6_wrong_owner.bin",
        "slot6_unpaired_bad_pkg": _FIXTURE_DIR / "pkg_slot6_unpaired.bin",
        "multi_ddr_bad_pkg": _FIXTURE_DIR / "pkg_multiple_ddr_arena.bin",
    })
    paths["mixed_bad_pkg"].write_bytes(bad_mixed_pkg)
    paths["multi_onchip_bad_pkg"].write_bytes(bad_multi_pkg)
    paths["wrong_slot_bad_pkg"].write_bytes(bad_wrong_slot_pkg)
    paths["slot6_owner_bad_pkg"].write_bytes(bad_slot6_owner_pkg)
    paths["slot6_unpaired_bad_pkg"].write_bytes(bad_slot6_unpaired_pkg)
    paths["multi_ddr_bad_pkg"].write_bytes(multi_ddr_pkg)
    return {
        **paths,
        "req": _ONCHIP_CTX_REQUIRED_BYTES,
        "in_bytes": in_bytes,
        "out_bytes": out_bytes,
    }


def _parse_driver_sources_mk() -> dict[str, str]:
    if not _SOURCES_MK.is_file():
        raise AssertionError(f"canonical driver source manifest missing: {_SOURCES_MK}")
    parsed: dict[str, str] = {}
    current: str | None = None
    for raw_line in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        continued = line.endswith("\\")
        if continued:
            line = line[:-1].rstrip()
        stripped = line.strip()
        match = None
        if current is None:
            match = re.match(r"^([A-Za-z0-9_]+)\s*[:?+]?=\s*(.*)$", stripped)
        if match is not None:
            current = match.group(1)
            parsed[current] = match.group(2)
        elif current is not None:
            parsed[current] = (parsed[current] + " " + stripped).strip()
        if not continued:
            current = None
    return parsed


def _manifest_sources(var_name: str) -> list[Path]:
    raw_vars = _parse_driver_sources_mk()
    if var_name not in raw_vars:
        raise AssertionError(f"{_SOURCES_MK} missing {var_name}")
    value = raw_vars[var_name].replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR))
    pattern_re = re.compile(r"\$\(wildcard\s+([^()]*)\)")
    while True:
        match = pattern_re.search(value)
        if match is None:
            break
        expanded: list[str] = []
        for token in match.group(1).split():
            pattern = Path(token)
            for path in sorted(pattern.parent.glob(pattern.name)):
                expanded.append(str(path))
        value = value[: match.start()] + " ".join(expanded) + value[match.end() :]
    value = re.sub(r"\$\(sort\s+([^()]*)\)", r"\1", value)
    if "$(" in value:
        raise AssertionError(f"unexpanded make expression in {var_name}: {value!r}")
    paths = [Path(tok) for tok in value.split() if tok]
    if not paths:
        raise AssertionError(f"{var_name} resolves to no files")
    for path in paths:
        if not path.is_file():
            raise AssertionError(f"manifest source missing: {path}")
    return paths


def _resolve_probe_sources() -> tuple[list[Path], list[Path]]:
    common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
    mock_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    prod_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_PROD_SRCS")
    marker = "int litenpu_get_default_platform_hooks("
    platform_srcs = [p for p in prod_srcs if marker in p.read_text(encoding="utf-8")]
    if len(platform_srcs) != 1:
        raise AssertionError(
            "expected exactly one production source defining default platform hooks, "
            f"found {len(platform_srcs)}"
        )
    return common_srcs, [*mock_srcs, *platform_srcs]


def _compile_jobs(
    cc: list[str],
    jobs: list[tuple[Path, Path, list[str]]],
    env: dict[str, str],
) -> list[tuple[Path, subprocess.CompletedProcess[str]]]:
    def _one(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        src, obj, flags = job
        obj.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [*cc, *flags, "-c", str(src), "-o", str(obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return obj, proc

    workers = min(8, len(jobs)) if jobs else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_one, jobs))


def _compile_probe(cc: list[str], env: dict[str, str]) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    common_srcs, backend_srcs = _resolve_probe_sources()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _PROBE_SRC.write_text(_PROBE_C, encoding="utf-8")

    common_flags = [
        "-std=c99",
        "-D_FILE_OFFSET_BITS=64",
        "-O0",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]
    gnuc_flags = [
        "-std=gnu99",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-D_FILE_OFFSET_BITS=64",
        "-O0",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
    ]
    obj_dir = _WORK_DIR / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[Path, Path, list[str]]] = [
        (_PROBE_SRC, obj_dir / "onchip_reservation_probe.o", gnuc_flags),
    ]
    for src in common_srcs:
        jobs.append((src, obj_dir / f"common_{src.stem}.o", common_flags))
    for src in backend_srcs:
        jobs.append((src, obj_dir / f"backend_{src.stem}.o", gnuc_flags))

    last_error = ""
    for attempt in range(2):
        results = _compile_jobs(cc, jobs, env)
        failures = [
            f"compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            for (_, proc), src in zip(results, [job[0] for job in jobs])
            if proc.returncode != 0
        ]
        if failures:
            last_error = "\n".join(failures)
            if attempt == 0:
                continue
            raise AssertionError(last_error)
        probe_bin = _WORK_DIR / "onchip_reservation_probe"
        link = [
            *cc,
            "-pthread",
            *[str(obj) for obj, _ in results],
            "-lm",
            "-o",
            str(probe_bin),
        ]
        proc = subprocess.run(
            link,
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0:
            return probe_bin
        last_error = f"probe link failed:\n{proc.stdout}{proc.stderr}"
        if attempt == 0:
            continue
    raise AssertionError(last_error)


_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"
#include "litenpu_scheduler.h"
#include "litenpu_context.h"

#define PROBE_RESULT_OK              0
#define PROBE_RESULT_FAIL            1
#define PROBE_EXPECTED_ARGC          7
#define PROBE_ARG_CASE               1
#define PROBE_ARG_PKG                2
#define PROBE_ARG_PKG_OVER           3
#define PROBE_ARG_INPUT              4
#define PROBE_ARG_EXPECTED           5
#define PROBE_ARG_REQ                6

#define PROBE_FEATURE_FULL           0xFu
#define PROBE_CORES_TWO              2u
#define PROBE_CORES_ONE              1u
#define PROBE_CORE_ZERO              0u
#define PROBE_CORE_ONE               1u
#define PROBE_BAD_CORE               2u
#define PROBE_ONCHIP_KB              64u
#define PROBE_ONCHIP_BYTES           ((uint64_t)PROBE_ONCHIP_KB * 1024ULL)
#define PROBE_VRAM_BYTES             (4ULL * 1024ULL * 1024ULL)
#define PROBE_BO_SLOTS_SMALL         4u
#define PROBE_MOCK_URI               "mock://"
#define PROBE_MOCK_MEM_SHARED        0u
#define PROBE_ZERO                   0u
#define PROBE_ONE                    1u
#define PROBE_TWO                    2u
#define PROBE_WAIT_MS                1000u
#define PROBE_SMALL_BO_BYTES         4096ULL
#define PROBE_MEM_PATTERN            0xA5u
#define PROBE_ACTIVE_BO_CAP          64u

static const char *g_case = "init";

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s line %d: %s\n", g_case, __LINE__, (msg)); \
            return PROBE_RESULT_FAIL; \
        } \
    } while (0)

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long sz;
    uint8_t *buf;

    *len_out = 0u;
    if (path == NULL) {
        return NULL;
    }
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)((sz > 0) ? sz : 1));
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int probe_open_mock(
    litenpu_device_t **dev_out,
    uint32_t           cores,
    uint32_t           onchip_kb,
    litenpu_bo_t      *bo_slots,
    uint32_t           bo_slot_cap)
{
    litenpu_mock_cfg_t mcfg;
    litenpu_device_cfg_t dcfg;

    *dev_out = NULL;
    litenpu_mock_cfg_init_default(&mcfg);
    mcfg.num_cores = cores;
    mcfg.vram_bytes = PROBE_VRAM_BYTES;
    mcfg.onchip_kb = onchip_kb;
    mcfg.has_mem_local = true;
    mcfg.mem_is_device_local = PROBE_MOCK_MEM_SHARED;
    mcfg.has_feature_mask = true;
    mcfg.feature_mask = PROBE_FEATURE_FULL;

    litenpu_device_cfg_init_default(&dcfg);
    dcfg.enable_irqs = false;
    dcfg.backend_cfg = &mcfg;
    if (bo_slots != NULL) {
        dcfg.pools.bo_slots = bo_slots;
        dcfg.pools.bo_slot_cap = bo_slot_cap;
    }
    return litenpu_open_uri(PROBE_MOCK_URI, &dcfg, dev_out);
}

static int probe_load_pkg_file(
    litenpu_device_t   *dev,
    const char         *path,
    uint32_t            preferred_core,
    litenpu_model_t   **model_out,
    litenpu_load_diag_t *diag_out)
{
    uint8_t *pkg;
    size_t pkg_len = 0u;
    litenpu_model_cfg_t mcfg;
    int rc;

    *model_out = NULL;
    pkg = probe_read_file(path, &pkg_len);
    if (pkg == NULL || pkg_len == 0u) {
        free(pkg);
        return LITENPU_ERR_IO;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    mcfg.preferred_core = preferred_core;
    if (diag_out != NULL) {
        litenpu_load_diag_init(diag_out);
    }
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg, model_out, diag_out);
    free(pkg);
    return rc;
}

static uint32_t probe_active_bo_count(const litenpu_device_t *dev)
{
    uint32_t n = 0u;
    uint32_t i;

    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                if (chunk->slots[i].in_use != 0u) {
                    ++n;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != 0u) {
                ++n;
            }
        }
    }
    return n;
}

static const litenpu_rt_slot_t *probe_find_onchip_slot(const litenpu_rt_workspace_t *ws)
{
    uint32_t i;
    for (i = 0u; i < ws->slot_count; ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_workspace_get_slot(ws, i);
        if (s != NULL && s->space_id == (uint8_t)LITENPU_SPACE_ONCHIP) {
            return s;
        }
    }
    return NULL;
}

static uint32_t probe_hw_segment_count(const litenpu_rt_model_t *rt)
{
    uint32_t i;
    uint32_t n = 0u;
    uint32_t next_off = 0u;
    bool     prev_hw = false;
    for (i = 0u; i < rt->loaded.step_count; ++i) {
        lp_step_t st;
        litenpu_drv_memzero(&st, sizeof(st));
        if (lp_load_read_step(&rt->loaded, i, &st) != LITENPU_OK) {
            return 0u;
        }
        if (st.kind == (uint8_t)LP_STEP_COMPUTE_HW) {
            if (!prev_hw || st.template_offset != next_off) {
                ++n;
            }
            next_off = st.template_offset + st.template_size;
            prev_hw = true;
        } else {
            prev_hw = false;
        }
    }
    return n;
}

static uint32_t probe_ws_bo_count(const litenpu_rt_model_t *rt)
{
    uint32_t i;
    uint32_t n = 0u;
    for (i = 0u; i < rt->slot_count; ++i) {
        const litenpu_rt_slot_t *s = litenpu_rt_model_get_slot(rt, i);
        if (s != NULL && !litenpu_rt_owner_is_model_owned(s->owner_class) &&
            s->plan_size_bytes > 0ULL) {
            ++n;
        }
    }
    return n;
}

static litenpu_bo_t *probe_find_active_onchip_bo(const litenpu_device_t *dev, uint32_t core)
{
    uint32_t i;
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *chunk = dev->bo_chunks;
        while (chunk != NULL) {
            for (i = 0u; i < chunk->cap; ++i) {
                const litenpu_bo_t *bo = &chunk->slots[i];
                if (bo->in_use != 0u &&
                    bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                    bo->owner_core == core) {
                    return (litenpu_bo_t *)bo;
                }
            }
            chunk = chunk->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            const litenpu_bo_t *bo = &dev->bo_slots[i];
            if (bo->in_use != 0u &&
                bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
                bo->owner_core == core) {
                return (litenpu_bo_t *)bo;
            }
        }
    }
    return NULL;
}

static void probe_make_nop_graph(litenpu_cmd_graph_t *g, litenpu_hw_tile_desc_t *d)
{
    memset(g, 0, sizeof(*g));
    litenpu_hw_desc_make_nop_fence(d, false);
    g->descs = d;
    g->num_descs = 1u;
    g->max_descs = 1u;
    g->required_features = 0u;
    g->used_space_mask = (1u << (uint32_t)LITENPU_SPACE_ONCHIP);
    g->finalized = true;
}

static int probe_make_view(
    litenpu_tensor_view_t   *view,
    const litenpu_io_info_t *info,
    void                    *data)
{
    uint32_t d;
    litenpu_tensor_view_init(view);
    view->data = data;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = (uint32_t)info->ndim;
    for (d = 0u; d < (uint32_t)info->ndim && d < (uint32_t)LITENPU_TENSOR_MAX_DIMS; ++d) {
        view->shape[d] = (int64_t)info->shape[d];
    }
    return PROBE_RESULT_OK;
}

/* Case 1: Cumulative reservation on same/different cores, mapping, binding table, destroy. */
static int probe_case_cumulative(const char *pkg_path, uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_workspace_t ws1, ws2, ws3, ws4, ws5;
    litenpu_device_info_t info_base, info_now;
    litenpu_binding_table_t bt;
    lp_load_diag_t diag;
    const litenpu_rt_slot_t *os;
    litenpu_io_info_t unused_io;
    uint8_t *scratch;
    uint32_t bo_model, bo_after;
    int rc;

    (void)unused_io;
    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open 2-core onchip device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "base info");
    CHECK(info_base.onchip_total_bytes == 2ULL * PROBE_ONCHIP_BYTES, "onchip total bytes");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES, "core0 initial avail");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES, "core1 initial avail");

    CHECK(probe_load_pkg_file(dev, pkg_path, LITENPU_CORE_ANY, &model, NULL) == LITENPU_OK && model != NULL,
          "load onchip model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && rt->initialized, "rt model initialized");
    CHECK(rt->core_id == PROBE_CORE_ZERO, "CORE_ANY model selects core0");
    CHECK(rt->onchip_required_bytes == req, "model onchip requirement");
    bo_model = probe_active_bo_count(dev);
    CHECK(bo_model == 3u, "model owns 3 BOs");
    CHECK(probe_active_bo_count(dev) == bo_model, "model load BO count");

    memset(&ws1, PROBE_MEM_PATTERN, sizeof(ws1));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    rc = litenpu_rt_workspace_init(&ws1, dev, rt, &wcfg);
    CHECK(rc == LITENPU_OK && ws1.initialized, "ws1 init");
    CHECK(ws1.preferred_core == LITENPU_CORE_ANY, "ws1 preferred CORE_ANY");
    CHECK(ws1.core_id == PROBE_CORE_ZERO, "ws1 core0");
    CHECK(ws1.onchip_required_bytes == req, "ws1 required");
    CHECK(ws1.onchip_available_bytes == PROBE_ONCHIP_BYTES, "ws1 available before");
    CHECK(ws1.onchip_reserved_bytes == req, "ws1 reserved");
    CHECK(ws1.onchip_remaining_bytes == PROBE_ONCHIP_BYTES - req, "ws1 remaining");
    CHECK(ws1.required_bytes == ws1.device_required_bytes,
          "ws1 required bytes are device workspace charge");
    CHECK(ws1.onchip_reserved_bytes == req, "ws1 onchip charge split");
    os = probe_find_onchip_slot(&ws1);
    CHECK(os != NULL && os->bo != NULL, "ws1 onchip slot BO");
    CHECK(os->space_id == (uint8_t)LITENPU_SPACE_ONCHIP && os->layout_onchip == 1u,
          "ws1 onchip slot mapped space7");
    CHECK(os->bo->space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
          os->bo->partition == (uint8_t)LITENPU_BO_ONCHIP, "ws1 BO onchip partition");
    CHECK(os->bo->owner_core == PROBE_CORE_ZERO && os->bo->dev_addr == 0ULL,
          "ws1 BO core0 offset0");
    CHECK(os->bo->host_ptr == NULL, "onchip BO host ptr NULL");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES - req,
          "core0 avail after ws1");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "core1 untouched by ws1");

    CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws1, &bt) == LITENPU_OK,
          "build binding table");
    CHECK((bt.valid_mask & (uint8_t)(1u << LITENPU_SPACE_ONCHIP)) != 0u,
          "binding table has ONCHIP bit7");
    CHECK(bt.bo_refs[LITENPU_SPACE_ONCHIP] == os->bo, "binding table onchip BO ref");
    {
        lp_slot_binding_t sb;
        CHECK(litenpu_rt_workspace_get_slot_binding(rt, &ws1, os->slot, &sb) == LITENPU_OK,
              "slot binding lookup");
        CHECK(sb.valid == 1u && sb.space_id == (uint8_t)LITENPU_SPACE_ONCHIP &&
              sb.base_addr64 == os->bo->dev_addr && sb.window_offset == os->bo->dev_addr,
              "slot binding ONCHIP fields");
    }
    CHECK(litenpu_rt_workspace_prepare_templates(rt, &ws1, NULL, NULL) == LITENPU_OK,
          "prepare ONCHIP templates");
    scratch = ws1.scratch;
    CHECK(scratch != NULL && ws1.scratch_bytes >= 128u, "template scratch present");
    {
        uint32_t w15;
        memcpy(&w15, scratch + LP_HW_TILE_DESC_W15_OFFSET, sizeof(w15));
        CHECK(((w15 >> 9) & 0x7u) == (uint32_t)LITENPU_SPACE_ONCHIP,
              "step0 output operand rewritten to ONCHIP space7");
        CHECK(((w15 >> 0) & 0x7u) == (uint32_t)LITENPU_SPACE_INPUT,
              "step0 input operand preserved");
        memcpy(&w15, scratch + LP_HW_TILE_DESC_BYTES + LP_HW_TILE_DESC_W15_OFFSET, sizeof(w15));
        CHECK(((w15 >> 9) & 0x7u) == (uint32_t)LITENPU_SPACE_ONCHIP,
              "second tile output operand rewritten to ONCHIP space7");
        memcpy(&w15, scratch + 2u * LP_HW_TILE_DESC_BYTES + LP_HW_TILE_DESC_W15_OFFSET, sizeof(w15));
        CHECK(((w15 >> 0) & 0x7u) == (uint32_t)LITENPU_SPACE_ONCHIP,
              "step1 input operand rewritten to ONCHIP space7");
        CHECK(((w15 >> 9) & 0x7u) == (uint32_t)LITENPU_SPACE_OUTPUT,
              "step1 output operand preserved");
    }

    memset(&ws2, PROBE_MEM_PATTERN, sizeof(ws2));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    rc = litenpu_rt_workspace_init(&ws2, dev, rt, &wcfg);
    CHECK(rc == LITENPU_OK && ws2.initialized, "ws2 init same core");
    CHECK(ws2.core_id == PROBE_CORE_ZERO, "ws2 core0");
    CHECK(ws2.onchip_available_bytes == PROBE_ONCHIP_BYTES - req, "ws2 available cumulative");
    CHECK(ws2.onchip_reserved_bytes == req, "ws2 reserved");
    CHECK(ws2.onchip_remaining_bytes == 0ULL, "ws2 remaining zero");
    os = probe_find_onchip_slot(&ws2);
    CHECK(os != NULL && os->bo != NULL && os->bo->owner_core == PROBE_CORE_ZERO &&
          os->bo->dev_addr == req, "ws2 onchip offset cumulative");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL, "core0 exhausted");
    bo_after = probe_active_bo_count(dev);
    CHECK(bo_after == 2u * 3u + bo_model, "two workspaces BO count");
    CHECK(litenpu_get_device_info(dev, &info_now) == LITENPU_OK, "info before fail");

    memset(&ws3, PROBE_MEM_PATTERN, sizeof(ws3));
    memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_CORE_ZERO;
    wcfg.diag_out = &diag;
    rc = litenpu_rt_workspace_init(&ws3, dev, rt, &wcfg);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL, "ws3 deterministic ARENA_TOO_SMALL");
    CHECK(ws3.initialized == false, "ws3 not initialized");
    CHECK(diag.code == LITENPU_ERR_ARENA_TOO_SMALL, "ws3 diag code");
    CHECK(diag.required_onchip_bytes == (uint32_t)req, "ws3 diag required onchip");
    CHECK(diag.available_onchip_bytes == 0u, "ws3 diag available onchip");
    CHECK(diag.required_bytes == req && diag.available_bytes == 0ULL, "ws3 diag required/available");
    CHECK(ws3.diag.code == LITENPU_ERR_ARENA_TOO_SMALL &&
          ws3.diag.required_onchip_bytes == (uint32_t)req &&
          ws3.diag.available_onchip_bytes == 0u, "ws3 stored diag");
    CHECK(probe_active_bo_count(dev) == bo_after, "failed ws3 no BO leak");
    {
        litenpu_device_info_t info_after;
        CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "info after fail");
        CHECK(info_after.mem_free_bytes == info_now.mem_free_bytes, "failed ws3 no device mem leak");
    }
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL,
          "failed ws3 preserves core0 avail");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "failed ws3 preserves core1 avail");

    memset(&ws4, PROBE_MEM_PATTERN, sizeof(ws4));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_CORE_ONE;
    rc = litenpu_rt_workspace_init(&ws4, dev, rt, &wcfg);
    CHECK(rc == LITENPU_OK && ws4.initialized, "ws4 explicit core1 succeeds");
    CHECK(ws4.core_id == PROBE_CORE_ONE, "ws4 core1");
    CHECK(ws4.onchip_available_bytes == PROBE_ONCHIP_BYTES, "ws4 core1 full avail");
    CHECK(ws4.onchip_remaining_bytes == PROBE_ONCHIP_BYTES - req, "ws4 remaining");
    os = probe_find_onchip_slot(&ws4);
    CHECK(os != NULL && os->bo != NULL && os->bo->owner_core == PROBE_CORE_ONE &&
          os->bo->dev_addr == 0ULL, "ws4 BO core1 offset0");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES - req,
          "core1 avail after ws4");

    memset(&ws5, PROBE_MEM_PATTERN, sizeof(ws5));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_BAD_CORE;
    rc = litenpu_rt_workspace_init(&ws5, dev, rt, &wcfg);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "invalid explicit core rejected");
    CHECK(ws5.initialized == false && ws5.diag.code == LITENPU_ERR_INVALID_ARG,
          "invalid explicit core diag");
    CHECK(probe_active_bo_count(dev) == bo_after + 3u, "invalid core no BO leak");

    /* Destroy workspaces and verify on-chip/device accounting is restored. */
    litenpu_rt_workspace_fini(&ws1);
    litenpu_rt_workspace_fini(&ws2);
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "destroy restores core0 onchip avail");
    CHECK(probe_active_bo_count(dev) == bo_model + 3u, "destroy ws1/ws2 frees BOs");
    litenpu_rt_workspace_fini(&ws4);
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "destroy restores core1 onchip avail");
    CHECK(probe_active_bo_count(dev) == bo_model, "all workspace BOs freed");
    litenpu_model_destroy(model);
    model = NULL;
    CHECK(probe_active_bo_count(dev) == 0u, "model destroy frees all BOs");
    {
        litenpu_device_info_t info_end;
        CHECK(litenpu_get_device_info(dev, &info_end) == LITENPU_OK, "end info");
        CHECK(info_end.mem_free_bytes == info_base.mem_free_bytes,
              "model/workspace destroy restores device memory");
    }
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Case 2: Model/context affinity selection, CORE_ANY fallback, invalid/overcap admission. */
static int probe_case_affinity(const char *pkg_path, const char *pkg_over_path, uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_workspace_t wsa, wsb, wsc, wsd, wse;
    litenpu_model_cfg_t mcfg;
    litenpu_load_diag_t pdiag;
    lp_load_diag_t wdiag;
    const litenpu_rt_slot_t *os;
    uint8_t *pkg;
    size_t pkg_len = 0u;
    uint32_t bo_before;
    int rc;

    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open affinity device");
    CHECK(probe_load_pkg_file(dev, pkg_path, LITENPU_CORE_ANY, &model, NULL) == LITENPU_OK && model != NULL,
          "load affinity model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && rt->core_id == PROBE_CORE_ZERO, "CORE_ANY model core0");

    /* Fill core0 with two explicit workspaces. */
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_CORE_ZERO;
    CHECK(litenpu_rt_workspace_init(&wsa, dev, rt, &wcfg) == LITENPU_OK, "wsa core0");
    CHECK(litenpu_rt_workspace_init(&wsb, dev, rt, &wcfg) == LITENPU_OK, "wsb core0");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == 0ULL, "core0 full");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES, "core1 empty");

    /* CORE_ANY falls back deterministically to core1 when core0 is full. */
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    rc = litenpu_rt_workspace_init(&wsc, dev, rt, &wcfg);
    CHECK(rc == LITENPU_OK && wsc.initialized, "wsc CORE_ANY fallback");
    CHECK(wsc.core_id == PROBE_CORE_ONE, "wsc selected core1");
    CHECK(wsc.onchip_available_bytes == PROBE_ONCHIP_BYTES, "wsc available core1");
    CHECK(wsc.onchip_remaining_bytes == PROBE_ONCHIP_BYTES - req, "wsc remaining core1");
    os = probe_find_onchip_slot(&wsc);
    CHECK(os != NULL && os->bo != NULL && os->bo->owner_core == PROBE_CORE_ONE &&
          os->bo->dev_addr == 0ULL, "wsc BO core1 offset0");
    CHECK(litenpu_rt_workspace_init(&wsd, dev, rt, &wcfg) == LITENPU_OK, "wsd CORE_ANY core1");
    CHECK(wsd.core_id == PROBE_CORE_ONE, "wsd selected core1");
    os = probe_find_onchip_slot(&wsd);
    CHECK(os != NULL && os->bo != NULL && os->bo->owner_core == PROBE_CORE_ONE &&
          os->bo->dev_addr == req, "wsd BO core1 offset req");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == 0ULL, "core1 full");

    memset(&wdiag, PROBE_MEM_PATTERN, sizeof(wdiag));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.diag_out = &wdiag;
    rc = litenpu_rt_workspace_init(&wse, dev, rt, &wcfg);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL, "all cores full ARENA_TOO_SMALL");
    CHECK(wdiag.required_onchip_bytes == (uint32_t)req && wdiag.available_onchip_bytes == 0u,
          "all cores full diag");
    CHECK(wse.initialized == false, "wse not initialized");

    litenpu_rt_workspace_fini(&wsa);
    litenpu_rt_workspace_fini(&wsb);
    litenpu_rt_workspace_fini(&wsc);
    litenpu_rt_workspace_fini(&wsd);
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES &&
          litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "all affinity workspaces reclaimed");
    litenpu_model_destroy(model);
    model = NULL;

    /* Explicit model preferred core recorded and inherited by CORE_ANY workspace. */
    CHECK(probe_load_pkg_file(dev, pkg_path, PROBE_CORE_ONE, &model, NULL) == LITENPU_OK && model != NULL,
          "load model preferred core1");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && rt->core_id == PROBE_CORE_ONE && rt->preferred_core == PROBE_CORE_ONE,
          "model explicit core1 recorded");
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    CHECK(litenpu_rt_workspace_init(&wsa, dev, rt, &wcfg) == LITENPU_OK && wsa.core_id == PROBE_CORE_ONE,
          "CORE_ANY workspace inherits model core1");
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_CORE_ZERO;
    CHECK(litenpu_rt_workspace_init(&wsb, dev, rt, &wcfg) == LITENPU_OK && wsb.core_id == PROBE_CORE_ZERO,
          "explicit context core0 overrides model preference");
    litenpu_rt_workspace_fini(&wsa);
    litenpu_rt_workspace_fini(&wsb);
    litenpu_model_destroy(model);
    model = NULL;

    /* Invalid preferred core and over-capacity model admission diagnostics. */
    pkg = probe_read_file(pkg_path, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read pkg");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    mcfg.preferred_core = PROBE_BAD_CORE;
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg, &model, &pdiag);
    CHECK(rc == LITENPU_ERR_INVALID_ARG && model == NULL && pdiag.code == LITENPU_ERR_INVALID_ARG,
          "inline model invalid preferred core");
    free(pkg);
    litenpu_close(dev);
    dev = NULL;

    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open overcap device");
    bo_before = probe_active_bo_count(dev);
    memset(&pdiag, PROBE_MEM_PATTERN, sizeof(pdiag));
    rc = probe_load_pkg_file(dev, pkg_over_path, PROBE_CORE_ZERO, &model, &pdiag);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL && model == NULL, "overcap model load rejected");
    CHECK(pdiag.code == LITENPU_ERR_ARENA_TOO_SMALL &&
          pdiag.required_onchip_bytes == (uint32_t)(2ULL * PROBE_ONCHIP_BYTES) &&
          pdiag.available_onchip_bytes == (uint32_t)PROBE_ONCHIP_BYTES,
          "overcap model diag required/available");
    CHECK(probe_active_bo_count(dev) == bo_before, "overcap model load no BO leak");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "overcap model load no onchip mutation");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Case 3: Partial-failure rollback across DDR + ONCHIP allocations (BO metadata pool exhaustion). */
static int probe_case_rollback(const char *pkg_path, uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_workspace_t ws;
    litenpu_bo_t bo_slots[PROBE_BO_SLOTS_SMALL];
    litenpu_device_info_t info_before, info_after;
    lp_load_diag_t wdiag;
    uint32_t bo_after_model;
    int rc;

    memset(bo_slots, 0, sizeof(bo_slots));
    CHECK(probe_open_mock(&dev, PROBE_CORES_ONE, PROBE_ONCHIP_KB,
                          bo_slots, PROBE_BO_SLOTS_SMALL) == LITENPU_OK && dev != NULL,
          "open small-BO-pool device");
    CHECK(probe_load_pkg_file(dev, pkg_path, LITENPU_CORE_ANY, &model, NULL) == LITENPU_OK && model != NULL,
          "load model in small BO pool");
    rt = litenpu_model_get_rt_model(model);
    bo_after_model = probe_active_bo_count(dev);
    CHECK(bo_after_model == 3u, "small pool model BOs=3");
    CHECK(litenpu_get_device_info(dev, &info_before) == LITENPU_OK, "small pool info before");

    memset(&ws, PROBE_MEM_PATTERN, sizeof(ws));
    memset(&wdiag, PROBE_MEM_PATTERN, sizeof(wdiag));
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_CORE_ZERO;
    wcfg.diag_out = &wdiag;
    rc = litenpu_rt_workspace_init(&ws, dev, rt, &wcfg);
    CHECK(rc == LITENPU_ERR_POOL_EXHAUSTED, "partial allocation pool exhausted");
    CHECK(ws.initialized == false, "failed workspace not initialized");
    CHECK(wdiag.code == LITENPU_ERR_POOL_EXHAUSTED, "rollback diag code");
    CHECK(wdiag.required_onchip_bytes == (uint32_t)req &&
          wdiag.available_onchip_bytes == (uint32_t)PROBE_ONCHIP_BYTES,
          "rollback onchip diag required/available");
    CHECK(probe_active_bo_count(dev) == bo_after_model, "rollback frees partial DDR BO");
    CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "small pool info after");
    CHECK(info_after.mem_free_bytes == info_before.mem_free_bytes, "rollback restores device free");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "rollback restores onchip avail");
    litenpu_model_destroy(model);
    CHECK(probe_active_bo_count(dev) == 0u, "small pool all BOs freed");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Case 4: Scheduler ONCHIP binding accept/reject, owner-core affinity, pin lifecycle. */
static int probe_case_scheduler(const char *pkg_path, uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_bo_t *oc0 = NULL, *oc1 = NULL, *arena = NULL;
    litenpu_binding_table_t bt, bt_bad;
    litenpu_binding_table_t bt_empty;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_cmd_graph_t graph;
    litenpu_fence_t fence;
    int rc;

    (void)pkg_path;
    (void)req;
    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open scheduler onchip device");
    CHECK(litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_SMALL_BO_BYTES, &oc0) == LITENPU_OK && oc0 != NULL,
          "alloc oc0");
    CHECK(litenpu_onchip_alloc(dev, PROBE_CORE_ONE, PROBE_SMALL_BO_BYTES, &oc1) == LITENPU_OK && oc1 != NULL,
          "alloc oc1");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_SMALL_BO_BYTES, &arena) == LITENPU_OK &&
          arena != NULL, "alloc arena BO");

    litenpu_binding_init(&bt);
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ONCHIP, oc0) == LITENPU_OK,
          "bind onchip BO to space7");
    CHECK((bt.valid_mask & (uint8_t)(1u << LITENPU_SPACE_ONCHIP)) != 0u, "space7 valid bit");
    CHECK(bt.bo_refs[LITENPU_SPACE_ONCHIP] == oc0, "space7 bo_ref");
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ARENA, oc0) == LITENPU_ERR_INVALID_ARG,
          "onchip BO cannot bind arena space");
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ONCHIP, arena) == LITENPU_ERR_INVALID_ARG,
          "non-onchip BO cannot bind space7");
    CHECK(litenpu_binding_set_addr(&bt, (uint8_t)LITENPU_SPACE_ONCHIP, PROBE_SMALL_BO_BYTES) ==
          LITENPU_ERR_INVALID_ARG, "raw space7 binding rejected");

    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = LITENPU_CORE_ANY;
    probe_make_nop_graph(&graph, &desc);
    memset(&fence, 0, sizeof(fence));
    rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fence);
    CHECK(rc == LITENPU_OK, "submit graph with onchip binding");
    CHECK(fence.core_id == PROBE_CORE_ZERO, "onchip affinity forces owner core0");
    CHECK(oc0->pin_count == 1u, "onchip BO pinned in flight");
    CHECK(litenpu_bo_free(dev, oc0) == LITENPU_ERR_BUSY, "pinned onchip BO free BUSY");
    CHECK(litenpu_wait(dev, fence, PROBE_WAIT_MS) == LITENPU_OK, "wait onchip graph");
    CHECK(oc0->pin_count == 0u, "onchip BO unpinned after completion");

    /* Explicit preferred core different from ONCHIP owner core is rejected deterministically. */
    litenpu_binding_init(&bt_bad);
    CHECK(litenpu_binding_set_bo(&bt_bad, (uint8_t)LITENPU_SPACE_ONCHIP, oc1) == LITENPU_OK,
          "bind oc1 core1");
    opts.preferred_core = PROBE_CORE_ZERO;
    memset(&fence, 0, sizeof(fence));
    rc = litenpu_submit_graph(dev, &graph, &bt_bad, &opts, &fence);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "cross-core explicit placement rejected");
    CHECK(oc1->pin_count == 0u, "rejected submission leaves oc1 unpinned");
    CHECK(fence.job_id == 0ULL, "rejected submission leaves fence zero");

    opts.preferred_core = LITENPU_CORE_ANY;
    rc = litenpu_submit_graph(dev, &graph, &bt_bad, &opts, &fence);
    CHECK(rc == LITENPU_OK && fence.core_id == PROBE_CORE_ONE,
          "CORE_ANY routes onchip binding to owner core1");
    CHECK(oc1->pin_count == 1u, "oc1 pinned");
    CHECK(litenpu_wait(dev, fence, PROBE_WAIT_MS) == LITENPU_OK, "wait oc1 graph");
    CHECK(oc1->pin_count == 0u, "oc1 unpinned");

    /* Invalid ownership / space tables are rejected deterministically. */
    litenpu_binding_init(&bt_bad);
    bt_bad.valid_mask = (uint8_t)(1u << LITENPU_SPACE_ONCHIP);
    opts.preferred_core = LITENPU_CORE_ANY;
    rc = litenpu_submit_graph(dev, &graph, &bt_bad, &opts, &fence);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "onchip bit without BO rejected");

    litenpu_binding_init(&bt_bad);
    bt_bad.valid_mask = (uint8_t)(1u << LITENPU_SPACE_ONCHIP);
    bt_bad.bo_refs[LITENPU_SPACE_ONCHIP] = arena;
    rc = litenpu_submit_graph(dev, &graph, &bt_bad, &opts, &fence);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "non-onchip BO in space7 table rejected");

    litenpu_binding_init(&bt_bad);
    bt_bad.valid_mask = (uint8_t)(1u << LITENPU_SPACE_ARENA);
    bt_bad.bo_refs[LITENPU_SPACE_ARENA] = oc0;
    rc = litenpu_submit_graph(dev, &graph, &bt_bad, &opts, &fence);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "onchip BO in arena table rejected");

    litenpu_binding_init(&bt_empty);
    rc = litenpu_submit_graph(dev, &graph, &bt_empty, &opts, &fence);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "graph using space7 requires bound ONCHIP BO");

    CHECK(litenpu_bo_free(dev, oc0) == LITENPU_OK, "free oc0");
    CHECK(litenpu_bo_free(dev, oc1) == LITENPU_OK, "free oc1");
    CHECK(litenpu_bo_free(dev, arena) == LITENPU_OK, "free arena");
    CHECK(probe_active_bo_count(dev) == 0u, "scheduler case BOs freed");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Case 5: Core reset reclaim after work retirement + preserve manually-pinned BO. */
static int probe_case_reset(const char *pkg_path, uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_rt_workspace_t ws;
    litenpu_bo_t *oc0 = NULL, *oc1 = NULL, *oc2 = NULL;
    litenpu_binding_table_t bt, ws_bt;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_cmd_graph_t graph;
    litenpu_fence_t fence;
    const litenpu_rt_slot_t *os;
    litenpu_device_info_t info_model, info_end;
    uint32_t bo_model;
    int rc;
    int poll_rc;

    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open reset device");
    CHECK(litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, req, &oc0) == LITENPU_OK, "alloc oc0 core0");
    CHECK(litenpu_onchip_alloc(dev, PROBE_CORE_ONE, req, &oc1) == LITENPU_OK, "alloc oc1 core1");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES - req, "core0 used");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES - req, "core1 used");

    litenpu_binding_init(&bt);
    CHECK(litenpu_binding_set_bo(&bt, (uint8_t)LITENPU_SPACE_ONCHIP, oc0) == LITENPU_OK,
          "bind oc0");
    litenpu_submit_opts_init_default(&opts);
    opts.preferred_core = LITENPU_CORE_ANY;
    probe_make_nop_graph(&graph, &desc);
    rc = litenpu_submit_graph(dev, &graph, &bt, &opts, &fence);
    CHECK(rc == LITENPU_OK && fence.core_id == PROBE_CORE_ZERO, "submit oc0 job");
    CHECK(oc0->pin_count == 1u, "oc0 pinned");
    CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK, "soft reset core0");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "reset reclaims retired core0 onchip");
    CHECK(oc0->in_use == 0u, "reset clears retired onchip BO");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES - req,
          "reset leaves core1 onchip intact");
    CHECK(oc1->in_use == 1u, "core1 BO remains active");
    poll_rc = litenpu_poll(dev, fence);
    CHECK(poll_rc == LITENPU_ERR_CORE_RESET, "reset fence reports CORE_RESET");
    CHECK(litenpu_bo_free(dev, oc1) == LITENPU_OK, "free oc1");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "core1 free restores avail");

    /* Workspace ONCHIP BO reclaim on soft reset + clean workspace destroy. */
    CHECK(probe_load_pkg_file(dev, pkg_path, PROBE_CORE_ZERO, &model, NULL) == LITENPU_OK && model != NULL,
          "load model for reset reclaim");
    rt = litenpu_model_get_rt_model(model);
    bo_model = probe_active_bo_count(dev);
    CHECK(bo_model == 3u, "model BO count reset case");
    CHECK(litenpu_get_device_info(dev, &info_model) == LITENPU_OK, "info model reset");
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.preferred_core = PROBE_CORE_ZERO;
    CHECK(litenpu_rt_workspace_init(&ws, dev, rt, &wcfg) == LITENPU_OK, "workspace reset case");
    os = probe_find_onchip_slot(&ws);
    CHECK(os != NULL && os->bo != NULL, "workspace onchip BO reset case");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES - req,
          "workspace onchip reserved");
    CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws, &ws_bt) == LITENPU_OK,
          "workspace binding table reset case");
    opts.preferred_core = LITENPU_CORE_ANY;
    rc = litenpu_submit_graph(dev, &graph, &ws_bt, &opts, &fence);
    CHECK(rc == LITENPU_OK && fence.core_id == PROBE_CORE_ZERO, "submit workspace onchip job");
    CHECK(os->bo->pin_count == 1u, "workspace onchip BO pinned");
    CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK, "soft reset workspace core0");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "reset reclaims workspace onchip BO");
    CHECK(os->bo->in_use == 0u, "reset clears workspace onchip BO struct");
    poll_rc = litenpu_poll(dev, fence);
    CHECK(poll_rc == LITENPU_ERR_CORE_RESET, "workspace reset fence CORE_RESET");
    {
        lp_slot_binding_t stale_sb;
        litenpu_binding_table_t stale_bt;
        CHECK(litenpu_rt_workspace_get_slot_binding(rt, &ws, os->slot, &stale_sb) ==
              LITENPU_ERR_INVALID_ARG, "reset-invalidated workspace slot binding deterministic reject");
        CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws, &stale_bt) ==
              LITENPU_ERR_INVALID_ARG, "reset-invalidated workspace table deterministic reject");
        CHECK(litenpu_rt_workspace_prepare_templates(rt, &ws, NULL, NULL) ==
              LITENPU_ERR_INVALID_ARG, "reset-invalidated workspace templates deterministic reject");
    }
    litenpu_rt_workspace_fini(&ws);
    CHECK(probe_active_bo_count(dev) == bo_model, "workspace fini after reset no leak");
    CHECK(litenpu_get_device_info(dev, &info_end) == LITENPU_OK, "info end after ws fini");
    CHECK(info_end.mem_free_bytes == info_model.mem_free_bytes,
          "workspace fini restores device free after reset");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "onchip avail stays restored after ws fini");

    /* Manual pin is preserved across reset until retired (unpinned) then freed. */
    CHECK(litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_SMALL_BO_BYTES, &oc2) == LITENPU_OK,
          "alloc oc2");
    CHECK(litenpu_bo_pin(dev, oc2) == LITENPU_OK, "manual pin oc2");
    CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK, "reset with manual pin");
    CHECK(oc2->in_use == 1u && oc2->pin_count == 1u, "pinned BO preserved across reset");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES - PROBE_SMALL_BO_BYTES,
          "pinned reservation not reclaimed");
    CHECK(litenpu_bo_unpin(dev, oc2) == LITENPU_OK, "unpin oc2");
    CHECK(litenpu_bo_free(dev, oc2) == LITENPU_OK, "free oc2");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "onchip avail restored after unpin/free");
    litenpu_model_destroy(model);
    CHECK(probe_active_bo_count(dev) == 0u, "reset case all BOs freed");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Case 7: Reset-reclaim stale context/workspace binding isolation + BO slot reuse. */
static int probe_case_reset_alias(
    const char *pkg_path,
    const char *input_path,
    const char *expected_path,
    uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_context_t *ctx_old = NULL, *ctx_new = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t in_view, out_view;
    litenpu_bo_t *dummy = NULL;
    litenpu_bo_t *old_oc = NULL, *new_oc = NULL;
    litenpu_bo_t *oc_old = NULL, *oc_new = NULL, *oc_pin = NULL;
    litenpu_binding_table_t bt_old, bt_new;
    litenpu_submit_opts_t opts;
    litenpu_hw_tile_desc_t desc;
    litenpu_cmd_graph_t graph;
    litenpu_fence_t fence;
    litenpu_device_info_t info_base, info_end;
    litenpu_run_stats_t stats;
    uint8_t *in_bytes = NULL, *exp_bytes = NULL, *out_buf = NULL;
    size_t in_len = 0u, exp_len = 0u;
    uint32_t old_gen;
    uint32_t bo_model;
    int rc;
    int rc_old;
    int rc_old2;

    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open reset-alias device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "reset-alias info base");
    CHECK(probe_load_pkg_file(dev, pkg_path, PROBE_CORE_ZERO, &model, NULL) == LITENPU_OK && model != NULL,
          "load reset-alias model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && rt->core_id == PROBE_CORE_ZERO && rt->onchip_required_bytes == req,
          "reset-alias model core0/onchip requirement");
    bo_model = probe_active_bo_count(dev);
    CHECK(bo_model == 3u, "reset-alias model BO count");
    in_bytes = probe_read_file(input_path, &in_len);
    exp_bytes = probe_read_file(expected_path, &exp_len);
    CHECK(in_bytes != NULL && exp_bytes != NULL && in_len > 0u && exp_len > 0u,
          "reset-alias read fixtures");
    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK, "reset-alias input info");
    CHECK(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK, "reset-alias output info");
    CHECK(in_info.byte_size == (uint32_t)in_len && out_info.byte_size == (uint32_t)exp_len,
          "reset-alias fixture sizes");
    out_buf = (uint8_t *)malloc(exp_len);
    CHECK(out_buf != NULL, "reset-alias out buf");
    probe_make_view(&in_view, &in_info, in_bytes);
    probe_make_view(&out_view, &out_info, out_buf);

    /* Reserve one DDR BO before the old context so the freed old ONCHIP BO metadata slot is
     * guaranteed to be the exact slot reused by the new context's ONCHIP workspace BO. */
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_ARENA, PROBE_SMALL_BO_BYTES, &dummy) == LITENPU_OK &&
          dummy != NULL, "reset-alias dummy BO alloc");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORE_ZERO;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx_old) == LITENPU_OK && ctx_old != NULL,
          "create old core0 context");
    old_oc = probe_find_active_onchip_bo(dev, PROBE_CORE_ZERO);
    CHECK(old_oc != NULL && old_oc->in_use == 1u && old_oc->pin_count == 0u,
          "old context ONCHIP workspace BO active");
    CHECK(old_oc->generation != 0u, "old ONCHIP BO has nonzero generation");
    old_gen = old_oc->generation;
    CHECK(dummy->slot_index < old_oc->slot_index, "dummy slot precedes old ONCHIP BO slot");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES - req,
          "old context reserves core0 onchip");

    memset(out_buf, PROBE_MEM_PATTERN, exp_len);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run(ctx_old, &in_view, 1u, &out_view, 1u, &stats);
    CHECK(rc == LITENPU_OK, "old context initial run succeeds");
    CHECK(memcmp(out_buf, exp_bytes, exp_len) == 0, "old context initial 0-ULP output");
    CHECK(old_oc->in_use == 1u && old_oc->pin_count == 0u,
          "old context ONCHIP BO idle after run");

    /* Core reset reclaims the live idle old context's unpinned ONCHIP workspace BO. */
    CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK,
          "soft reset core0 reclaims old workspace");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "reset restores core0 onchip availability");
    CHECK(old_oc->in_use == 0u && old_oc->generation == old_gen,
          "reset clears old ONCHIP BO while preserving generation");

    CHECK(litenpu_bo_free(dev, dummy) == LITENPU_OK, "free dummy BO before new context");
    dummy = NULL;

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORE_ZERO;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx_new) == LITENPU_OK && ctx_new != NULL,
          "create new core0 context after reset");
    new_oc = probe_find_active_onchip_bo(dev, PROBE_CORE_ZERO);
    CHECK(new_oc != NULL && new_oc == old_oc,
          "new context ONCHIP BO reuses old metadata slot pointer");
    CHECK(new_oc->in_use == 1u && new_oc->pin_count == 0u,
          "reused ONCHIP BO active/unpinned");
    CHECK(new_oc->generation != 0u && new_oc->generation != old_gen,
          "reused ONCHIP BO has new generation");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES - req,
          "new context reserves core0 onchip");

    /* Stale old context/workspace must fail deterministically without touching the new BO. */
    memset(out_buf, PROBE_MEM_PATTERN, exp_len);
    memset(&stats, 0, sizeof(stats));
    rc_old = litenpu_context_run(ctx_old, &in_view, 1u, &out_view, 1u, &stats);
    CHECK(rc_old != LITENPU_OK, "stale old context run fails after reset/reuse");
    CHECK(rc_old == LITENPU_ERR_BAD_PLAN || rc_old == LITENPU_ERR_INVALID_ARG,
          "stale old context deterministic error code");
    memset(&stats, 0, sizeof(stats));
    rc_old2 = litenpu_context_run(ctx_old, &in_view, 1u, &out_view, 1u, &stats);
    CHECK(rc_old2 == rc_old, "stale old context repeated failure deterministic");
    CHECK(new_oc->in_use == 1u && new_oc->pin_count == 0u,
          "stale old context run leaves new ONCHIP BO unpinned/active");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES - req,
          "stale old context run preserves new reservation");

    memset(out_buf, PROBE_MEM_PATTERN, exp_len);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run(ctx_new, &in_view, 1u, &out_view, 1u, &stats);
    CHECK(rc == LITENPU_OK, "new context runs after old stale failure");
    CHECK(memcmp(out_buf, exp_bytes, exp_len) == 0, "new context 0-ULP output");

    /* Destroying the stale old context must not free/clobber the reused new context BO. */
    litenpu_context_destroy(ctx_old);
    ctx_old = NULL;
    CHECK(new_oc->in_use == 1u && new_oc->pin_count == 0u &&
          new_oc->generation != old_gen,
          "old context destroy preserves new reused ONCHIP BO");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES - req,
          "old context destroy preserves new reservation");
    memset(out_buf, PROBE_MEM_PATTERN, exp_len);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run(ctx_new, &in_view, 1u, &out_view, 1u, &stats);
    CHECK(rc == LITENPU_OK, "new context still runs after old destroy");
    CHECK(memcmp(out_buf, exp_bytes, exp_len) == 0, "new context post-destroy 0-ULP output");

    litenpu_context_destroy(ctx_new);
    ctx_new = NULL;
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "new context destroy reclaims core0 onchip");
    CHECK(probe_active_bo_count(dev) == bo_model,
          "old/new context destroy frees all workspace BOs");

    /* Direct stale-binding generation test with public onchip_reset + metadata slot reuse. */
    CHECK(litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_SMALL_BO_BYTES, &oc_old) == LITENPU_OK &&
          oc_old != NULL, "reset-alias manual old ONCHIP BO");
    litenpu_binding_init(&bt_old);
    CHECK(litenpu_binding_set_bo(&bt_old, (uint8_t)LITENPU_SPACE_ONCHIP, oc_old) == LITENPU_OK,
          "reset-alias bind old manual ONCHIP BO");
    CHECK(bt_old.onchip_generation != 0u &&
          bt_old.onchip_generation == oc_old->generation,
          "binding captures old ONCHIP generation");
    {
        uint32_t old_manual_gen = oc_old->generation;
        CHECK(litenpu_onchip_reset(dev, PROBE_CORE_ZERO) == LITENPU_OK,
              "public onchip_reset reclaims unpinned manual BO");
        CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
              "public onchip_reset restores availability");
        CHECK(oc_old->in_use == 0u && oc_old->generation == old_manual_gen,
              "public onchip_reset preserves generation");
        CHECK(litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_SMALL_BO_BYTES, &oc_new) ==
              LITENPU_OK && oc_new != NULL, "alloc manual new ONCHIP BO after reset");
        CHECK(oc_new == oc_old, "manual new ONCHIP BO reuses old metadata slot");
        CHECK(oc_new->in_use == 1u && oc_new->generation != old_manual_gen &&
              oc_new->generation != 0u, "manual reused ONCHIP BO has new generation");

        litenpu_submit_opts_init_default(&opts);
        opts.preferred_core = PROBE_CORE_ZERO;
        probe_make_nop_graph(&graph, &desc);
        memset(&fence, 0, sizeof(fence));
        rc = litenpu_submit_graph(dev, &graph, &bt_old, &opts, &fence);
        CHECK(rc == LITENPU_ERR_INVALID_ARG,
              "stale pre-reset ONCHIP binding rejected deterministically");
        CHECK(fence.job_id == 0ULL && oc_new->pin_count == 0u,
              "stale binding reject leaves fence zero/new BO unpinned");

        litenpu_binding_init(&bt_new);
        CHECK(litenpu_binding_set_bo(&bt_new, (uint8_t)LITENPU_SPACE_ONCHIP, oc_new) ==
              LITENPU_OK, "bind new manual ONCHIP BO");
        CHECK(bt_new.onchip_generation == oc_new->generation,
              "new binding captures new ONCHIP generation");
        memset(&fence, 0, sizeof(fence));
        rc = litenpu_submit_graph(dev, &graph, &bt_new, &opts, &fence);
        CHECK(rc == LITENPU_OK && fence.core_id == PROBE_CORE_ZERO,
              "new-generation ONCHIP binding accepted");
        CHECK(oc_new->pin_count == 1u, "new ONCHIP BO pinned in flight");
        CHECK(litenpu_wait(dev, fence, PROBE_WAIT_MS) == LITENPU_OK, "wait new binding job");
        CHECK(oc_new->pin_count == 0u, "new ONCHIP BO unpinned after completion");
        CHECK(litenpu_bo_free(dev, oc_new) == LITENPU_OK, "free new manual ONCHIP BO");
        oc_new = NULL;
        CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
              "manual ONCHIP availability restored");
    }

    /* Manually pinned ONCHIP BO is preserved across core reset until unpinned/freed. */
    CHECK(litenpu_onchip_alloc(dev, PROBE_CORE_ZERO, PROBE_SMALL_BO_BYTES, &oc_pin) ==
          LITENPU_OK && oc_pin != NULL, "reset-alias manual pinned BO alloc");
    CHECK(litenpu_bo_pin(dev, oc_pin) == LITENPU_OK, "reset-alias manual pin");
    CHECK(litenpu_soft_reset_core(dev, PROBE_CORE_ZERO) == LITENPU_OK,
          "soft reset with manual pinned ONCHIP BO");
    CHECK(oc_pin->in_use == 1u && oc_pin->pin_count == 1u,
          "manual pinned BO preserved across reset");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) ==
          PROBE_ONCHIP_BYTES - PROBE_SMALL_BO_BYTES,
          "manual pinned reservation not reclaimed");
    CHECK(litenpu_bo_unpin(dev, oc_pin) == LITENPU_OK, "reset-alias manual unpin");
    CHECK(litenpu_bo_free(dev, oc_pin) == LITENPU_OK, "reset-alias manual free");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "manual pinned BO free restores availability");

    litenpu_model_destroy(model);
    model = NULL;
    CHECK(probe_active_bo_count(dev) == 0u, "reset-alias all BOs freed");
    CHECK(litenpu_get_device_info(dev, &info_end) == LITENPU_OK, "reset-alias info end");
    CHECK(info_end.mem_free_bytes == info_base.mem_free_bytes,
          "reset-alias restores device memory");
    free(out_buf);
    free(in_bytes);
    free(exp_bytes);
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Case 6: Public context execution 0-ULP with cumulative ONCHIP workspaces + rollback. */
static int probe_case_reject_bad(const char *mixed_bad_path, const char *multi_bad_path)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_load_diag_t diag;
    uint32_t bo_before;
    int rc;

    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open reject_bad device");
    bo_before = probe_active_bo_count(dev);
    memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
    rc = probe_load_pkg_file(dev, mixed_bad_path, LITENPU_CORE_ANY, &model, &diag);
    CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && model == NULL,
          "mixed ONCHIP/RAW slot rejected deterministically");
    CHECK(diag.code == LITENPU_ERR_UNSUPPORTED_OP, "mixed bad slot diag code");
    CHECK(probe_active_bo_count(dev) == bo_before, "mixed bad slot no BO leak");
    memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
    rc = probe_load_pkg_file(dev, multi_bad_path, LITENPU_CORE_ANY, &model, &diag);
    CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && model == NULL,
          "multiple ONCHIP slots rejected deterministically");
    CHECK(diag.code == LITENPU_ERR_UNSUPPORTED_OP, "multi ONCHIP diag code");
    CHECK(probe_active_bo_count(dev) == bo_before, "multi ONCHIP no BO leak");
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

/* Case 6b: Runtime layout/slot policy negatives (wrong ONCHIP slot, slot-6 owner/pairing,
 * and multiple DDR ARENA slots) must reject deterministically. */
static int probe_case_reject_policy(
    const char *wrong_slot_path,
    const char *slot6_owner_path,
    const char *slot6_unpaired_path,
    const char *multi_ddr_path)
{
    const char *paths[4];
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_load_diag_t diag;
    uint32_t bo_before;
    int rc;
    uint32_t i;

    paths[0] = wrong_slot_path;
    paths[1] = slot6_owner_path;
    paths[2] = slot6_unpaired_path;
    paths[3] = multi_ddr_path;
    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open reject_policy device");
    bo_before = probe_active_bo_count(dev);
    for (i = 0u; i < 4u; ++i) {
        memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
        rc = probe_load_pkg_file(dev, paths[i], LITENPU_CORE_ANY, &model, &diag);
        CHECK(rc == LITENPU_ERR_UNSUPPORTED_OP && model == NULL,
              "invalid ONCHIP/slot policy rejected deterministically");
        CHECK(diag.code == LITENPU_ERR_UNSUPPORTED_OP,
              "invalid ONCHIP/slot policy diag code");
        CHECK(probe_active_bo_count(dev) == bo_before,
              "invalid ONCHIP/slot policy no BO leak");
    }
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

static int probe_case_execution(
    const char *pkg_path,
    const char *input_path,
    const char *expected_path,
    uint64_t req)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_context_t *ctx1 = NULL, *ctx2 = NULL, *ctx3 = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t in_view, out_view;
    litenpu_load_diag_t diag;
    litenpu_device_info_t info_base, info_fail, info_after;
    litenpu_device_stats_t st_before, st_after;
    litenpu_run_stats_t stats;
    uint8_t *in_bytes = NULL, *exp_bytes = NULL;
    size_t in_len = 0u, exp_len = 0u;
    uint8_t *out_buf = NULL;
    uint32_t bo_model, bo_before_fail, ws_bos, hw_segs;
    int rc;

    CHECK(probe_open_mock(&dev, PROBE_CORES_TWO, PROBE_ONCHIP_KB, NULL, 0u) == LITENPU_OK && dev != NULL,
          "open execution device");
    CHECK(litenpu_get_device_info(dev, &info_base) == LITENPU_OK, "exec info base");
    CHECK(probe_load_pkg_file(dev, pkg_path, PROBE_CORE_ONE, &model, NULL) == LITENPU_OK && model != NULL,
          "load execution model core1");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && rt->core_id == PROBE_CORE_ONE && rt->onchip_required_bytes == req,
          "exec model core1/onchip req");
    CHECK(rt->slot_count >= 5u &&
          litenpu_rt_model_get_slot(rt, 4u) != NULL &&
          litenpu_rt_model_get_slot(rt, 4u)->layout_onchip == 1u &&
          litenpu_rt_model_get_slot(rt, 4u)->space_id == (uint8_t)LITENPU_SPACE_ONCHIP,
          "exec model slot4 retained ONCHIP mapping");
    if (rt->slot_count >= 7u) {
        CHECK(litenpu_rt_model_get_slot(rt, 6u) != NULL &&
              litenpu_rt_model_get_slot(rt, 6u)->layout_onchip == 0u &&
              litenpu_rt_model_get_slot(rt, 6u)->space_id == (uint8_t)LITENPU_SPACE_ARENA,
              "exec mixed model slot6 DDR arena mapping");
    }
    bo_model = probe_active_bo_count(dev);
    CHECK(bo_model == 3u, "exec model BO count");
    in_bytes = probe_read_file(input_path, &in_len);
    exp_bytes = probe_read_file(expected_path, &exp_len);
    CHECK(in_bytes != NULL && exp_bytes != NULL && in_len > 0u && exp_len > 0u, "read exec fixtures");
    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK, "in info");
    CHECK(litenpu_model_get_output_info(model, 0u, &out_info) == LITENPU_OK, "out info");
    CHECK(in_info.byte_size == (uint32_t)in_len && out_info.byte_size == (uint32_t)exp_len,
          "fixture sizes match model IO");
    out_buf = (uint8_t *)malloc(exp_len);
    CHECK(out_buf != NULL, "alloc out buf");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = LITENPU_CORE_ANY;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx1) == LITENPU_OK && ctx1 != NULL,
          "create ctx1 CORE_ANY core1");
    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORE_ONE;
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx2) == LITENPU_OK && ctx2 != NULL,
          "create ctx2 explicit core1");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == 0ULL,
          "core1 onchip fully reserved by two contexts");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ZERO) == PROBE_ONCHIP_BYTES,
          "core0 onchip untouched");
    ws_bos = probe_ws_bo_count(rt);
    CHECK(ws_bos >= 3u, "model has at least three workspace BOs");
    hw_segs = probe_hw_segment_count(rt);
    CHECK(hw_segs >= 1u, "model has at least one HW segment");
    bo_before_fail = probe_active_bo_count(dev);
    CHECK(bo_before_fail == bo_model + 2u * ws_bos,
          "two contexts allocate two workspace BO sets");
    CHECK(litenpu_get_device_info(dev, &info_fail) == LITENPU_OK, "info before failed ctx3");

    litenpu_context_cfg_init_default(&ccfg);
    ccfg.preferred_core = PROBE_CORE_ONE;
    memset(&diag, PROBE_MEM_PATTERN, sizeof(diag));
    rc = litenpu_model_create_context_ex(model, &ccfg, &ctx3, &diag);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL && ctx3 == NULL, "ctx3 cumulative onchip admission fails");
    CHECK(probe_active_bo_count(dev) == bo_before_fail, "failed ctx3 rolls back BOs");
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == 0ULL,
          "failed ctx3 leaves onchip reservation unchanged");
    {
        litenpu_device_info_t info_after_fail;
        CHECK(litenpu_get_device_info(dev, &info_after_fail) == LITENPU_OK, "info after failed ctx3");
        CHECK(info_after_fail.mem_free_bytes == info_fail.mem_free_bytes,
              "failed ctx3 leaves device free unchanged");
    }

    /* Run both co-resident contexts on core1; both must be 0-ULP vs emulator golden. */
    probe_make_view(&in_view, &in_info, in_bytes);
    probe_make_view(&out_view, &out_info, out_buf);
    CHECK(litenpu_get_device_stats(dev, &st_before) == LITENPU_OK, "stats before exec");
    memset(out_buf, PROBE_MEM_PATTERN, exp_len);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run(ctx1, &in_view, 1u, &out_view, 1u, &stats);
    CHECK(rc == LITENPU_OK, "ctx1 run succeeds");
    CHECK(memcmp(out_buf, exp_bytes, exp_len) == 0, "ctx1 0-ULP output");
    memset(out_buf, PROBE_MEM_PATTERN, exp_len);
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run(ctx2, &in_view, 1u, &out_view, 1u, &stats);
    CHECK(rc == LITENPU_OK, "ctx2 run succeeds");
    CHECK(memcmp(out_buf, exp_bytes, exp_len) == 0, "ctx2 0-ULP output");
    CHECK(litenpu_get_device_stats(dev, &st_after) == LITENPU_OK, "stats after exec");
    CHECK(st_after.per_core_completed[PROBE_CORE_ONE] ==
          st_before.per_core_completed[PROBE_CORE_ONE] + 2u * hw_segs,
          "both contexts completed on affinity core1");

    litenpu_context_destroy(ctx1);
    ctx1 = NULL;
    litenpu_context_destroy(ctx2);
    ctx2 = NULL;
    CHECK(litenpu_onchip_avail_bytes(dev, PROBE_CORE_ONE) == PROBE_ONCHIP_BYTES,
          "context destroy reclaims core1 onchip");
    CHECK(probe_active_bo_count(dev) == bo_model, "context destroy frees workspace BOs");
    CHECK(litenpu_get_device_info(dev, &info_after) == LITENPU_OK, "exec info after destroy");
    {
        litenpu_device_info_t info_model_only;
        /* Reopen-free check: model residency is the only remaining device allocation delta. */
        litenpu_model_destroy(model);
        model = NULL;
        CHECK(probe_active_bo_count(dev) == 0u, "model destroy after exec frees BOs");
        CHECK(litenpu_get_device_info(dev, &info_model_only) == LITENPU_OK, "info final");
        CHECK(info_model_only.mem_free_bytes == info_base.mem_free_bytes,
              "exec case restores device memory");
    }
    free(out_buf);
    free(in_bytes);
    free(exp_bytes);
    litenpu_close(dev);
    return PROBE_RESULT_OK;
}

int main(int argc, char **argv)
{
    uint64_t req;
    int rc;

    if (argc != PROBE_EXPECTED_ARGC) {
        fprintf(stderr, "usage: %s <case> <pkg> <pkg_over> <input> <expected> <req>\n", argv[0]);
        return PROBE_RESULT_FAIL;
    }
    g_case = argv[PROBE_ARG_CASE];
    req = strtoull(argv[PROBE_ARG_REQ], NULL, 0);

    if (strcmp(g_case, "cumulative") == 0) {
        rc = probe_case_cumulative(argv[PROBE_ARG_PKG], req);
    } else if (strcmp(g_case, "affinity") == 0) {
        rc = probe_case_affinity(argv[PROBE_ARG_PKG], argv[PROBE_ARG_PKG_OVER], req);
    } else if (strcmp(g_case, "rollback") == 0) {
        rc = probe_case_rollback(argv[PROBE_ARG_PKG], req);
    } else if (strcmp(g_case, "scheduler") == 0) {
        rc = probe_case_scheduler(argv[PROBE_ARG_PKG], req);
    } else if (strcmp(g_case, "reset") == 0) {
        rc = probe_case_reset(argv[PROBE_ARG_PKG], req);
    } else if (strcmp(g_case, "reset_alias") == 0) {
        rc = probe_case_reset_alias(argv[PROBE_ARG_PKG], argv[PROBE_ARG_INPUT],
                                    argv[PROBE_ARG_EXPECTED], req);
    } else if (strcmp(g_case, "execution") == 0) {
        rc = probe_case_execution(argv[PROBE_ARG_PKG], argv[PROBE_ARG_INPUT],
                                  argv[PROBE_ARG_EXPECTED], req);
    } else if (strcmp(g_case, "reject_bad") == 0) {
        rc = probe_case_reject_bad(argv[PROBE_ARG_PKG], argv[PROBE_ARG_PKG_OVER]);
    } else if (strcmp(g_case, "reject_policy") == 0) {
        rc = probe_case_reject_policy(argv[PROBE_ARG_PKG], argv[PROBE_ARG_PKG_OVER],
                                      argv[PROBE_ARG_INPUT], argv[PROBE_ARG_EXPECTED]);
    } else {
        fprintf(stderr, "unknown case: %s\n", g_case);
        return PROBE_RESULT_FAIL;
    }
    if (rc == PROBE_RESULT_OK) {
        printf("PASS %s\n", g_case);
    }
    return rc;
}
"""


class TestOnchipReservation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _find_cc()
        cls.env = get_tool_env(include_vivado=False)
        cls.env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        cls.env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.fixtures = _write_fixtures()
        cls.probe_bin = _compile_probe(cls.cc, cls.env)

    def _run_case(self, case: str) -> str:
        proc = subprocess.run(
            [
                str(self.probe_bin),
                case,
                str(self.fixtures["pkg"]),
                str(self.fixtures["pkg_over"]),
                str(self.fixtures["input"]),
                str(self.fixtures["expected"]),
                str(self.fixtures["req"]),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"onchip probe case '{case}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"PASS {case}", proc.stdout)
        return proc.stdout

    def test_01_cumulative_reservation_mapping_and_destroy(self) -> None:
        self._run_case("cumulative")

    def test_02_affinity_selection_fallback_and_diagnostics(self) -> None:
        self._run_case("affinity")

    def test_03_partial_allocation_rollback(self) -> None:
        self._run_case("rollback")

    def test_04_scheduler_onchip_binding_accept_reject(self) -> None:
        self._run_case("scheduler")

    def test_05_core_reset_reclaim_and_pin_lifecycle(self) -> None:
        self._run_case("reset")

    def test_06_context_execution_0ulp_and_admission_rollback(self) -> None:
        self._run_case("execution")

    def test_07_reset_reclaim_stale_context_isolation(self) -> None:
        self._run_case("reset_alias")

    def _run_execution_fixture(
        self,
        pkg_key: str,
        in_key: str,
        exp_key: str,
        label: str,
        *,
        req: int | None = None,
    ) -> None:
        proc = subprocess.run(
            [
                str(self.probe_bin),
                "execution",
                str(self.fixtures[pkg_key]),
                str(self.fixtures["pkg_over"]),
                str(self.fixtures[in_key]),
                str(self.fixtures[exp_key]),
                str(self.fixtures["req"] if req is None else int(req)),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"{label} probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS execution", proc.stdout)

    def test_08_mixed_onchip_ddr_slot_execution_0ulp(self) -> None:
        self._run_execution_fixture(
            "mixed_pkg", "mixed_input", "mixed_expected", "mixed-slot",
        )

    def test_09_pure_onchip_cnn_alias_execution_0ulp(self) -> None:
        self._run_execution_fixture(
            "pure_pkg", "pure_input", "pure_expected", "pure-onchip CNN",
        )

    def test_09b_capacity_limited_mixed_onchip_ddr_execution_0ulp(self) -> None:
        self._run_execution_fixture(
            "cap_pkg", "cap_input", "cap_expected",
            "capacity-limited mixed ONCHIP/DDR",
        )

    def test_10_invalid_mixed_and_multi_onchip_slots_rejected(self) -> None:
        proc = subprocess.run(
            [
                str(self.probe_bin),
                "reject_bad",
                str(self.fixtures["mixed_bad_pkg"]),
                str(self.fixtures["multi_onchip_bad_pkg"]),
                str(self.fixtures["input"]),
                str(self.fixtures["expected"]),
                str(self.fixtures["req"]),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"reject_bad probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS reject_bad", proc.stdout)

    def test_11_invalid_onchip_slot_policy_and_slot6_owner_rejected(self) -> None:
        proc = subprocess.run(
            [
                str(self.probe_bin),
                "reject_policy",
                str(self.fixtures["wrong_slot_bad_pkg"]),
                str(self.fixtures["slot6_owner_bad_pkg"]),
                str(self.fixtures["slot6_unpaired_bad_pkg"]),
                str(self.fixtures["multi_ddr_bad_pkg"]),
                str(self.fixtures["req"]),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"reject_policy probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS reject_policy", proc.stdout)


if __name__ == "__main__":
    unittest.main()
