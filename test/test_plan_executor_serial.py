#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 minimal loader + real-HWTileDesc C mock CommandRing 0-ULP gate.

Scope note (Phase 4 vs Phase 5 split):
  This module currently owns ONLY the Phase 4 minimal loader/binding + C mock
  backend default `CommandRing v2` (`CMDQ_WPTR` -> `mock_step_cmdq` ->
  `litenpu_mock_exec_tile_desc`) execution proof through
  `test/c_fixtures/v6_mock_ring_probe.c`: validated v6 package load, LCP2
  constants/span slab population, `lp_binding_apply_relocs` width32/width64
  patching, declared-order CommandRing submission, 0-ULP comparison against the
  independent clean-room v6 numpy oracle (`compiler.emulator.GoldenTileEmulator`),
  address-independent base maps, all-zero weights, `OP_SET_BASE` binding mode,
  and loader/binder/mock fault negatives.

  Phase 5 extends `test_plan_executor_serial.py` with the production serial
  executor/context/scheduler/waits tests (declared-order execution through the
  public runtime, `engine_id` classification-only checks, `waits_on` static
  validation/cleared-waits rejection, conflict closure, ABI v3 `pipe_depth>0`
  rejection, etc.). No production executor is implemented or stubbed here, and
  no test in this file is skipped.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    HWFeature,
    HardwareConfig,
    get_build_dir,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BUILD_DIR = get_build_dir("refactor", "P4", "RT2")
_PROBE_SRC = _REPO_ROOT / "test" / "c_fixtures" / "v6_mock_ring_probe.c"
_LOADER_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"
_VALIDATOR_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_plan_validator.c"
_BACKEND_MOCK_SRC = _REPO_ROOT / "driver" / "backends" / "backend_mock.c"
_MOCK_TILE_SRC = _REPO_ROOT / "driver" / "backends" / "mock_tile_exec.c"
_INTERNAL_INC = _REPO_ROOT / "driver" / "include" / "internal"
_COMMON_INC = _REPO_ROOT / "driver" / "common"
_BACKENDS_INC = _REPO_ROOT / "driver" / "backends"

_PROBE_BIN: Path | None = None

# Status/CommandRing bits mirrored from `driver/include/internal/litenpu_hw_regs.h`.
_STATUS_DMA_ERR = 1 << 2
_STATUS_CFG_ERR = 1 << 3
_STATUS_DONE = 1 << 1
_STATUS_ERR_MASK = _STATUS_DMA_ERR | _STATUS_CFG_ERR | (1 << 4)
_CMDQ_STATUS_BUSY = 1 << 0
_CMDQ_STATUS_IDLE = 1 << 1
_CMDQ_STATUS_ERR = 1 << 2
_CMDQ_STATUS_DMA_ERR = 1 << 3
_CMDQ_STATUS_CFG_ERR = 1 << 4
_IRQ_FENCE_DONE = 1 << 0
_IRQ_ERR_HALT = 1 << 1


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc")
        if not gcc:
            raise AssertionError("host gcc is required for v6_mock_ring_probe (no silent skip)")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def compile_v6_mock_ring_probe() -> Path:
    """Compile the host C mock-ring probe with strict C99 flags and mock backend."""
    global _PROBE_BIN
    if _PROBE_BIN is not None and _PROBE_BIN.exists():
        return _PROBE_BIN
    cc = _find_cc()
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    common_flags = ["-Wall", "-Wextra", "-Werror", "-O1"]
    strict_c99 = [*common_flags, "-std=c99"]
    gnu_backend = [
        *common_flags,
        "-std=gnu99",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
    ]
    jobs = (
        (
            _PROBE_SRC,
            _BUILD_DIR / "v6_mock_ring_probe.o",
            [*strict_c99, "-I", str(_INTERNAL_INC), "-I", str(_COMMON_INC)],
        ),
        (
            _LOADER_SRC,
            _BUILD_DIR / "litenpu_plan_loader.o",
            [*strict_c99, "-I", str(_INTERNAL_INC)],
        ),
        (
            _VALIDATOR_SRC,
            _BUILD_DIR / "litenpu_plan_validator.o",
            [*strict_c99, "-I", str(_INTERNAL_INC)],
        ),
        (
            _BACKEND_MOCK_SRC,
            _BUILD_DIR / "backend_mock.o",
            [
                *gnu_backend,
                "-I", str(_INTERNAL_INC),
                "-I", str(_COMMON_INC),
                "-I", str(_BACKENDS_INC),
            ],
        ),
        (
            _MOCK_TILE_SRC,
            _BUILD_DIR / "mock_tile_exec.o",
            [
                *gnu_backend,
                "-I", str(_INTERNAL_INC),
                "-I", str(_COMMON_INC),
                "-I", str(_BACKENDS_INC),
            ],
        ),
    )
    objs: list[Path] = []
    for src, obj, flags in jobs:
        proc = subprocess.run(
            [*cc, *flags, "-c", str(src), "-o", str(obj)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"strict compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            )
        objs.append(obj)
    probe_bin = _BUILD_DIR / "v6_mock_ring_probe"
    link = [*cc, *[str(o) for o in objs], "-pthread", "-lm", "-o", str(probe_bin)]
    proc = subprocess.run(link, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"probe link failed:\n{proc.stdout}{proc.stderr}")
    _PROBE_BIN = probe_bin
    return probe_bin


def run_v6_mock_ring_probe(
    probe: Path,
    pkg_bytes: bytes,
    *,
    geom_fields: tuple[int, ...] | list[int] | None,
    features: int = 0,
    input_bytes: bytes | None = None,
    expected_bytes: bytes | None = None,
    emit_output: bool = False,
    expect_load_rc: int = 0,
    expect_bind_rc: int = 0,
    expect_ring_ok: int = 1,
    expect_ring_err_mask: int = 0,
    expect_err_idx: int | None = None,
    extra_args: tuple[str, ...] | list[str] = (),
) -> tuple[dict[str, str], bytes | None]:
    """Run the host C probe and return (parsed key=value fields, emitted bytes)."""
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    emitted: bytes | None = None
    with tempfile.TemporaryDirectory(prefix="case_", dir=str(_BUILD_DIR)) as td:
        work = Path(td)
        pkg_path = work / "pkg.bin"
        pkg_path.write_bytes(pkg_bytes)
        cmd = [
            str(probe),
            "--pkg", str(pkg_path),
            "--features", str(int(features)),
            "--expect-load-rc", str(int(expect_load_rc)),
            "--expect-bind-rc", str(int(expect_bind_rc)),
            "--expect-ring-ok", str(int(expect_ring_ok)),
        ]
        if geom_fields is not None:
            if len(geom_fields) != 7:
                raise AssertionError("geom_fields must have 7 values")
            cmd += ["--geom", ",".join(str(int(x)) for x in geom_fields)]
        if input_bytes is not None:
            in_path = work / "input.bin"
            in_path.write_bytes(input_bytes)
            cmd += ["--input", str(in_path)]
        if expected_bytes is not None:
            exp_path = work / "expected.bin"
            exp_path.write_bytes(expected_bytes)
            cmd += ["--expected", str(exp_path)]
        if emit_output:
            out_path = work / "output.bin"
            cmd += ["--emit-output", str(out_path)]
        if expect_ring_err_mask:
            cmd += ["--expect-ring-err-mask", str(int(expect_ring_err_mask))]
        if expect_err_idx is not None:
            cmd += ["--expect-err-idx", str(int(expect_err_idx))]
        cmd += [str(x) for x in extra_args]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                "v6_mock_ring_probe failed "
                f"(rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        fields: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                fields[key] = value
        if fields.get("result") != "PASS":
            raise AssertionError(f"probe result not PASS:\n{proc.stdout}\n{proc.stderr}")
        if emit_output:
            out_path = work / "output.bin"
            if not out_path.exists():
                raise AssertionError("probe did not emit output file")
            emitted = out_path.read_bytes()
    return fields, emitted


def build_micro_gemm_onnx() -> onnx.ModelProto:
    """Deterministic inline 2-layer INT8 QDQ GEMM model matching micro_gemm_odd_m1."""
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
        "param_gemm_m1_k24_n12",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 24])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 12])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    return model


def geom_fields_from_hw_geometry(geom: object) -> list[int]:
    return [
        int(getattr(geom, "tile_m")),
        int(getattr(geom, "tile_n")),
        int(getattr(geom, "tile_k")),
        int(getattr(geom, "simd_k")),
        int(getattr(geom, "lanes_n")),
        int(getattr(geom, "dma_bus_width")),
        int(getattr(geom, "onchip_arena_bytes")),
    ]


def plan_single_span(parsed: ps.ParsedPackage, slot: int) -> tuple[int, int]:
    spans = {
        (int(s.byte_offset), int(s.byte_len))
        for t in parsed.tensors
        for s in t.spans
        if int(s.buffer_slot) == int(slot)
    }
    if len(spans) != 1:
        raise AssertionError(
            f"expected exactly one unique span in buffer slot {slot}, got {sorted(spans)}"
        )
    return next(iter(spans))


def oracle_output_bytes(
    pkg_bytes: bytes,
    hw_config: HardwareConfig,
    input_bytes: bytes,
) -> bytes:
    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_config)
    q_in = np.frombuffer(input_bytes, dtype=np.int8).copy()
    out = np.asarray(emu.run(q_in), dtype=np.int8)
    return out.view(np.uint8).reshape(-1).tobytes()


class TestPlanExecutorSerialV6CMockRing(unittest.TestCase):
    """Phase 4 minimal loader/binding/C-mock-CommandRing 0-ULP gate (not Phase 5 executor)."""

    probe: Path
    cfg: HardwareConfig
    base_result: pb.V6CompileResult
    opsb_result: pb.V6CompileResult
    zero_result: pb.V6CompileResult
    base_input: bytes
    base_expected: bytes
    opsb_expected: bytes
    zero_expected: bytes

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = compile_v6_mock_ring_probe()
        cls.cfg = HardwareConfig(features=HWFeature.CORE_BASE)
        model = build_micro_gemm_onnx()
        cls.base_result = pb.compile_onnx_to_v6_package(model, hw_config=cls.cfg)
        cls.opsb_result = pb.compile_onnx_to_v6_package(
            model, hw_config=cls.cfg, binding_mode="op_set_base"
        )
        # All-zero weight tensor package: zero the CONSTANTS weights region of the
        # compiled package (runtime must not inspect/ugly-reject user zero weights).
        hdr = pp.unpack_constants_header(cls.base_result.parsed.constants)
        consts = bytearray(cls.base_result.parsed.constants)
        consts[hdr.weights_offset:hdr.weights_offset + hdr.weights_size] = (
            b"\x00" * hdr.weights_size
        )
        zero_pkg = ps.build_v6_package(cls.base_result.parsed.plan, constants=bytes(consts))
        zero_parsed = ps.parse_v6_package(zero_pkg)
        cls.zero_result = pb.V6CompileResult(
            pkg_bytes=zero_pkg,
            plan=zero_parsed.plan,
            parsed=zero_parsed,
            hw_config=cls.base_result.hw_config,
            hw_geometry=cls.base_result.hw_geometry,
            stats=cls.base_result.stats,
            metadata=cls.base_result.metadata,
            graph_ir=cls.base_result.graph_ir,
            lowered=cls.base_result.lowered,
            normalized_layout=cls.base_result.normalized_layout,
        )
        base_in_span = plan_single_span(cls.base_result.parsed, 0)
        rng = np.random.default_rng(20261216)
        cls.base_input = (
            rng.integers(-128, 128, size=base_in_span[1]).astype(np.int8).tobytes()
        )
        cls.base_expected = oracle_output_bytes(
            cls.base_result.pkg_bytes, cls.cfg, cls.base_input
        )
        opsb_expected = oracle_output_bytes(
            cls.opsb_result.pkg_bytes, cls.cfg, cls.base_input
        )
        cls.opsb_expected = opsb_expected
        zero_expected = oracle_output_bytes(
            cls.zero_result.pkg_bytes, cls.cfg, cls.base_input
        )
        cls.zero_expected = zero_expected
        # Sanity: all steps are active COMPUTE_HW templates for the probe.
        for result in (cls.base_result, cls.opsb_result, cls.zero_result):
            for step in result.parsed.steps:
                assert int(step.kind) == int(ps.StepKind.COMPUTE_HW)
                assert int(step.template_size) > 0
                assert int(step.template_size) % 64 == 0
        assert len(cls.base_expected) == 12
        assert len(cls.opsb_expected) == 12
        assert len(cls.zero_expected) == 12

    def _geom(self, result: pb.V6CompileResult | None = None) -> list[int]:
        res = self.base_result if result is None else result
        return geom_fields_from_hw_geometry(res.hw_geometry)

    def _run_base(self, **kwargs):
        kwargs.setdefault("geom_fields", self._geom())
        kwargs.setdefault("features", int(self.cfg.feature_mask))
        if kwargs.get("expect_load_rc", 0) == 0 and kwargs.get("input_bytes") is None:
            kwargs["input_bytes"] = self.base_input
        if (
            kwargs.get("expect_load_rc", 0) == 0
            and kwargs.get("expect_bind_rc", 0) == 0
            and kwargs.get("expect_ring_ok", 1) == 1
            and kwargs.get("expected_bytes") is None
            and not kwargs.get("emit_output", False)
        ):
            kwargs["expected_bytes"] = self.base_expected
        return run_v6_mock_ring_probe(self.probe, self.base_result.pkg_bytes, **kwargs)

    # Positive Execution / Address Independence ------------------------------------------------

    def test_01_loader_binding_default_commandring_0ulp(self) -> None:
        parsed = self.base_result.parsed
        self.assertEqual(len(parsed.steps), 2)
        self.assertEqual(len(parsed.relocs), 12)
        self.assertEqual(len(parsed.templates), 192)
        fields, emitted = self._run_base()
        self.assertIsNone(emitted)
        self.assertEqual(fields["load_rc"], "0")
        self.assertEqual(fields["bind_rc"], "0")
        self.assertEqual(fields["ring_ok"], "1")
        self.assertEqual(fields["binding_mode"], "base_reg")
        self.assertEqual(fields["base_reg_prog"], "host_base_reg")
        self.assertEqual(fields["templates"], "3")
        self.assertEqual(fields["templates_bytes"], "192")
        self.assertEqual(fields["relocs"], "12")
        self.assertEqual(fields["relocs_w32"], "12")
        self.assertEqual(fields["relocs_w64"], "0")
        self.assertEqual(fields["steps"], "2")
        self.assertEqual(fields["op_set_base"], "0")
        self.assertEqual(fields["tile_templates"], "3")
        self.assertEqual(fields["desc_count"], "3")
        self.assertEqual(fields["cmdq_rptr"], "3")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_completed_seq"], "0")
        self.assertEqual(fields["cmdq_err_idx"], "0")
        self.assertEqual(int(fields["cmdq_status"], 0) & (_CMDQ_STATUS_ERR | _CMDQ_STATUS_CFG_ERR | _CMDQ_STATUS_DMA_ERR), 0)
        self.assertNotEqual(int(fields["status"], 0) & _STATUS_DONE, 0)
        self.assertEqual(fields["checked_bytes"], "12")
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["mismatch_count"], "0")
        self.assertEqual(fields["first_mismatch"], str(0xFFFFFFFF))
        self.assertEqual(fields["output_hex"], self.base_expected.hex())
        self.assertEqual(fields["result"], "PASS")

    def test_02_two_bo_base_maps_and_shared_window_address_independent(self) -> None:
        runs = (
            ("map0_per_slot", ["--base-map", "0"]),
            ("map1_high_per_slot", ["--base-map", "1"]),
            ("map0_shared_window", ["--base-map", "0", "--shared-window"]),
            ("map1_high_shared_window", ["--base-map", "1", "--shared-window"]),
        )
        results: dict[str, dict[str, str]] = {}
        for label, extra in runs:
            with self.subTest(case=label):
                fields, _emitted = self._run_base(extra_args=extra)
                results[label] = fields
                self.assertEqual(fields["result"], "PASS")
                self.assertEqual(fields["ring_ok"], "1")
                self.assertEqual(fields["expected_match"], "1")
                self.assertEqual(fields["checked_bytes"], "12")
                self.assertEqual(fields["mismatch_count"], "0")
                self.assertEqual(fields["output_hex"], self.base_expected.hex())
                self.assertEqual(fields["cmdq_rptr"], "3")
                self.assertEqual(fields["cmdq_wptr"], "3")

        map0 = results["map0_per_slot"]
        map1 = results["map1_high_per_slot"]
        shared = results["map0_shared_window"]
        shared_high = results["map1_high_shared_window"]
        self.assertNotEqual(map0["bo_dev_addrs"], map1["bo_dev_addrs"])
        self.assertTrue(map1["bo_dev_addrs"].startswith("0x200000000"))
        self.assertTrue(map0["bo_dev_addrs"].startswith("0x10000000"))
        self.assertEqual(map0["window_offsets"], "0x0,0x0,0x0,0x0,0x0,0x0")
        self.assertEqual(map1["window_offsets"], "0x0,0x0,0x0,0x0,0x0,0x0")
        # Shared window derives nonzero slot window offsets within one BO slab.
        self.assertNotEqual(shared["window_offsets"], "0x0,0x0,0x0,0x0,0x0,0x0")
        self.assertEqual(shared["window_offsets"], shared_high["window_offsets"])
        self.assertNotEqual(shared["bo_dev_addrs"], shared_high["bo_dev_addrs"])
        # BASE_REG mode carries bases in CSR shadow, so patched templates differ only
        # when window offsets differ (shared window), not per-slot base maps.
        self.assertEqual(map0["patched_fnv64"], map1["patched_fnv64"])
        self.assertNotEqual(map0["patched_fnv64"], shared["patched_fnv64"])

    def test_03_all_zero_weights_positive_0ulp(self) -> None:
        parsed = self.zero_result.parsed
        regions = pp.split_constants_regions(parsed.constants)
        self.assertTrue(all(b == 0 for b in regions["weights"]))
        self.assertIn(b"\x00" * len(regions["weights"]), parsed.constants)
        # Bias/epilogue path remains active and nonzero.
        self.assertTrue(any(self.zero_expected))
        self.assertNotEqual(self.zero_expected, b"\x00" * len(self.zero_expected))
        fields, _emitted = run_v6_mock_ring_probe(
            self.probe,
            self.zero_result.pkg_bytes,
            geom_fields=self._geom(self.zero_result),
            features=int(self.cfg.feature_mask),
            input_bytes=self.base_input,
            expected_bytes=self.zero_expected,
        )
        self.assertEqual(fields["load_rc"], "0")
        self.assertEqual(fields["bind_rc"], "0")
        self.assertEqual(fields["ring_ok"], "1")
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["checked_bytes"], "12")
        self.assertEqual(fields["output_hex"], self.zero_expected.hex())
        self.assertEqual(fields["result"], "PASS")

    def test_04_op_set_base_width64_templates_through_commandring_0ulp(self) -> None:
        parsed = self.opsb_result.parsed
        self.assertEqual(len(parsed.templates) // 64, 11)
        self.assertEqual(len(parsed.relocs), 20)
        self.assertEqual(sum(1 for r in parsed.relocs if int(r.width) == 64), 8)
        self.assertEqual(sum(1 for r in parsed.relocs if int(r.width) == 32), 12)
        runs = (
            ("map0_per_slot", ["--base-map", "0"]),
            ("map1_high_shared_window", ["--base-map", "1", "--shared-window"]),
        )
        results: dict[str, dict[str, str]] = {}
        for label, extra in runs:
            with self.subTest(case=label):
                fields, _emitted = run_v6_mock_ring_probe(
                    self.probe,
                    self.opsb_result.pkg_bytes,
                    geom_fields=self._geom(self.opsb_result),
                    features=int(self.cfg.feature_mask),
                    input_bytes=self.base_input,
                    expected_bytes=self.opsb_expected,
                    extra_args=extra,
                )
                results[label] = fields
                self.assertEqual(fields["result"], "PASS")
                self.assertEqual(fields["binding_mode"], "op_set_base")
                self.assertEqual(fields["base_reg_prog"], "poisoned_op_set_base")
                self.assertEqual(fields["templates"], "11")
                self.assertEqual(fields["op_set_base"], "8")
                self.assertEqual(fields["relocs"], "20")
                self.assertEqual(fields["relocs_w64"], "8")
                self.assertEqual(fields["relocs_w32"], "12")
                self.assertEqual(fields["desc_count"], "11")
                self.assertEqual(fields["cmdq_rptr"], "11")
                self.assertEqual(fields["cmdq_wptr"], "11")
                self.assertEqual(fields["ring_ok"], "1")
                self.assertEqual(fields["expected_match"], "1")
                self.assertEqual(fields["checked_bytes"], "12")
                self.assertEqual(fields["output_hex"], self.opsb_expected.hex())
        # Width64 OP_SET_BASE bases live in the patched templates, so templates differ.
        self.assertNotEqual(
            results["map0_per_slot"]["patched_fnv64"],
            results["map1_high_shared_window"]["patched_fnv64"],
        )
        self.assertNotEqual(
            results["map0_per_slot"]["bo_dev_addrs"],
            results["map1_high_shared_window"]["bo_dev_addrs"],
        )
        self.assertNotEqual(
            results["map1_high_shared_window"]["window_offsets"],
            "0x0,0x0,0x0,0x0,0x0,0x0",
        )

    def test_05_completed_sequence_fence_last_0ulp(self) -> None:
        # `--fence-last` sets IRQ_FENCE in the last mock ring-slab descriptor copy
        # so the CommandRing advances CMDQ_COMPLETED_SEQ; template math is unchanged.
        fields, _emitted = self._run_base(extra_args=["--fence-last"])
        self.assertEqual(fields["result"], "PASS")
        self.assertEqual(fields["ring_ok"], "1")
        self.assertEqual(fields["desc_count"], "3")
        self.assertEqual(fields["cmdq_rptr"], "3")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_completed_seq"], "1")
        self.assertEqual(fields["expected_completed_seq"], "1")
        self.assertNotEqual(int(fields["irq_status"], 0) & _IRQ_FENCE_DONE, 0)
        self.assertEqual(fields["expected_match"], "1")
        self.assertEqual(fields["checked_bytes"], "12")

    # Negative Loader / Binder / Mock Fault Halts ---------------------------------------------

    def test_06_negative_loader_geometry_features_and_abi_rejections(self) -> None:
        # Geometry field mismatch (tile_m) rejected before mock/ring.
        bad_geom = self._geom()
        bad_geom[0] = 8
        fields, _ = self._run_base(
            geom_fields=bad_geom,
            input_bytes=None,
            expected_bytes=None,
            expect_load_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
        )
        self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))
        self.assertEqual(fields["diag_code"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))
        self.assertNotIn("ring_ok", fields)

        # On-chip geometry field mismatch rejected by loader geometry compare.
        bad_geom = self._geom()
        bad_geom[6] = 65536
        fields, _ = self._run_base(
            geom_fields=bad_geom,
            input_bytes=None,
            expected_bytes=None,
            expect_load_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
        )
        self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))

        # Required-features mismatch: mutate header required_features (outside
        # payload CRC range) to require TRANSFORMER while target has 0 bits.
        feat_pkg = bytearray(self.base_result.pkg_bytes)
        struct.pack_into(
            "<I", feat_pkg, int(ps.LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES),
            0x4,
        )
        fields, _ = run_v6_mock_ring_probe(
            self.probe,
            bytes(feat_pkg),
            geom_fields=self._geom(),
            features=0,
            expect_load_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
        )
        self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))
        self.assertEqual(fields["diag_code"], str(int(ps.LP_ERR_HW_CAPS_MISMATCH)))
        self.assertEqual(int(fields["diag_expected"]), 0x4)
        self.assertEqual(int(fields["diag_actual"]), 0)
        self.assertNotIn("ring_ok", fields)

        # ABI v4/v5/unknown rejected deterministically with BAD_ABI before payload parsing.
        magic = int(ps.LP_PKG_V6_MAGIC)
        for abi in (0, 4, 5, 7, 99):
            with self.subTest(abi=abi):
                full = bytearray(self.base_result.pkg_bytes)
                struct.pack_into("<I", full, 4, abi)
                fields, _ = run_v6_mock_ring_probe(
                    self.probe,
                    bytes(full),
                    geom_fields=None,
                    features=0,
                    expect_load_rc=int(ps.LP_ERR_BAD_ABI),
                )
                self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_BAD_ABI)))
                self.assertEqual(fields["diag_code"], str(int(ps.LP_ERR_BAD_ABI)))
                minimal = struct.pack("<II", magic, abi)
                fields, _ = run_v6_mock_ring_probe(
                    self.probe,
                    minimal,
                    geom_fields=None,
                    features=0,
                    expect_load_rc=int(ps.LP_ERR_BAD_ABI),
                )
                self.assertEqual(fields["load_rc"], str(int(ps.LP_ERR_BAD_ABI)))

    def test_07_negative_binding_reloc_overflow_and_mock_fault_cfg_err_halt(self) -> None:
        bad_pkg = int(ps.LP_ERR_BAD_PACKAGE)
        # Missing binding/base for weights slot 1.
        fields, _ = self._run_base(
            input_bytes=None,
            expected_bytes=None,
            expect_bind_rc=bad_pkg,
            extra_args=["--drop-binding", "1"],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_diag_code"], str(bad_pkg))
        self.assertEqual(fields["bind_templates_unchanged"], "1")
        self.assertEqual(fields["patched_fnv64"], fields["templates_fnv64"])
        self.assertNotIn("ring_ok", fields)

        # Binding space mismatch: input slot 0 bound to OUTPUT space (4).
        fields, _ = self._run_base(
            input_bytes=None,
            expected_bytes=None,
            expect_bind_rc=bad_pkg,
            extra_args=["--space-override", "0:4"],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_diag_code"], str(bad_pkg))
        self.assertEqual(fields["bind_diag_section"], str(int(ps.SECTION_ID_RELOCS)))
        self.assertEqual(int(fields["bind_diag_expected"]), 3)
        self.assertEqual(int(fields["bind_diag_actual"]), 4)
        self.assertEqual(fields["bind_templates_unchanged"], "1")

        # Width32 reloc overflow via window_offset > 32-bit.
        fields, _ = self._run_base(
            input_bytes=None,
            expected_bytes=None,
            expect_bind_rc=bad_pkg,
            extra_args=["--window-offset", "0x100000000"],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_templates_unchanged"], "1")

        # Width64 OP_SET_BASE BASE_PLUS_OFFSET overflow via near-max 64-bit base.
        opsb_parsed = self.opsb_result.parsed
        relocs = list(opsb_parsed.plan.relocs)
        w64_idx = next(i for i, r in enumerate(relocs) if int(r.width) == 64)
        relocs[w64_idx] = replace(
            relocs[w64_idx],
            kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
            bo_byte_offset=0x1000,
        )
        overflow_pkg = ps.build_v6_package(
            replace(opsb_parsed.plan, relocs=tuple(relocs))
        )
        overflow_slot = int(relocs[w64_idx].bo_slot)
        fields, _ = run_v6_mock_ring_probe(
            self.probe,
            overflow_pkg,
            geom_fields=self._geom(self.opsb_result),
            features=int(self.cfg.feature_mask),
            expect_bind_rc=bad_pkg,
            extra_args=[
                "--slot-base",
                f"{overflow_slot}:0xFFFFFFFFFFFFFF00",
            ],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_templates_unchanged"], "1")

        # Width64 OP_SET_BASE space mismatch through binder.
        sb_slot = int(opsb_parsed.relocs[w64_idx].bo_slot)
        fields, _ = run_v6_mock_ring_probe(
            self.probe,
            self.opsb_result.pkg_bytes,
            geom_fields=self._geom(self.opsb_result),
            features=int(self.cfg.feature_mask),
            expect_bind_rc=bad_pkg,
            extra_args=["--space-override", f"{sb_slot}:4"],
        )
        self.assertEqual(fields["bind_rc"], str(bad_pkg))
        self.assertEqual(fields["bind_diag_expected"], "3")
        self.assertEqual(fields["bind_diag_actual"], "4")
        self.assertEqual(fields["bind_templates_unchanged"], "1")

        # Native CommandRing cfg_err (unknown descriptor opcode) halts and reports error.
        fields, _ = self._run_base(
            expected_bytes=None,
            expect_ring_ok=0,
            expect_ring_err_mask=_STATUS_CFG_ERR,
            expect_err_idx=1,
            extra_args=["--corrupt-opcode", "1"],
        )
        self.assertEqual(fields["ring_ok"], "0")
        self.assertEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_ERR, _CMDQ_STATUS_ERR)
        self.assertNotEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_CFG_ERR, 0)
        self.assertEqual(int(fields["cmdq_status"], 0) & (_CMDQ_STATUS_IDLE | _CMDQ_STATUS_BUSY), 0)
        self.assertNotEqual(int(fields["status"], 0) & _STATUS_ERR_MASK, 0)
        self.assertEqual(int(fields["status"], 0) & _STATUS_CFG_ERR, _STATUS_CFG_ERR)
        self.assertEqual(fields["cmdq_rptr"], "1")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_err_idx"], "1")
        self.assertEqual(fields["cmdq_completed_seq"], "0")
        self.assertNotEqual(int(fields["irq_status"], 0) & _IRQ_ERR_HALT, 0)
        self.assertEqual(fields["expected_match"], "-1")

        # CommandRing config error (ring order below MIN_RING_ORDER) latches cfg_err.
        fields, _ = self._run_base(
            expected_bytes=None,
            expect_ring_ok=0,
            expect_ring_err_mask=_STATUS_CFG_ERR,
            expect_err_idx=0,
            extra_args=["--ring-order", "4"],
        )
        self.assertEqual(fields["ring_ok"], "0")
        self.assertNotEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_CFG_ERR, 0)
        self.assertEqual(fields["cmdq_rptr"], "0")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_err_idx"], "0")

        # Mock fault injection (DMA_ERR before descriptor 0) halts with no output writes.
        fields, emitted = self._run_base(
            expected_bytes=None,
            emit_output=True,
            expect_ring_ok=0,
            expect_ring_err_mask=_STATUS_DMA_ERR,
            expect_err_idx=0,
            extra_args=["--fault-inject", str(_STATUS_DMA_ERR), "--fault-after", "0"],
        )
        self.assertEqual(fields["ring_ok"], "0")
        self.assertNotEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_ERR, 0)
        self.assertNotEqual(int(fields["cmdq_status"], 0) & _CMDQ_STATUS_DMA_ERR, 0)
        self.assertEqual(int(fields["cmdq_status"], 0) & (_CMDQ_STATUS_IDLE | _CMDQ_STATUS_BUSY), 0)
        self.assertEqual(fields["cmdq_rptr"], "0")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_err_idx"], "0")
        self.assertEqual(int(fields["status"], 0) & _STATUS_DMA_ERR, _STATUS_DMA_ERR)
        self.assertNotEqual(int(fields["irq_status"], 0) & _IRQ_ERR_HALT, 0)
        self.assertEqual(emitted, b"\x00" * 12)

        # Mid-ring injected fault after descriptor 1 halts before completion.
        fields, _ = self._run_base(
            expected_bytes=None,
            expect_ring_ok=0,
            expect_ring_err_mask=_STATUS_DMA_ERR,
            expect_err_idx=1,
            extra_args=["--fault-inject", str(_STATUS_DMA_ERR), "--fault-after", "1"],
        )
        self.assertEqual(fields["ring_ok"], "0")
        self.assertEqual(fields["cmdq_rptr"], "1")
        self.assertEqual(fields["cmdq_wptr"], "3")
        self.assertEqual(fields["cmdq_err_idx"], "1")
        self.assertEqual(int(fields["cmdq_status"], 0) & (_CMDQ_STATUS_IDLE | _CMDQ_STATUS_BUSY), 0)


if __name__ == "__main__":
    unittest.main()
