#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 WP-SCHEMA Python/C schema-loader-validator parity tests.

Covers:
  * v4/v5/unknown ABI rejected deterministically with `LITENPU_ERR_BAD_ABI`
    before payload parsing in Python and C loader;
  * `TILED_BLOCKED` layout accepted per the frozen contract (including packed
    non-dense strides) while span/offset/flags/reserved structural safety holds;
    `ONCHIP` with explicit spans accepted and zero-span `ONCHIP` rejected;
  * reserved/undefined flags zero on package/plan headers, buffers, tensors,
    spans, and quant descriptors in both Python schema and C loader/validator;
  * RT1 tensor quant/dtype hardening parity (NONE fields, symmetric zp, GROUP
    dtype, float quant, channel/ref bounds);
  * non-COMPUTE_HW steps own no templates/GEMM payload, step template ranges are
    disjoint, template opcodes are closed, and OP_SET_BASE space_id <= 6;
  * compiler-emitted real v6 packages for `resnet18`, `mobilenetv3_small`,
    `bert_base`, `vit_b16`, `yolov8n_w4`, and `micro_gemm_odd_m1` validate and
    load/bind/patch through the strict C99 loader probe;
  * `vit_b16` step 7 (`const_load_7`) emits `COMPUTE_HW` with 100 templates
    (6400 bytes) and no CPU template fallback;
  * compiler-emitted `ONCHIP` tensor descriptors load through the C loader for
    pure all-ONCHIP models and mixed-root proxies (single ONCHIP slot 4 plus
    optional DDR arena sibling slot 6, still without any mixed ONCHIP/non-ONCHIP
    buffer slot).
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
import types
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    AddrSpaceID,
    DescOpcode,
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    pack_addr_space_cfg,
)
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from test.test_plan_loader import (  # noqa: E402
    _build_qdq_gemm_onnx,
    _compile_probe,
    _expected_model_resident_bytes,
    _expected_patch,
    _expected_workspace_bytes,
    _plan_with_tensor,
    _r1_bindings,
)

_REQUIRED_MODELS = (
    "resnet18",
    "mobilenetv3_small",
    "bert_base",
    "vit_b16",
    "yolov8n_w4",
)
_ALL_MODELS = _REQUIRED_MODELS + ("micro_gemm_odd_m1",)
_BUILD_DIR = get_build_dir("refactor", "P4", "SCHEMA")
_TEMPLATE_BYTES = int(ps.LP_HW_TILE_DESC_BYTES)


def _load_proxy_specs() -> dict[str, tuple[object, HWFeature]]:
    """Load model-matrix/harness proxy builders and return `{name: (proto, features)}`."""
    saved: dict[str, object] = {}
    added: list[str] = []

    def remember(name: str) -> None:
        if name in sys.modules:
            saved[name] = sys.modules[name]
        else:
            added.append(name)

    def install(name: str, mod: types.ModuleType) -> types.ModuleType:
        remember(name)
        sys.modules[name] = mod
        return mod

    def stub_pkg(name: str, path: Path) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        return install(name, mod)

    def load_mod(name: str, rel: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / rel)
        if spec is None or spec.loader is None:
            raise AssertionError(f"cannot load module {name} from {rel}")
        mod = importlib.util.module_from_spec(spec)
        install(name, mod)
        spec.loader.exec_module(mod)
        return mod

    try:
        stub_pkg("litenpu.bench", _REPO_ROOT / "bench")
        stub_pkg("litenpu.bench.fixtures", _REPO_ROOT / "bench" / "fixtures")
        stub_pkg("litenpu.bench.fixtures.mnist", _REPO_ROOT / "bench" / "fixtures" / "mnist")
        te = types.ModuleType("litenpu.bench.fixtures.mnist.train_export")
        te.build_and_export_mnist_demo = lambda *a, **k: None  # type: ignore[attr-defined]
        install("litenpu.bench.fixtures.mnist.train_export", te)
        stub_pkg("test.harness", _REPO_ROOT / "test" / "harness")
        stub_pkg("test.model_matrix", _REPO_ROOT / "test" / "model_matrix")

        harness_models = load_mod("test.harness.models", "test/harness/models.py")
        load_mod("test.model_matrix.builders", "test/model_matrix/builders.py")
        catalog_mod = load_mod("test.model_matrix.catalog", "test/model_matrix/catalog.py")
        matrix = catalog_mod.get_matrix_catalog()
        harness_catalog = harness_models.get_model_catalog()
        out: dict[str, tuple[object, HWFeature]] = {}
        for name in _REQUIRED_MODELS:
            spec = matrix[name]
            out[name] = (spec.build_fn(), spec.features)
        m_spec = harness_catalog["micro_gemm_odd_m1"]
        out["micro_gemm_odd_m1"] = (m_spec.build_fn(None), m_spec.primary_features)
        return out
    finally:
        for name in added:
            sys.modules.pop(name, None)
        for name, mod in saved.items():
            sys.modules[name] = mod


def _mini_config(features: HWFeature, *, onchip_arena_bytes: int = 0) -> HardwareConfig:
    return HardwareConfig(
        features=features,
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        onchip_arena_bytes=int(onchip_arena_bytes),
    )


def _pack_bindings(bindings) -> bytes:
    out = bytearray()
    for valid, space_id, base64, window in bindings:
        out += struct.pack(
            "<BBHIQQ",
            int(valid) & 0xFF,
            int(space_id) & 0xFF,
            0,
            0,
            int(base64) & 0xFFFFFFFFFFFFFFFF,
            int(window) & 0xFFFFFFFFFFFFFFFF,
        )
    return bytes(out)


class _LoaderProbeMixin:
    probe: Path

    def _run_probe(
        self,
        pkg: bytes,
        *,
        expected_geometry=None,
        available_features: int = 0,
        expect_load_rc: int = 0,
        admission=None,
        bindings=None,
        expect_apply_rc: int = 0,
        expected_patch: bytes | None = None,
    ) -> dict[str, str]:
        geom_present = 1 if expected_geometry is not None else 0
        admission_check = 1 if admission is not None else 0
        if admission is None:
            mem_total = mem_free = onchip = 0
            expect_admission_rc = 0
        else:
            mem_total, mem_free, onchip, expect_admission_rc = admission
        binding_list = list(bindings or ())
        apply_check = 1 if (bindings is not None or expected_patch is not None) else 0
        expected_patch_present = 1 if expected_patch is not None else 0
        expected_patch_len = len(expected_patch) if expected_patch is not None else 0
        header = struct.pack(
            "<12I3Q",
            len(pkg),
            geom_present,
            int(available_features) & 0xFFFFFFFF,
            int(expect_load_rc) & 0xFFFFFFFF,
            admission_check,
            int(expect_admission_rc) & 0xFFFFFFFF,
            len(binding_list),
            apply_check,
            int(expect_apply_rc) & 0xFFFFFFFF,
            expected_patch_present,
            expected_patch_len,
            0,
            int(mem_total),
            int(mem_free),
            int(onchip),
        )
        payload = bytearray(header)
        payload += pkg
        if expected_geometry is not None:
            payload += expected_geometry.pack()
        payload += _pack_bindings(binding_list)
        if expected_patch is not None:
            payload += expected_patch
        proc = subprocess.run(
            [str(self.probe)],
            input=bytes(payload),
            capture_output=True,
            timeout=120,
            check=False,
        )
        out_text = proc.stdout.decode("utf-8", "replace")
        err_text = proc.stderr.decode("utf-8", "replace")
        self.assertEqual(proc.returncode, 0, f"probe failed:\n{out_text}\n{err_text}")
        lines = [line for line in out_text.splitlines() if "=" in line]
        fields = dict(line.split("=", 1) for line in lines)
        self.assertEqual(fields.get("result"), "PASS", out_text)
        self.assertEqual(int(fields["load_rc"]), int(expect_load_rc), out_text)
        self.assertEqual(int(fields["diag_code"]), int(expect_load_rc), out_text)
        return fields

    @staticmethod
    def _views(fields: dict[str, str]) -> tuple[int, ...]:
        return tuple(int(x) for x in fields["views"].split(","))


class TestSchemaLoaderParity(_LoaderProbeMixin, unittest.TestCase):
    """Python schema vs C loader/validator parity on synthetic/negative plans."""

    probe: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = _compile_probe()
        model = _build_qdq_gemm_onnx()
        cls.hw_cfg = HardwareConfig(features=HWFeature.CORE_BASE)
        cls.r1 = pb.compile_onnx_to_v6_package(model, hw_config=cls.hw_cfg)
        cls.r1_parsed = cls.r1.parsed
        cls.r1_pkg = cls.r1.pkg_bytes

    def _assert_rejected_both(self, plan, code: int, *, pkg: bytes | None = None,
                              check_validate_plan: bool = True) -> dict[str, str]:
        if pkg is None:
            pkg = ps.build_v6_package(plan)
        if check_validate_plan:
            with self.assertRaises(ps.PlanValidationError) as cm:
                ps.validate_plan(plan)
            self.assertEqual(cm.exception.code, int(code), str(cm.exception))
        with self.assertRaises(ps.PlanValidationError) as cm2:
            ps.parse_v6_package(pkg)
        self.assertEqual(cm2.exception.code, int(code), str(cm2.exception))
        fields = self._run_probe(
            pkg,
            expected_geometry=self.r1.hw_geometry,
            expect_load_rc=int(code),
        )
        self.assertEqual(int(fields["load_rc"]), int(code))
        return fields

    # ABI / Header / Reserved Flags -------------------------------------------------------------

    def test_01_abi_versions_rejected_bad_abi_python_and_c(self) -> None:
        magic = int(ps.LP_PKG_V6_MAGIC)
        for abi in (0, 4, 5, 99, 0xFFFFFFFF):
            with self.subTest(abi=abi):
                minimal = struct.pack("<II", magic, abi)
                with self.assertRaises(ps.PlanValidationError) as cm:
                    ps.parse_v6_package(minimal)
                self.assertEqual(cm.exception.code, int(ps.LP_ERR_BAD_ABI))
                self._run_probe(minimal, expect_load_rc=int(ps.LP_ERR_BAD_ABI))

                full_bad_abi = bytearray(self.r1_pkg)
                struct.pack_into(
                    "<I", full_bad_abi, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), abi
                )
                full_bad_abi[-1] ^= 0xFF
                with self.assertRaises(ps.PlanValidationError) as cm2:
                    ps.parse_v6_package(bytes(full_bad_abi))
                self.assertEqual(cm2.exception.code, int(ps.LP_ERR_BAD_ABI))
                self._run_probe(bytes(full_bad_abi), expect_load_rc=int(ps.LP_ERR_BAD_ABI))

    def test_02_header_plan_buffer_tensor_span_quant_flags_zero_parity(self) -> None:
        # Package header flags -> BAD_PACKAGE.
        pkg_hdr_flags = ps.build_v6_package(self.r1_parsed.plan, flags=1)
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(pkg_hdr_flags)
        self.assertEqual(cm.exception.code, int(ps.LP_ERR_BAD_PACKAGE))
        self._run_probe(pkg_hdr_flags, expect_load_rc=int(ps.LP_ERR_BAD_PACKAGE))

        # Plan header flags -> BAD_PLAN.
        plan_hdr_flags = replace(self.r1_parsed.plan, flags=1)
        pkg_plan_flags = ps.build_v6_package(plan_hdr_flags)
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.validate_plan(
                plan_hdr_flags,
                plan_header=replace(self.r1_parsed.plan_header, flags=1),
            )
        self.assertEqual(cm.exception.code, int(ps.LP_ERR_BAD_PLAN))
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(pkg_plan_flags)
        self.assertEqual(cm.exception.code, int(ps.LP_ERR_BAD_PLAN))
        self._run_probe(pkg_plan_flags, expect_load_rc=int(ps.LP_ERR_BAD_PLAN))

        # Buffer flags -> BAD_PLAN.
        buffers = list(self.r1_parsed.buffers)
        buffers[0] = replace(buffers[0], flags=1)
        self._assert_rejected_both(
            replace(self.r1_parsed.plan, buffers=tuple(buffers)),
            int(ps.LP_ERR_BAD_PLAN),
        )
        # Tensor flags -> BAD_PLAN.
        self._assert_rejected_both(
            _plan_with_tensor(self.r1_parsed, 0, flags=1),
            int(ps.LP_ERR_BAD_PLAN),
        )
        # Span flags / reserved -> BAD_PLAN.
        span0 = self.r1_parsed.tensors[0].spans[0]
        self._assert_rejected_both(
            _plan_with_tensor(self.r1_parsed, 0, spans=(replace(span0, flags=1),)),
            int(ps.LP_ERR_BAD_PLAN),
        )
        self._assert_rejected_both(
            _plan_with_tensor(self.r1_parsed, 0, spans=(replace(span0, reserved=1),)),
            int(ps.LP_ERR_BAD_PLAN),
        )
        # Quant flags -> BAD_PLAN.
        self._assert_rejected_both(
            _plan_with_tensor(self.r1_parsed, 0, quant={"flags": 1}),
            int(ps.LP_ERR_BAD_PLAN),
        )

    # Layout Parity ----------------------------------------------------------------------------

    def test_03_tiled_blocked_and_onchip_acceptance_and_structural_safety(self) -> None:
        # TILED_BLOCKED accepted with packed non-dense strides.
        tiled_plan = _plan_with_tensor(
            self.r1_parsed,
            0,
            layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
            elem_strides=(7, 3, 0, 0, 0, 0),
            byte_strides=(9, 2, 0, 0, 0, 0),
            row_stride_bytes=5,
        )
        ps.validate_plan(tiled_plan)
        pkg = ps.build_v6_package(tiled_plan)
        parsed = ps.parse_v6_package(
            pkg,
            expected_hw_geometry=self.r1.hw_geometry,
            feature_mask=int(self.hw_cfg.feature_mask),
        )
        self.assertEqual(int(parsed.tensors[0].layout_kind), int(ps.LayoutKind.TILED_BLOCKED))
        fields = self._run_probe(
            pkg,
            expected_geometry=self.r1.hw_geometry,
            available_features=int(self.hw_cfg.feature_mask),
            admission=(1 << 30, 1 << 30, 1 << 20, 0),
            expect_load_rc=0,
        )
        self.assertEqual(fields["load_rc"], "0")

        # TILED_BLOCKED still requires structural span/offset/flags safety.
        span0 = self.r1_parsed.tensors[0].spans[0]
        for label, changes in (
            ("span_flags", {"spans": (replace(span0, flags=1),)}),
            ("span_reserved", {"spans": (replace(span0, reserved=1),)}),
            ("span_oob", {"spans": (replace(span0, byte_len=0xFFFF),)}),
            ("offset_oob", {"offset_bytes": 0xFFFF}),
        ):
            with self.subTest(tiled_blocked=label):
                self._assert_rejected_both(
                    _plan_with_tensor(
                        self.r1_parsed,
                        0,
                        layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
                        **changes,
                    ),
                    int(ps.LP_ERR_BAD_PLAN),
                )

        # ONCHIP with explicit span accepted; zero-span ONCHIP rejected.
        onchip_plan = _plan_with_tensor(
            self.r1_parsed, 0, layout_kind=int(ps.LayoutKind.ONCHIP)
        )
        ps.validate_plan(onchip_plan)
        onchip_pkg = ps.build_v6_package(onchip_plan)
        ps.parse_v6_package(onchip_pkg)
        self._run_probe(onchip_pkg, expected_geometry=self.r1.hw_geometry, expect_load_rc=0)
        self._assert_rejected_both(
            _plan_with_tensor(
                self.r1_parsed,
                0,
                layout_kind=int(ps.LayoutKind.ONCHIP),
                spans=(),
                span_count=0,
            ),
            int(ps.LP_ERR_BAD_PLAN),
        )

    # Quant / Dtype Hardening Parity -----------------------------------------------------------

    def test_04_tensor_quant_dtype_hardening_parity(self) -> None:
        none_idx = next(
            i for i, t in enumerate(self.r1_parsed.tensors)
            if int(t.quant.mode) == int(ps.QuantMode.NONE)
        )
        sym_idx = next(
            i for i, t in enumerate(self.r1_parsed.tensors)
            if int(t.quant.mode) in (
                int(ps.QuantMode.PER_TENSOR_SYM), int(ps.QuantMode.PER_CHANNEL_SYM)
            )
        )
        per_ch_idx = next(
            i for i, t in enumerate(self.r1_parsed.tensors)
            if int(t.quant.mode) == int(ps.QuantMode.PER_CHANNEL_SYM)
        )
        per_ch = self.r1_parsed.tensors[per_ch_idx]
        constants_len = len(self.r1_parsed.constants)
        cases = (
            ("none_fields", none_idx, {"scale_count": 1}, {}),
            ("none_zero_point", none_idx, {"zero_point": 1}, {}),
            ("sym_nonzero_zp", sym_idx, {"zero_point": 1}, {}),
            ("group_wrong_dtype", 0, {
                "mode": int(ps.QuantMode.GROUP_SYM),
                "group_size": 16,
                "scale_count": 1,
            }, {}),
            ("float_quant", 0, {
                "mode": int(ps.QuantMode.PER_TENSOR_AFFINE),
                "zero_point": 0,
            }, {"dtype": int(DType.FP32)}),
            ("per_channel_overflow", per_ch_idx, {
                "scale_count": int(per_ch.dims[0]) + 1,
            }, {}),
            ("zp_ref_overflow", per_ch_idx, {
                "zp_ref": constants_len - 1,
            }, {}),
        )
        for label, tensor_idx, quant_changes, tensor_changes in cases:
            with self.subTest(case=label):
                self._assert_rejected_both(
                    _plan_with_tensor(
                        self.r1_parsed,
                        tensor_idx,
                        quant=quant_changes,
                        **tensor_changes,
                    ),
                    int(ps.LP_ERR_BAD_PLAN),
                )

    # Step / Template Parity -------------------------------------------------------------------

    def test_05_step_template_ownership_ranges_opcode_and_space_parity(self) -> None:
        hw_inactive = ps.Step(
            kind=int(ps.StepKind.COMPUTE_HW),
            engine_id=int(ps.EngineId.TILE),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(ps.PayloadKind.NONE),
            source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
            name_ref=int(ps.NAME_REF_NONE),
            template_offset=0,
            template_size=64,
        )
        sync_with_template = ps.Step(
            kind=int(ps.StepKind.SYNC_RANGE),
            engine_id=int(ps.EngineId.SYNC),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(ps.PayloadKind.NONE),
            source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
            name_ref=int(ps.NAME_REF_NONE),
            template_offset=0,
            template_size=64,
        )
        self._assert_rejected_both(
            ps.Plan(steps=(sync_with_template,), templates=b"\x00" * 64),
            int(ps.LP_ERR_BAD_PLAN),
        )

        # Non-COMPUTE_HW step must not carry GEMM payload.
        gemm_payload_step = ps.Step(
            kind=int(ps.StepKind.COMPUTE_CPU),
            engine_id=int(ps.EngineId.CPU),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(ps.PayloadKind.GEMM),
            source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
            name_ref=int(ps.NAME_REF_NONE),
            payload_offset=0,
            payload_size=int(ps.LP_COMPUTE_PAYLOAD_BYTES),
        )
        self._assert_rejected_both(
            ps.Plan(steps=(gemm_payload_step,), constants=ps.ComputePayload().pack()),
            int(ps.LP_ERR_BAD_PLAN),
        )

        # Overlapping step template ranges.
        self._assert_rejected_both(
            ps.Plan(steps=(hw_inactive, hw_inactive), templates=b"\x00" * 64),
            int(ps.LP_ERR_BAD_PLAN),
        )

        # Unknown template opcode.
        bad_words = [0] * 16
        bad_words[15] = 0xF << int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)
        fields = self._assert_rejected_both(
            ps.Plan(
                steps=(hw_inactive,),
                templates=struct.pack("<16I", *bad_words),
            ),
            int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(int(fields["diag_tile"]), 0)
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_TEMPLATES))

        # OP_SET_BASE space_id=7 rejected by both Python and C loader.
        sb7_words = [0] * 16
        sb7_words[15] = int(pack_addr_space_cfg(
            op_space_id=7,
            desc_opcode=int(DescOpcode.OP_SET_BASE),
        ))
        self._assert_rejected_both(
            ps.Plan(
                steps=(hw_inactive,),
                templates=struct.pack("<16I", *sb7_words),
            ),
            int(ps.LP_ERR_BAD_PACKAGE),
        )

        # Positive OP_SET_BASE spaces 0..6 remain accepted by Python schema.
        for space_id in range(7):
            with self.subTest(op_set_base_space=space_id):
                words = [0] * 16
                words[15] = int(pack_addr_space_cfg(
                    op_space_id=space_id,
                    desc_opcode=int(DescOpcode.OP_SET_BASE),
                ))
                plan_pos = ps.Plan(
                    steps=(hw_inactive,),
                    templates=struct.pack("<16I", *words),
                )
                ps.validate_plan(plan_pos)
                self._run_probe(
                    ps.build_v6_package(plan_pos),
                    expected_geometry=self.r1.hw_geometry,
                    expect_load_rc=0,
                )


class TestRealModelLoaderParity(_LoaderProbeMixin, unittest.TestCase):
    """Compiler-emitted real v6 model package compile/validate/C-loader parity."""

    probe: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = _compile_probe()
        cls._BUILD_DIR = _BUILD_DIR
        cls._BUILD_DIR.mkdir(parents=True, exist_ok=True)
        specs = _load_proxy_specs()
        cls.proxies = {name: proto for name, (proto, _feature) in specs.items()}
        cls.configs: dict[str, HardwareConfig] = {}
        cls.results: dict[str, pb.V6CompileResult] = {}
        for name in _ALL_MODELS:
            proto, features = specs[name]
            cfg = _mini_config(features)
            if name == "vit_b16":
                res = pb.build_v6_package_from_onnx(proto, hw_config=cfg)
            else:
                res = pb.compile_onnx_to_v6_package(proto, hw_config=cfg)
            cls.configs[name] = cfg
            cls.results[name] = res
            (_BUILD_DIR / f"real_{name}.v6.pkg").write_bytes(res.pkg_bytes)

    def test_01_template_limit_and_vit_b16_step7_no_fallback(self) -> None:
        self.assertEqual(int(ps.LP_MAX_TEMPLATE_BYTES), 65536)
        self.assertEqual(int(ps.LP_MAX_TEMPLATE_BYTES) % _TEMPLATE_BYTES, 0)
        vit = self.results["vit_b16"]
        parsed = vit.parsed
        self.assertEqual(vit.metadata["template_fallback_steps"], [])
        # Identity reshape views fold away, so locate the payload step by frozen layer name.
        vit_const_idx = next(
            i for i, s in enumerate(vit.metadata["steps"])
            if s["name"] == "const_load_7"
        )
        step7 = parsed.steps[vit_const_idx]
        self.assertEqual(vit.metadata["steps"][vit_const_idx]["name"], "const_load_7")
        self.assertEqual(int(step7.kind), int(ps.StepKind.COMPUTE_HW))
        self.assertEqual(int(step7.engine_id), int(ps.EngineId.TILE))
        self.assertEqual(int(step7.payload_kind), int(ps.PayloadKind.GEMM))
        self.assertEqual(int(step7.template_offset) % _TEMPLATE_BYTES, 0)
        self.assertEqual(int(step7.template_size), 100 * _TEMPLATE_BYTES)
        self.assertEqual(int(step7.tile_loop.tile_count), 100)
        self.assertEqual(int(step7.tile_loop.pipe_depth), 0)
        self.assertEqual(int(step7.template_size // _TEMPLATE_BYTES), 100)
        # Alias wrapper produces byte-identical package determinism.
        via_alias = pb.build_v6_package_from_onnx(
            self.proxies["vit_b16"], hw_config=self.configs["vit_b16"]
        )
        self.assertEqual(via_alias.pkg_bytes, vit.pkg_bytes)
        # All six models have no CPU template fallback.
        for name in _ALL_MODELS:
            res = self.results[name]
            with self.subTest(model=name):
                self.assertEqual(res.metadata["template_fallback_steps"], [])
                parsed_m = res.parsed
                layout_kinds = {int(t.layout_kind) for t in parsed_m.tensors}
                self.assertTrue(layout_kinds <= {int(k) for k in ps.LayoutKind})
                for idx, step in enumerate(parsed_m.steps):
                    if int(step.kind) == int(ps.StepKind.COMPUTE_HW):
                        self.assertGreater(int(step.template_size), 0, f"step {idx}")
                        self.assertEqual(int(step.template_size) % _TEMPLATE_BYTES, 0)
                        self.assertEqual(
                            int(step.template_size // _TEMPLATE_BYTES),
                            int(step.tile_loop.tile_count),
                        )
                    else:
                        self.assertEqual(int(step.template_size), 0)
                        self.assertEqual(int(step.template_offset), 0)
                self.assertEqual(
                    int(parsed_m.plan_header.tile_count_total),
                    int(parsed_m.plan_header.template_count),
                )
        required_layouts = {
            int(t.layout_kind)
            for name in _REQUIRED_MODELS
            for t in self.results[name].parsed.tensors
        }
        self.assertIn(int(ps.LayoutKind.RAW), required_layouts)
        self.assertIn(int(ps.LayoutKind.PADDED_ROW), required_layouts)

    def test_02_real_models_validate_and_c_loader_load_bind_apply(self) -> None:
        bindings = _r1_bindings()
        for name in _ALL_MODELS:
            with self.subTest(model=name):
                cfg = self.configs[name]
                res = self.results[name]
                parsed = res.parsed
                reparsed = ps.parse_v6_package(
                    res.pkg_bytes,
                    expected_hw_geometry=res.hw_geometry,
                    feature_mask=int(cfg.feature_mask),
                )
                self.assertEqual(reparsed.plan_header, parsed.plan_header)
                expected_patch = _expected_patch(parsed, bindings)
                py_patch = ps.apply_relocations(
                    parsed.templates,
                    parsed.relocs,
                    [b[3] for b in bindings],
                    steps=parsed.steps,
                    templates=parsed.templates,
                )
                self.assertEqual(py_patch, expected_patch)
                fields = self._run_probe(
                    res.pkg_bytes,
                    expected_geometry=res.hw_geometry,
                    available_features=int(cfg.feature_mask),
                    admission=(1 << 30, 1 << 30, 1 << 20, 0),
                    bindings=bindings,
                    expect_apply_rc=0,
                    expected_patch=expected_patch,
                )
                views = self._views(fields)
                ph = parsed.plan_header
                self.assertEqual(views[0], len(res.pkg_bytes))
                self.assertEqual(views[1], int(ps.LP_PKG_V6_ABI_VERSION))
                self.assertEqual(views[3], int(ph.tensor_count))
                self.assertEqual(views[4], int(ph.step_count))
                self.assertEqual(views[5], int(ph.buffer_count))
                self.assertEqual(views[6], int(ph.waits_count))
                self.assertEqual(views[7], int(ph.access_count))
                self.assertEqual(views[8], int(ph.stage_count))
                self.assertEqual(views[9], len(parsed.templates))
                self.assertEqual(views[10], len(parsed.relocs))
                self.assertEqual(views[11], len(parsed.sections[ps.SECTION_ID_NAMES]))
                self.assertEqual(views[12], len(parsed.constants))
                self.assertEqual(views[13], _expected_model_resident_bytes(parsed))
                self.assertEqual(views[14], _expected_workspace_bytes(parsed))
                self.assertEqual(views[15], int(ph.total_onchip_bytes))
                self.assertEqual(fields["load_rc"], "0")
                self.assertEqual(fields["apply_rc"], "0")
                self.assertEqual(int(ph.constant_bytes), len(parsed.constants))
                # LCP2 constants header remains valid and record_count == step_count.
                hdr = pp.unpack_constants_header(parsed.constants)
                self.assertEqual(parsed.constants[:4], b"LCP2")
                self.assertEqual(int(hdr.record_count), len(parsed.steps))

    def test_03_compiler_emitted_onchip_layout_loads_c_loader(self) -> None:
        # Compile the inline micro model and all required proxies with a non-zero
        # on-chip arena budget.  Pure all-ONCHIP models emit an exclusive 6-slot
        # ONCHIP layout; mixed-root proxies emit the pure-HW ONCHIP subset in slot 4
        # plus the DDR arena sibling slot 6 (no slot may mix ONCHIP and non-ONCHIP
        # layouts and at most one slot may be ONCHIP).
        compiled = [("micro_inline", _build_qdq_gemm_onnx(), HWFeature.CORE_BASE)]
        for name in _ALL_MODELS:
            compiled.append((
                name,
                self.proxies[name],
                HWFeature(int(self.configs[name].feature_mask)),
            ))
        pure_onchip_models = {"micro_inline", "micro_gemm_odd_m1"}
        for name, proto, features in compiled:
            with self.subTest(model=name):
                cfg = _mini_config(features, onchip_arena_bytes=1024)
                res = pb.compile_onnx_to_v6_package(proto, hw_config=cfg)
                parsed = res.parsed
                layouts = [int(t.layout_kind) for t in parsed.tensors]
                has_onchip = int(ps.LayoutKind.ONCHIP) in layouts
                total_onchip_bytes = int(parsed.plan_header.total_onchip_bytes)

                # Compiler/runtime invariant: no slot mixes ONCHIP and non-ONCHIP
                # tensor layouts and at most one slot may carry ONCHIP tensors.
                slot_has_onchip: set[int] = set()
                slot_has_non_onchip: set[int] = set()
                onchip_tensor_slots: set[int] = set()
                for tensor in parsed.tensors:
                    is_onchip = int(tensor.layout_kind) == int(ps.LayoutKind.ONCHIP)
                    for span in tensor.spans:
                        slot = int(span.buffer_slot)
                        if is_onchip:
                            slot_has_onchip.add(slot)
                            onchip_tensor_slots.add(slot)
                        else:
                            slot_has_non_onchip.add(slot)
                self.assertEqual(
                    slot_has_onchip & slot_has_non_onchip,
                    set(),
                    "buffer slot mixes ONCHIP and non-ONCHIP tensor layouts",
                )
                self.assertLessEqual(
                    len(slot_has_onchip),
                    1,
                    f"multiple ONCHIP buffer slots: {sorted(slot_has_onchip)}",
                )

                if has_onchip:
                    self.assertGreater(total_onchip_bytes, 0)
                    self.assertEqual(len(slot_has_onchip), 1)
                    self.assertEqual(onchip_tensor_slots, slot_has_onchip)
                    self.assertEqual(slot_has_onchip, {4})
                    arena_slots = {
                        int(b.slot)
                        for b in parsed.buffers
                        if int(b.owner_class) == int(ps.BufferOwner.ARENA)
                    }
                    if len(arena_slots) == 1:
                        self.assertEqual(arena_slots, slot_has_onchip)
                    else:
                        self.assertEqual(arena_slots, {4, 6})
                        self.assertEqual(slot_has_onchip, {4})
                else:
                    self.assertEqual(total_onchip_bytes, 0)
                    self.assertEqual(slot_has_onchip, set())
                    self.assertEqual(onchip_tensor_slots, set())

                if name in pure_onchip_models:
                    self.assertTrue(has_onchip, f"{name} must retain ONCHIP layout")
                    self.assertGreater(total_onchip_bytes, 0)
                elif name in _REQUIRED_MODELS:
                    # Mixed-root proxies restore partial pure-HW ONCHIP placement.
                    self.assertTrue(has_onchip, f"{name} must emit ONCHIP layout")
                    self.assertGreater(total_onchip_bytes, 0)

                ps.parse_v6_package(
                    res.pkg_bytes,
                    expected_hw_geometry=res.hw_geometry,
                    feature_mask=int(cfg.feature_mask),
                )
                fields = self._run_probe(
                    res.pkg_bytes,
                    expected_geometry=res.hw_geometry,
                    available_features=int(cfg.feature_mask),
                    admission=(1 << 30, 1 << 30, 1 << 20, 0),
                    expect_load_rc=0,
                )
                self.assertEqual(fields["load_rc"], "0")
                views = self._views(fields)
                self.assertEqual(views[15], total_onchip_bytes)


if __name__ == "__main__":
    unittest.main()
