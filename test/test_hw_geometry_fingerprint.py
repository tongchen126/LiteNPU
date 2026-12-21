#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A hardware geometry fingerprint and required-features tests.

Covers:
  * R1 package matching expected geometry via `expected_hw_geometry`/`hw_geometry`
    aliases, mappings, HardwareConfig, and field-override kwargs;
  * individual mismatch of each geometry field (TILE_M/N/K, SIMD_K, LANES_N,
    DMA_BUS_WIDTH, ONCHIP_ARENA_BYTES) with `HW_CAPS_MISMATCH` details;
  * stored geometry hash and reserved-field tamper (`BAD_PACKAGE`) via package
    parser, direct `validate_hw_geometry`, and C probe parity;
  * required feature bits missing on target (`HW_CAPS_MISMATCH`);
  * same-feature-mask but different TILE_M / SIMD_K plan-builder fixtures and
    schema-level geometry override negative cases;
  * Python/C parity of `lp_hw_geometry_validate` and hash computation via a
    tiny C probe.
"""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import unittest

from litenpu.common import HWFeature, HardwareConfig, get_build_dir
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_schema as ps
from test.harness.models import build_parametric_gemm_onnx
from test.harness.validator_sources import _validator_sources

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BUILD_DIR = get_build_dir("refactor", "P3A", "contract_tests_1")
_PROBE_SRC = _REPO_ROOT / "test" / "c_fixtures" / "plan_contract_probe.c"

_FIELD_ORDER: tuple[str, ...] = (
    "tile_m",
    "tile_n",
    "tile_k",
    "simd_k",
    "lanes_n",
    "dma_bus_width",
    "onchip_arena_bytes",
)

_MISMATCH_VALUES: dict[str, int] = {
    "tile_m": 32,
    "tile_n": 32,
    "tile_k": 32,
    "simd_k": 4,
    "lanes_n": 4,
    "dma_bus_width": 256,
    "onchip_arena_bytes": 4096,
}


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc")
        argv = [gcc] if gcc else []
    if argv and shutil.which(argv[0]) is None:
        return []
    return argv


def _compile_probe(binary_name: str) -> Path | None:
    cc = _find_cc()
    if not cc:
        return None
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out = _BUILD_DIR / binary_name
    cmd = [
        *cc,
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{_REPO_ROOT / 'driver' / 'include' / 'internal'}",
        str(_PROBE_SRC),
        *[str(src) for src in _validator_sources()],
        str(_REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
        "-o",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise AssertionError(
            "failed to compile plan_contract_probe.c:\n" + proc.stdout + proc.stderr
        )
    return out


def _fnv1a64_geometry(fields: dict[str, int]) -> int:
    data = struct.pack("<7I", *(int(fields[name]) for name in _FIELD_ORDER))
    h = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS)
    prime = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME)
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


class TestHwGeometryFingerprint(unittest.TestCase):
    """Hardware geometry fingerprint & feature capability contract tests."""

    @classmethod
    def setUpClass(cls) -> None:
        model = build_parametric_gemm_onnx(
            m_rows=1,
            k_cols=24,
            n_cols=12,
            hidden_dim=24,
            seed=102,
        )
        cls.hw_config = HardwareConfig(features=HWFeature.CORE_BASE)
        cls.result = pb.compile_onnx_to_v6_package(model, hw_config=cls.hw_config)
        cls.parsed = cls.result.parsed
        cls.pkg = cls.result.pkg_bytes
        cls.geom = cls.result.hw_geometry
        cls.variant_results: dict[str, tuple[HardwareConfig, object]] = {}
        for key, field_name, value in (
            ("tile_m_32", "tile_m", 32),
            ("simd_k_4", "simd_k", 4),
        ):
            cfg = HardwareConfig(features=HWFeature.CORE_BASE, **{field_name: value})
            cls.variant_results[key] = (
                cfg,
                pb.compile_onnx_to_v6_package(model, hw_config=cfg),
            )
        cls.probe = _compile_probe("plan_contract_probe_geometry")

    def _require_probe(self) -> Path:
        if self.probe is None:
            self.skipTest("no C compiler ($CC / gcc) available")
        return self.probe

    def _probe_geometry(self, actual: ps.HwGeometry, expected: ps.HwGeometry) -> tuple[int, int]:
        probe = self._require_probe()
        payload = actual.pack() + expected.pack()
        proc = subprocess.run(
            [str(probe), "hw_geom"],
            input=payload,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        text = proc.stdout.decode("ascii").strip()
        self.assertTrue(text.startswith("rc="), text)
        rc_part, hash_part = text.split()
        self.assertTrue(hash_part.startswith("hash="), text)
        return int(rc_part.split("=", 1)[1]), int(hash_part.split("=", 1)[1], 16)

    def _assert_hw_caps_error(
        self,
        call,
        *,
        field: str,
        expected_value: int,
        actual_value: int,
    ) -> ps.PlanValidationError:
        def invoke() -> ps.PlanValidationError:
            with self.assertRaises(ps.PlanValidationError) as cm:
                call()
            return cm.exception

        err = invoke()
        self.assertEqual(err.code, ps.LP_ERR_HW_CAPS_MISMATCH)
        self.assertEqual(err.code, -8)
        self.assertEqual(err.message.count(field.upper()), 1, err.message)
        self.assertIn(str(int(expected_value)), err.message)
        self.assertIn(str(int(actual_value)), err.message)
        self.assertEqual(
            err.details["mismatches"],
            {field: {"expected": int(expected_value), "actual": int(actual_value)}},
        )
        self.assertEqual(int(err.details["expected"][field]), int(expected_value))
        self.assertEqual(int(err.details["actual"][field]), int(actual_value))
        self.assertIn("hw_geometry mismatch", err.message)
        err2 = invoke()
        self.assertEqual(
            (err2.code, err2.message, err2.details),
            (err.code, err.message, err.details),
        )
        return err

    # Positive Geometry Validation --------------------------------------------------------------

    def test_r1_geometry_matching_forms_and_hash_algorithm(self) -> None:
        geom = self.geom
        self.assertEqual(int(geom.reserved), 0)
        self.assertEqual(
            geom.fields_dict(),
            {
                "tile_m": 16,
                "tile_n": 16,
                "tile_k": 16,
                "simd_k": 8,
                "lanes_n": 8,
                "dma_bus_width": 128,
                "onchip_arena_bytes": 0,
            },
        )
        self.assertEqual(int(geom.tile_m), int(self.hw_config.tile_m))
        self.assertEqual(int(geom.tile_n), int(self.hw_config.tile_n))
        self.assertEqual(int(geom.tile_k), int(self.hw_config.tile_k))
        self.assertEqual(int(geom.simd_k), int(self.hw_config.simd_k))
        self.assertEqual(int(geom.lanes_n), int(self.hw_config.lanes_n))
        self.assertEqual(int(geom.dma_bus_width), int(self.hw_config.dma_bus_width))
        self.assertEqual(int(geom.onchip_arena_bytes), int(self.hw_config.onchip_arena_bytes))
        self.assertEqual(int(geom.hash), _fnv1a64_geometry(geom.fields_dict()))
        self.assertEqual(int(geom.hash), int(geom.compute_hash()))
        self.assertEqual(int(geom.hash), int(geom.with_hash().hash))
        self.assertEqual(ps.HwGeometry.unpack(geom.pack()), geom)
        self.assertEqual(ps.hw_geometry_from_hw_config(self.hw_config), geom)
        self.assertEqual(
            ps.make_hw_geometry(**geom.fields_dict()),
            geom,
        )

        # parse_v6_package expected_hw_geometry / hw_geometry / mappings / HardwareConfig.
        parsed_a = ps.parse_v6_package(
            self.pkg,
            expected_hw_geometry=geom,
            feature_mask=int(HWFeature.CORE_BASE),
        )
        parsed_b = ps.parse_v6_package(
            self.pkg,
            hw_geometry=geom,
            available_features=int(HWFeature.CORE_BASE),
        )
        parsed_c = ps.parse_v6_package(
            self.pkg,
            expected_hw_geometry=geom.fields_dict(),
            feature_mask=0,
        )
        parsed_d = ps.parse_v6_package(
            self.pkg,
            expected_hw_geometry=HardwareConfig(features=HWFeature.CORE_BASE),
            feature_mask=0,
        )
        parsed_e = ps.parse_v6_package(
            self.pkg,
            expected_hw_geometry=self.result.hw_config,
            feature_mask=0,
        )
        for parsed in (parsed_a, parsed_b, parsed_c, parsed_d, parsed_e):
            self.assertEqual(parsed.hw_geometry, geom)
            self.assertEqual(int(parsed.required_features), 0)
            self.assertEqual(int(parsed.header.required_features), 0)

        self.assertEqual(ps.validate_hw_geometry(self.parsed, geom), geom)
        self.assertEqual(ps.validate_hw_geometry(self.parsed, hw_geometry=geom), geom)
        self.assertEqual(ps.validate_hw_geometry(self.parsed, **geom.fields_dict()), geom)
        self.assertEqual(ps.validate_hw_geometry(self.parsed.header, geom), geom)
        self.assertEqual(ps.validate_hw_geometry(self.parsed.header.hw_geometry, geom), geom)
        self.assertEqual(ps.validate_hw_geometry(geom, geom), geom)
        ps.validate_required_features(self.parsed, int(HWFeature.CORE_BASE))
        ps.validate_required_features(self.parsed.header, 0)

        with self.assertRaises(TypeError):
            ps.validate_hw_geometry(self.parsed, geom, hw_geometry=geom)
        with self.assertRaises(TypeError):
            ps.validate_hw_geometry(self.parsed, not_a_geometry_field=1)

    # Field-by-Field Mismatch -------------------------------------------------------------------

    def test_each_geometry_field_mismatch_field_by_field(self) -> None:
        geom = self.geom
        for field in _FIELD_ORDER:
            with self.subTest(field=field):
                actual_value = int(geom.fields_dict()[field])
                expected_value = int(_MISMATCH_VALUES[field])
                self.assertNotEqual(actual_value, expected_value)
                fields = geom.fields_dict()
                fields[field] = expected_value
                expected_geom = ps.make_hw_geometry(**fields)
                self.assertNotEqual(int(expected_geom.hash), int(geom.hash))
                self.assertEqual(int(expected_geom.fields_dict()[field]), expected_value)

                def parse_expected() -> None:
                    ps.parse_v6_package(self.pkg, expected_hw_geometry=expected_geom)

                err = self._assert_hw_caps_error(
                    parse_expected,
                    field=field,
                    expected_value=expected_value,
                    actual_value=actual_value,
                )
                self.assertEqual(
                    int(err.details["expected"][field]), expected_value
                )
                self.assertEqual(
                    int(err.details["actual"][field]), actual_value
                )
                for other in _FIELD_ORDER:
                    if other != field:
                        self.assertEqual(
                            int(err.details["expected"][other]),
                            int(geom.fields_dict()[other]),
                        )
                        self.assertEqual(
                            int(err.details["actual"][other]),
                            int(geom.fields_dict()[other]),
                        )

                self._assert_hw_caps_error(
                    lambda: ps.parse_v6_package(self.pkg, hw_geometry=expected_geom),
                    field=field,
                    expected_value=expected_value,
                    actual_value=actual_value,
                )
                self._assert_hw_caps_error(
                    lambda: ps.validate_hw_geometry(self.parsed, expected_geom),
                    field=field,
                    expected_value=expected_value,
                    actual_value=actual_value,
                )
                self._assert_hw_caps_error(
                    lambda: ps.validate_hw_geometry(self.parsed, hw_geometry=expected_geom),
                    field=field,
                    expected_value=expected_value,
                    actual_value=actual_value,
                )
                self._assert_hw_caps_error(
                    lambda: ps.validate_hw_geometry(self.parsed, **{field: expected_value}),
                    field=field,
                    expected_value=expected_value,
                    actual_value=actual_value,
                )
                self._assert_hw_caps_error(
                    lambda: ps.validate_hw_geometry(self.parsed.header, expected_geom),
                    field=field,
                    expected_value=expected_value,
                    actual_value=actual_value,
                )
                self._assert_hw_caps_error(
                    lambda: ps.validate_hw_geometry(self.parsed.header.hw_geometry, expected_geom),
                    field=field,
                    expected_value=expected_value,
                    actual_value=actual_value,
                )
                self._assert_hw_caps_error(
                    lambda: ps.parse_v6_package(
                        self.pkg, expected_hw_geometry=expected_geom.fields_dict()
                    ),
                    field=field,
                    expected_value=expected_value,
                    actual_value=actual_value,
                )

        # All fields mismatching simultaneously reports all seven mismatches.
        all_fields = {
            name: int(_MISMATCH_VALUES[name]) for name in _FIELD_ORDER
        }
        all_expected = ps.make_hw_geometry(**all_fields)
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.validate_hw_geometry(self.parsed, all_expected)
        err = cm.exception
        self.assertEqual(err.code, ps.LP_ERR_HW_CAPS_MISMATCH)
        self.assertEqual(set(err.details["mismatches"].keys()), set(_FIELD_ORDER))
        for field in _FIELD_ORDER:
            self.assertEqual(
                err.details["mismatches"][field],
                {
                    "expected": int(all_fields[field]),
                    "actual": int(self.geom.fields_dict()[field]),
                },
            )

        # Partial mapping/field override reports only the supplied mismatching field.
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.validate_hw_geometry(self.parsed, tile_m=int(_MISMATCH_VALUES["tile_m"]))
        self.assertEqual(
            set(cm.exception.details["mismatches"].keys()), {"tile_m"}
        )
        self.assertEqual(
            cm.exception.details["expected"],
            {"tile_m": int(_MISMATCH_VALUES["tile_m"])},
        )

    # Geometry Hash / Reserved Tamper -----------------------------------------------------------

    def test_geometry_hash_and_reserved_tamper_rejected_bad_package(self) -> None:
        geom = self.geom
        geom_off = int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY)
        hash_off = geom_off + int(ps.LP_HW_GEOMETRY_OFFSET_HASH)
        reserved_off = geom_off + int(ps.LP_HW_GEOMETRY_OFFSET_RESERVED)

        tampered = bytearray(self.pkg)
        bad_hash = (int(geom.hash) ^ 0x1) & 0xFFFFFFFFFFFFFFFF
        struct.pack_into("<Q", tampered, hash_off, bad_hash)
        for _ in range(2):
            with self.assertRaises(ps.PlanValidationError) as cm:
                ps.parse_v6_package(bytes(tampered))
            err = cm.exception
            self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)
            self.assertEqual(err.code, -26)
            self.assertIn("hash mismatch", err.message)
            self.assertEqual(int(err.details["stored_hash"]), bad_hash)
            self.assertEqual(int(err.details["computed_hash"]), int(geom.hash))

        tampered_header_geom = ps.HwGeometry.unpack(
            bytes(tampered[geom_off: geom_off + int(ps.LP_HW_GEOMETRY_BYTES)])
        )
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.validate_hw_geometry(tampered_header_geom, geom)
        self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PACKAGE)
        self.assertEqual(int(cm.exception.details["stored_hash"]), bad_hash)
        self.assertEqual(int(cm.exception.details["computed_hash"]), int(geom.hash))

        # Field tamper without updating stored hash is also rejected as hash mismatch.
        field_tampered = bytearray(self.pkg)
        struct.pack_into(
            "<I",
            field_tampered,
            geom_off + int(ps.LP_HW_GEOMETRY_OFFSET_TILE_M),
            int(geom.tile_m) + 1,
        )
        changed_fields = geom.fields_dict()
        changed_fields["tile_m"] = int(geom.tile_m) + 1
        computed_changed = _fnv1a64_geometry(changed_fields)
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(bytes(field_tampered))
        err = cm.exception
        self.assertEqual(err.code, ps.LP_ERR_BAD_PACKAGE)
        self.assertEqual(int(err.details["stored_hash"]), int(geom.hash))
        self.assertEqual(int(err.details["computed_hash"]), computed_changed)

        # Nonzero geometry reserved field rejected by package parser.
        reserved_tampered = bytearray(self.pkg)
        struct.pack_into("<I", reserved_tampered, reserved_off, 1)
        for _ in range(2):
            with self.assertRaises(ps.PlanValidationError) as cm:
                ps.parse_v6_package(bytes(reserved_tampered))
            self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PACKAGE)
            self.assertIn("reserved", cm.exception.message)

        # Direct helper validation also rejects reserved != 0 even when fields and
        # stored hash are otherwise valid (matching C lp_hw_geometry_validate).
        reserved_geom = ps.HwGeometry.unpack(
            bytes(reserved_tampered[geom_off: geom_off + int(ps.LP_HW_GEOMETRY_BYTES)])
        )
        self.assertEqual(int(reserved_geom.reserved), 1)
        self.assertEqual(reserved_geom.fields_dict(), geom.fields_dict())
        self.assertEqual(int(reserved_geom.hash), int(geom.hash))
        self.assertEqual(int(reserved_geom.compute_hash()), int(geom.compute_hash()))
        for label, call in (
            ("expected_object", lambda: ps.validate_hw_geometry(reserved_geom, geom)),
            ("hw_geometry_kwarg", lambda: ps.validate_hw_geometry(reserved_geom, hw_geometry=geom)),
            ("field_overrides", lambda: ps.validate_hw_geometry(reserved_geom, **geom.fields_dict())),
            ("standalone", lambda: ps.validate_hw_geometry(reserved_geom)),
        ):
            with self.subTest(call=label):
                with self.assertRaises(ps.PlanValidationError) as cm:
                    call()
                self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PACKAGE)
                self.assertEqual(cm.exception.code, -26)
                self.assertEqual(int(cm.exception.details["reserved"]), 1)
                self.assertIn("reserved", cm.exception.message)

    # Required Feature Bits ---------------------------------------------------------------------

    def test_required_features_missing_bit_rejected_hw_caps_mismatch(self) -> None:
        req = (
            int(HWFeature.POINTWISE)
            | int(HWFeature.SPATIAL2D)
            | int(HWFeature.LOWBIT)
        )
        self.assertEqual(req, 0x0B)
        pkg_req = ps.build_v6_package(self.parsed.plan, required_features=req)
        parsed_req = ps.parse_v6_package(
            pkg_req,
            expected_hw_geometry=self.geom,
            feature_mask=req,
        )
        self.assertEqual(int(parsed_req.required_features), req)
        self.assertEqual(int(parsed_req.header.required_features), req)
        ps.validate_required_features(parsed_req, req)
        ps.validate_required_features(parsed_req.header, req)
        ps.parse_v6_package(pkg_req, expected_hw_geometry=self.geom)

        available_cases = (
            0,
            int(HWFeature.POINTWISE),
            int(HWFeature.LOWBIT),
            req & ~int(HWFeature.LOWBIT),
            req & ~int(HWFeature.SPATIAL2D),
        )
        for avail in available_cases:
            with self.subTest(available_features=avail):
                missing = req & ~int(avail)
                self.assertNotEqual(missing, 0)

                def parse_with_avail() -> None:
                    ps.parse_v6_package(
                        pkg_req,
                        expected_hw_geometry=self.geom,
                        feature_mask=avail,
                    )

                with self.assertRaises(ps.PlanValidationError) as cm:
                    parse_with_avail()
                err = cm.exception
                self.assertEqual(err.code, ps.LP_ERR_HW_CAPS_MISMATCH)
                self.assertEqual(err.code, -8)
                self.assertEqual(int(err.details["expected"]), req)
                self.assertEqual(int(err.details["actual"]), int(avail))
                self.assertEqual(int(err.details["missing"]), missing)
                self.assertIn("required_features mismatch", err.message)
                self.assertIn(f"missing 0x{missing:08X}", err.message)

                with self.assertRaises(ps.PlanValidationError) as cm2:
                    ps.parse_v6_package(
                        pkg_req,
                        expected_hw_geometry=self.geom,
                        available_features=avail,
                    )
                self.assertEqual(
                    (cm2.exception.code, cm2.exception.details),
                    (err.code, err.details),
                )

                with self.assertRaises(ps.PlanValidationError) as cm3:
                    ps.validate_required_features(parsed_req, avail)
                self.assertEqual(
                    (cm3.exception.code, cm3.exception.details),
                    (err.code, err.details),
                )
                with self.assertRaises(ps.PlanValidationError) as cm4:
                    ps.validate_required_features(parsed_req.header, avail)
                self.assertEqual(
                    (cm4.exception.code, cm4.exception.details),
                    (err.code, err.details),
                )

        # Default R1 package has zero required features (CORE_BASE).
        self.assertEqual(int(self.parsed.required_features), 0)
        ps.validate_required_features(self.parsed, 0)

    # Plan Builder / Schema Geometry Fixtures ---------------------------------------------------

    def test_same_feature_mask_different_geometry_fixtures(self) -> None:
        expected_variants = {
            "tile_m_32": ("tile_m", 32),
            "simd_k_4": ("simd_k", 4),
        }
        default_fields = self.geom.fields_dict()
        for key, (field, value) in expected_variants.items():
            with self.subTest(variant=key):
                cfg, result = self.variant_results[key]
                self.assertEqual(int(cfg.feature_mask), int(self.hw_config.feature_mask))
                self.assertEqual(int(cfg.feature_mask), int(HWFeature.CORE_BASE))
                self.assertEqual(int(result.required_features), int(self.result.required_features))
                self.assertEqual(int(result.required_features), 0)
                self.assertEqual(int(result.hw_geometry.fields_dict()[field]), value)
                for other in _FIELD_ORDER:
                    if other == field:
                        continue
                    self.assertEqual(
                        int(result.hw_geometry.fields_dict()[other]),
                        int(default_fields[other]),
                    )
                self.assertNotEqual(int(result.hw_geometry.hash), int(self.geom.hash))

                # Variant matches its own expected geometry under the same feature mask.
                parsed_own = ps.parse_v6_package(
                    result.pkg_bytes,
                    expected_hw_geometry=result.hw_geometry,
                    feature_mask=int(cfg.feature_mask),
                )
                self.assertEqual(parsed_own.hw_geometry, result.hw_geometry)

                # Variant package fails against default device geometry.
                with self.assertRaises(ps.PlanValidationError) as cm:
                    ps.parse_v6_package(
                        result.pkg_bytes,
                        expected_hw_geometry=self.geom,
                        feature_mask=int(cfg.feature_mask),
                    )
                err = cm.exception
                self.assertEqual(err.code, ps.LP_ERR_HW_CAPS_MISMATCH)
                self.assertEqual(
                    err.details["mismatches"],
                    {field: {"expected": int(default_fields[field]), "actual": value}},
                )

                # Default package fails against variant device geometry.
                with self.assertRaises(ps.PlanValidationError) as cm2:
                    ps.parse_v6_package(
                        self.pkg,
                        expected_hw_geometry=result.hw_geometry,
                        feature_mask=int(cfg.feature_mask),
                    )
                err2 = cm2.exception
                self.assertEqual(err2.code, ps.LP_ERR_HW_CAPS_MISMATCH)
                self.assertEqual(
                    err2.details["mismatches"],
                    {field: {"expected": value, "actual": int(default_fields[field])}},
                )

        # Schema-level geometry override on an otherwise unchanged R1 plan.
        override_fields = dict(default_fields)
        override_fields["tile_m"] = 48
        override_geom = ps.make_hw_geometry(**override_fields)
        override_pkg = ps.build_v6_package(self.parsed.plan, hw_geometry=override_geom)
        parsed_override = ps.parse_v6_package(
            override_pkg,
            expected_hw_geometry=override_geom,
            feature_mask=0,
        )
        self.assertEqual(parsed_override.hw_geometry, override_geom)
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(
                override_pkg,
                expected_hw_geometry=self.geom,
                feature_mask=0,
            )
        self.assertEqual(cm.exception.code, ps.LP_ERR_HW_CAPS_MISMATCH)
        self.assertEqual(
            cm.exception.details["mismatches"],
            {"tile_m": {"expected": 16, "actual": 48}},
        )

    # C Probe Parity ----------------------------------------------------------------------------

    def test_c_probe_geometry_validate_and_hash_parity(self) -> None:
        self._require_probe()
        geoms = [
            self.geom,
            ps.make_hw_geometry(
                tile_m=64,
                tile_n=32,
                tile_k=64,
                simd_k=16,
                lanes_n=16,
                dma_bus_width=256,
                onchip_arena_bytes=65536,
            ),
        ]
        fields = self.geom.fields_dict()
        for field in _FIELD_ORDER:
            variant_fields = dict(fields)
            variant_fields[field] = int(_MISMATCH_VALUES[field])
            geoms.append(ps.make_hw_geometry(**variant_fields))

        for geom in geoms:
            with self.subTest(tile_m=int(geom.tile_m), simd_k=int(geom.simd_k), onchip=int(geom.onchip_arena_bytes)):
                self.assertEqual(int(geom.hash), int(geom.compute_hash()))
                self.assertEqual(int(geom.hash), _fnv1a64_geometry(geom.fields_dict()))
                rc, c_hash = self._probe_geometry(geom, geom)
                self.assertEqual(rc, 0)
                self.assertEqual(c_hash, int(geom.hash))
                self.assertEqual(c_hash, int(geom.compute_hash()))

        # Each field mismatch matches Python HW_CAPS_MISMATCH code and details.
        for field in _FIELD_ORDER:
            with self.subTest(mismatch_field=field):
                variant_fields = dict(fields)
                variant_fields[field] = int(_MISMATCH_VALUES[field])
                expected = ps.make_hw_geometry(**variant_fields)
                c_rc, c_hash = self._probe_geometry(self.geom, expected)
                self.assertEqual(c_rc, -8)
                self.assertEqual(c_hash, int(self.geom.hash))
                with self.assertRaises(ps.PlanValidationError) as cm:
                    ps.validate_hw_geometry(self.parsed, expected)
                self.assertEqual(cm.exception.code, c_rc)
                self.assertEqual(
                    cm.exception.details["mismatches"],
                    {field: {"expected": int(variant_fields[field]),
                              "actual": int(fields[field])}},
                )

        # Stored hash tamper: both reject BAD_PACKAGE; computed hash unchanged.
        tampered = bytearray(self.geom.pack())
        hash_off = int(ps.LP_HW_GEOMETRY_OFFSET_HASH)
        old_hash = struct.unpack_from("<Q", tampered, hash_off)[0]
        struct.pack_into("<Q", tampered, hash_off, old_hash ^ 0x1)
        tampered_geom = ps.HwGeometry.unpack(bytes(tampered))
        c_rc, c_hash = self._probe_geometry(tampered_geom, self.geom)
        self.assertEqual(c_rc, -26)
        self.assertEqual(c_hash, int(self.geom.hash))
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.validate_hw_geometry(tampered_geom, self.geom)
        self.assertEqual(cm.exception.code, c_rc)
        self.assertEqual(int(cm.exception.details["stored_hash"]), old_hash ^ 0x1)
        self.assertEqual(int(cm.exception.details["computed_hash"]), int(self.geom.hash))

        # Reserved field nonzero with valid fields/hash: both C and direct Python
        # validate_hw_geometry reject BAD_PACKAGE; package parser rejects too.
        reserved_raw = bytearray(self.geom.pack())
        reserved_off = int(ps.LP_HW_GEOMETRY_OFFSET_RESERVED)
        struct.pack_into("<I", reserved_raw, reserved_off, 1)
        reserved_geom = ps.HwGeometry.unpack(bytes(reserved_raw))
        self.assertEqual(reserved_geom.fields_dict(), self.geom.fields_dict())
        self.assertEqual(int(reserved_geom.hash), int(reserved_geom.compute_hash()))
        c_rc, c_hash = self._probe_geometry(reserved_geom, self.geom)
        self.assertEqual(c_rc, -26)
        self.assertEqual(c_hash, int(self.geom.hash))
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.validate_hw_geometry(reserved_geom, self.geom)
        self.assertEqual(cm.exception.code, c_rc)
        self.assertEqual(cm.exception.code, ps.LP_ERR_BAD_PACKAGE)
        self.assertEqual(int(cm.exception.details["reserved"]), 1)
        self.assertIn("reserved", cm.exception.message)
        pkg_reserved = bytearray(self.pkg)
        struct.pack_into(
            "<I",
            pkg_reserved,
            int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY) + reserved_off,
            1,
        )
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(bytes(pkg_reserved))
        self.assertEqual(cm.exception.code, -26)

        # Header geometry hash matches the C probe hash for the serialized R1 package.
        header = ps.unpack_pkg_v6_header(self.pkg[: int(ps.PKG_V6_HEADER_BYTES)])
        self.assertEqual(header.hw_geometry, self.geom)
        rc, c_hash = self._probe_geometry(header.hw_geometry, header.hw_geometry)
        self.assertEqual(rc, 0)
        self.assertEqual(c_hash, int(header.hw_geometry.hash))


if __name__ == "__main__":
    unittest.main()
