#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical unit tests for `HWFeature` expressions, manifest loading, sub-engine gating & `HW_CAPS` guards."""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from migen import Module, run_simulation

from litenpu.common import (
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerFlags,
    get_build_dir,
    is_w4_double_k,
    load_hw_config_from_dir,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    PackageParseError,
    compile_onnx_to_package,
    parse_package,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.core import (
    DMA2DOpEngine,
    NormReduceEngine,
    Spatial2DUnit,
    TileEngine,
    TileTransposeUnit,
    WeightUnpacker,
)
from test.harness import (
    _validator_sources,
    build_parametric_spatial2d_onnx,
    build_w4a8_comprehensive_onnx,
    select_model_specs,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _compile_v6_loader_probe(work_dir: Path) -> Path:
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise AssertionError("host gcc is required for v6 loader probe (no silent skip)")
    probe_dir = work_dir / "v6_loader_probe_build"
    probe_dir.mkdir(parents=True, exist_ok=True)
    inc_dir = _REPO_ROOT / "driver" / "include" / "internal"
    validator_sources = _validator_sources()
    sources = (
        ("litenpu_plan_loader.o", _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"),
        *((f"{src.stem}.o", src) for src in validator_sources),
        ("litenpu_reloc_binding.o", _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
        ("v6_loader_probe.o", _REPO_ROOT / "test" / "c_fixtures" / "v6_loader_probe.c"),
    )
    for obj_name, src in sources:
        proc = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(inc_dir),
             "-c", str(src), "-o", str(probe_dir / obj_name)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"v6 loader probe compile failed for {src.name}:\n{proc.stdout}{proc.stderr}")
    probe_bin = probe_dir / "v6_loader_probe"
    link = subprocess.run(
        [cc, str(probe_dir / "v6_loader_probe.o"), str(probe_dir / "litenpu_plan_loader.o"),
         *[str(probe_dir / f"{src.stem}.o") for src in validator_sources],
         str(probe_dir / "litenpu_reloc_binding.o"),
         "-o", str(probe_bin)],
        capture_output=True, text=True, timeout=120, check=False,
    )
    if link.returncode != 0:
        raise AssertionError(f"v6 loader probe link failed:\n{link.stdout}{link.stderr}")
    return probe_bin


def _run_v6_loader_probe(
    probe: Path,
    pkg: bytes,
    *,
    expected_rc: int,
    geometry=None,
    available_features: int = 0,
) -> dict[str, int]:
    geom_present = 1 if geometry is not None else 0
    header = struct.pack(
        "<12I3Q",
        len(pkg),
        geom_present,
        int(available_features) & 0xFFFFFFFF,
        int(expected_rc) & 0xFFFFFFFF,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    payload = bytearray(header)
    payload += pkg
    if geometry is not None:
        payload += geometry.pack()
    proc = subprocess.run(
        [str(probe)], input=bytes(payload), capture_output=True, timeout=120, check=False,
    )
    out_text = proc.stdout.decode("utf-8", "replace")
    err_text = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise AssertionError(f"v6 loader probe failed rc={proc.returncode}:\n{out_text}\n{err_text}")
    fields = dict(line.split("=", 1) for line in out_text.splitlines() if "=" in line)
    if fields.get("result") != "PASS":
        raise AssertionError(f"v6 loader probe did not pass:\n{out_text}")
    if int(fields["load_rc"]) != int(expected_rc) or int(fields["diag_code"]) != int(expected_rc):
        raise AssertionError(
            f"v6 loader probe rc mismatch: expected={expected_rc} load_rc={fields.get('load_rc')} "
            f"diag_code={fields.get('diag_code')}\n{out_text}"
        )
    return {k: int(v) for k, v in fields.items() if k not in ("result",) and v.lstrip("-").isdigit()}


class TestHWFeaturesAndGating(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = get_build_dir("harness")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=base, prefix="hw_gating_")
        cls.work_dir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_01_hw_feature_parser_manifests_and_uint8_header_roundtrip(self):
        """Verify `HWFeature` expressions, `HardwareConfig` dtypes, and `load_hw_config_from_dir`."""
        cases = [
            ("CORE_BASE",               HWFeature.CORE_BASE,   "CORE_BASE"),
            ("POINTWISE",               HWFeature.POINTWISE,   "POINTWISE"),
            ("pointwise + spatial2d",   HWFeature.CNN,         "CNN"),
            ("SEQ_TF",                  HWFeature.SEQ_TF,      "SEQ_TF"),
            ("FULL - LOWBIT",           HWFeature.VIT,         "VIT"),
            ("CNN+LOWBIT",              HWFeature.CNN | HWFeature.LOWBIT, "POINTWISE+SPATIAL2D+LOWBIT"),
            ("0x0f",                    HWFeature.FULL,        "FULL"),
        ]
        for expr, exp_feat, exp_fmt in cases:
            parsed = HWFeature.parse(expr)
            self.assertEqual(parsed, exp_feat)
            self.assertEqual(HWFeature.format_expr(parsed), exp_fmt)

        for bad in ("", "UNKNOWN_FEATURE", 0x100, -1):
            with self.assertRaises(ValueError):
                HWFeature.parse(bad)

        self.assertEqual(HardwareConfig(features="CORE_BASE").supported_dtypes, (DType.INT8,))
        self.assertEqual(HardwareConfig(features="CNN").supported_dtypes, (DType.INT8, DType.UINT8))
        cfg_full = HardwareConfig(features="FULL")
        self.assertEqual(cfg_full.supported_dtypes, (DType.INT8, DType.UINT8, DType.INT4, DType.UINT4))
        self.assertTrue(is_w4_double_k(cfg_full))

        # Verify `csr.csv`, `hw_manifest.json`, and `bundle_manifest.json` round-trip loading.
        csr_dir = self.work_dir / "csr_only"
        csr_dir.mkdir()
        (csr_dir / "csr.csv").write_text(
            "constant,litenpu_tile_m,8,,\n"
            "constant,litenpu_tile_n,16,,\n"
            "constant,litenpu_tile_k,16,,\n"
            "constant,litenpu_simd_k,8,,\n"
            "constant,litenpu_lanes_n,8,,\n"
            "constant,litenpu_dma_bus_width,64,,\n"
            "constant,litenpu_feature_mask,5,,\n"
            "constant,litenpu_features_expr,SEQ_TF,,\n",
            encoding="utf-8",
        )
        cfg_csr = load_hw_config_from_dir(csr_dir)
        self.assertEqual((cfg_csr.tile_m, cfg_csr.dma_bus_width, cfg_csr.features), (8, 64, HWFeature.SEQ_TF))

        for fname in ("hw_manifest.json", "bundle_manifest.json"):
            mdir = self.work_dir / fname.replace(".", "_")
            mdir.mkdir()
            (mdir / fname).write_text(
                json.dumps({"hw_config": {"tile_m": 16, "tile_n": 16, "tile_k": 16, "features": "FULL"}}),
                encoding="utf-8",
            )
            self.assertEqual(load_hw_config_from_dir(mdir).features, HWFeature.FULL)

        # Verify v6 package header/plan preserves unsigned `UINT8` zero-points (`0..255`),
        # `hw_geometry`, and `required_features` through compile/parse/LCP2 IO records.
        u8_model = build_parametric_spatial2d_onnx(in_c=3, in_h=8, in_w=8, act_dtype=DType.UINT8, seed=71)
        cfg_u8 = HardwareConfig(features="CNN")
        u8_comp = compile_onnx_to_package(u8_model, hw_config=cfg_u8)
        parsed_u8 = parse_package(u8_comp.pkg_bytes, hw_config=cfg_u8)
        self.assertEqual(parsed_u8.header.abi_version, 6)
        self.assertEqual(parsed_u8.header.magic, int(ps.PKG_V6_MAGIC))
        self.assertEqual(parsed_u8.required_features, int(HWFeature.CNN))
        self.assertEqual(u8_comp.header.required_features, HWFeature.CNN)
        self.assertEqual(parsed_u8.hw_geometry, ps.hw_geometry_from_hw_config(cfg_u8))
        self.assertEqual(ps.PkgV6Header.unpack(u8_comp.pkg_bytes[: int(ps.PKG_V6_HEADER_BYTES)]), parsed_u8.header)
        self.assertEqual(u8_comp.header.input_dtype, int(DType.UINT8))
        self.assertEqual(u8_comp.header.output_dtype, int(DType.UINT8))
        self.assertTrue(0 <= u8_comp.header.input_zp <= 255)
        self.assertTrue(0 <= u8_comp.header.output_zp <= 255)
        self.assertEqual(u8_comp.header.input_zp, 120)
        self.assertEqual(u8_comp.header.output_zp, 128)
        regions = pp.split_constants_regions(parsed_u8.constants)
        io_recs = pp.unpack_v6_io_records(regions["io_records"])
        self.assertEqual(len(io_recs), 2)
        self.assertEqual([rec.dtype for rec in io_recs], [int(DType.UINT8), int(DType.UINT8)])
        self.assertEqual([rec.zp for rec in io_recs], [120, 128])
        for rec in io_recs:
            self.assertTrue(0 <= rec.zp <= 255)
            self.assertEqual(pp.V6IoRecord.unpack(rec.pack()), rec)

    def test_02_static_subengine_elaboration_and_rtl_hal_cfg_err_gates(self):
        """Verify sub-engines elaborate iff enabled, and RTL rejects unauthorized tile configs."""
        subengine_matrix = [
            ("CORE_BASE", False, False, False, False),
            ("POINTWISE", True,  False, False, False),
            ("CNN",       True,  True,  False, False),
            ("SEQ_TF",    True,  False, True,  False),
            ("VIT",       True,  True,  True,  False),
            ("FULL",      True,  True,  True,  True),
        ]
        suite = Module()
        duts: dict[str, TileEngine] = {}

        for name, has_pw, has_sp, has_tf, has_lb in subengine_matrix:
            cfg = HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=2, lanes_n=4, dma_bus_width=32, features=name)
            eng = TileEngine(cfg)
            self.assertEqual(hasattr(eng, "dma_ops") and isinstance(eng.dma_ops, DMA2DOpEngine), has_pw, name)
            self.assertEqual(hasattr(eng, "spatial2d") and isinstance(eng.spatial2d, Spatial2DUnit), has_sp, name)
            self.assertEqual(hasattr(eng, "transpose") and isinstance(eng.transpose, TileTransposeUnit), has_tf, name)
            self.assertEqual(hasattr(eng, "norm_reduce") and isinstance(eng.norm_reduce, NormReduceEngine), has_tf, name)
            self.assertEqual(hasattr(eng, "unpack") and isinstance(eng.unpack, WeightUnpacker), has_lb, name)
            setattr(suite.submodules, f"dut_{name.lower()}", eng)
            duts[name] = eng

        # Illegal `(target_preset, op_mode, in_dtype, w_dtype, fused_lut, spatial_im2col, modifier)` probes:
        probes = [
            ("CORE_BASE", HWOpMode.LUT_ACT,      DType.INT8,  DType.INT8, 0, 0, 0),
            ("CORE_BASE", HWOpMode.ELEMWISE_ADD, DType.INT8,  DType.INT8, 0, 0, 0),
            ("CORE_BASE", HWOpMode.DMA_2D_OP,    DType.INT8,  DType.INT8, 0, 0, 0),
            ("CORE_BASE", HWOpMode.GEMM,         DType.UINT8, DType.INT8, 0, 0, 0),
            ("CORE_BASE", HWOpMode.GEMM,         DType.INT8,  DType.INT8, 1, 0, 0),
            ("POINTWISE", HWOpMode.DW_CONV,      DType.INT8,  DType.INT8, 0, 0, 0),
            ("POINTWISE", HWOpMode.MAXPOOL,      DType.INT8,  DType.INT8, 0, 0, 0),
            ("POINTWISE", HWOpMode.GEMM,         DType.INT8,  DType.INT8, 0, 1, 0),
            ("CNN",       HWOpMode.BMM_DYN,      DType.INT8,  DType.INT8, 0, 0, 0),
            ("CNN",       HWOpMode.LAYERNORM,    DType.INT8,  DType.INT8, 0, 0, 0),
            ("CNN",       HWOpMode.ROW_SOFTMAX,  DType.INT8,  DType.INT8, 0, 0, 0),
            ("VIT",       HWOpMode.GEMM,         DType.INT8,  DType.INT4, 0, 0, 0),
            ("VIT",       HWOpMode.GEMM,         DType.INT8,  DType.UINT4, 0, 0, 0),
            ("SEQ_TF",    HWOpMode.GEMM,         DType.INT8,  DType.INT8, 0, 0, 1),
        ]

        def tb():
            for preset, op_m, in_dt, w_dt, flut, sp_im, mod_f in probes:
                d = duts[preset]
                yield d.ctrl.fields.soft_reset.eq(1)
                yield
                yield d.ctrl.fields.soft_reset.eq(0)
                yield
                yield d.k_len.storage.eq(4)
                yield d.in_row_stride.storage.eq(4)
                yield d.out_row_stride.storage.eq(4)
                yield d.in2_stride.storage.eq(4)
                yield d.spatial_cfg.storage.eq((1 << 16) | 1)
                yield d.flags.fields.accum_init.eq(1)
                yield d.flags.fields.accum_out.eq(1)
                yield d.flags.fields.op_mode.eq(int(op_m))
                yield d.flags.fields.in_dtype.eq(int(in_dt))
                yield d.flags.fields.w_dtype.eq(int(w_dt))
                yield d.flags.fields.out_dtype.eq(int(in_dt))
                yield d.flags.fields.fused_lut.eq(flut)
                yield d.flags.fields.spatial_im2col.eq(sp_im)
                yield d.flags.fields.modifier_flag.eq(mod_f)
                yield
                yield d.ctrl.fields.start.eq(1)
                yield
                yield d.ctrl.fields.start.eq(0)
                yield
                for _ in range(4):
                    if (yield d.status.fields.done):
                        break
                    yield
                self.assertEqual((yield d.status.fields.cfg_err), 1, f"RTL failed to reject {preset} {op_m.name}")
                self.assertEqual((yield d.status.fields.done), 1)
                self.assertEqual((yield d.status.fields.busy), 0)

        run_simulation(suite, tb())

    def test_03_compile_and_package_hw_caps_mismatch_guards(self):
        """Verify compile-time `UINT8` guard on `CORE_BASE` and v6 parser/emulator/loader `HW_CAPS` guards."""
        u8_model = build_parametric_spatial2d_onnx(in_c=3, in_h=8, in_w=8, act_dtype=DType.UINT8, seed=71)
        u8_path  = self.work_dir / "u8_guard.onnx"
        with open(u8_path, "wb") as f:
            f.write(u8_model.SerializeToString())

        u8_cfg = HardwareConfig(features="CORE_BASE")
        u8_pkg = compile_onnx_to_package(str(u8_path), hw_config=u8_cfg)
        self.assertEqual(u8_pkg.header.required_features, HWFeature.CORE_BASE)
        self.assertTrue(all((d.flags & int(LayerFlags.HW_ACCELERATED)) == 0 for d in u8_pkg.lowered.layer_descs))
        self.assertEqual(u8_pkg.parsed_package.required_features, int(HWFeature.CORE_BASE))

        w4_cfg = HardwareConfig(features="FULL")
        w4_model = build_w4a8_comprehensive_onnx(m_rows=4, seed=72)
        w4_pkg   = compile_onnx_to_package(w4_model, hw_config=w4_cfg)
        self.assertEqual(w4_pkg.parsed_package.required_features, int(w4_pkg.header.required_features))
        self.assertNotEqual(int(w4_pkg.header.required_features), 0)
        w4_geom = ps.hw_geometry_from_hw_config(w4_cfg)
        probe = _compile_v6_loader_probe(self.work_dir)
        self.assertEqual(
            int(_run_v6_loader_probe(
                probe, w4_pkg.pkg_bytes,
                expected_rc=int(ps.LP_ERR_OK),
                geometry=w4_geom,
                available_features=int(w4_cfg.feature_mask),
            )["load_rc"]),
            int(ps.LP_ERR_OK),
        )
        for bad in ("VIT", "CNN", "SEQ_TF", "CORE_BASE"):
            bad_cfg = HardwareConfig(features=bad)
            with self.assertRaises(ValueError) as cm_emu:
                GoldenTileEmulator(w4_pkg.pkg_bytes, hw_config=bad_cfg)
            self.assertIn("requires HWFeature", str(cm_emu.exception))
            with self.assertRaises(PackageParseError) as cm_parse:
                parse_package(w4_pkg.pkg_bytes, hw_config=bad_cfg)
            self.assertEqual(cm_parse.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))
            self.assertEqual(cm_parse.exception.code_name, "HW_CAPS_MISMATCH")
            with self.assertRaises(ps.PlanValidationError) as cm_schema:
                ps.parse_v6_package(w4_pkg.pkg_bytes, feature_mask=int(bad_cfg.feature_mask))
            self.assertEqual(cm_schema.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))
            fields = _run_v6_loader_probe(
                probe, w4_pkg.pkg_bytes,
                expected_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
                geometry=w4_geom,
                available_features=int(bad_cfg.feature_mask),
            )
            self.assertEqual(fields["load_rc"], int(ps.LP_ERR_HW_CAPS_MISMATCH))

        # All 7 hw_geometry fields are enforced with HW_CAPS_MISMATCH by parser + C loader.
        geom_changes = {
            "tile_m": 8,
            "tile_n": 8,
            "tile_k": 8,
            "simd_k": 4,
            "lanes_n": 4,
            "dma_bus_width": 64,
            "onchip_arena_bytes": 65536,
        }
        for field, value in geom_changes.items():
            kwargs = {
                "features": w4_cfg.features,
                "tile_m": w4_cfg.tile_m,
                "tile_n": w4_cfg.tile_n,
                "tile_k": w4_cfg.tile_k,
                "simd_k": w4_cfg.simd_k,
                "lanes_n": w4_cfg.lanes_n,
                "dma_bus_width": w4_cfg.dma_bus_width,
                "onchip_arena_bytes": w4_cfg.onchip_arena_bytes,
            }
            kwargs[field] = value
            bad_geom_cfg = HardwareConfig(**kwargs)
            with self.assertRaises(PackageParseError) as cm_geom:
                parse_package(w4_pkg.pkg_bytes, hw_config=bad_geom_cfg)
            self.assertEqual(cm_geom.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))
            fields = _run_v6_loader_probe(
                probe, w4_pkg.pkg_bytes,
                expected_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
                geometry=ps.hw_geometry_from_hw_config(bad_geom_cfg),
                available_features=int(w4_cfg.feature_mask),
            )
            self.assertEqual(fields["load_rc"], int(ps.LP_ERR_HW_CAPS_MISMATCH))

        # Verify `select_model_specs(compatible_with_hw_features=...)` compiles cleanly across all presets:
        for preset in ("CORE_BASE", "POINTWISE", "CNN", "SEQ_TF", "VIT", "CNN+LOWBIT", "FULL"):
            selected = select_model_specs(scales=("micro",), compatible_with_hw_features=HWFeature.parse(preset))
            self.assertGreaterEqual(len(selected), 5, preset)
            for s in selected:
                comp = compile_onnx_to_package(s.build_fn(self.work_dir), hw_config=HardwareConfig(features=preset))
                self.assertGreater(len(comp.pkg_bytes), 64)
                self.assertEqual(comp.header.abi_version, 6)
                self.assertIsNotNone(comp.parsed_package)


if __name__ == "__main__":
    unittest.main()
