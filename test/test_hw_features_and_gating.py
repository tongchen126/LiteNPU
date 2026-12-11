#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical unit tests for `HWFeature` expressions, manifest loading, sub-engine gating & `HW_CAPS` guards."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from migen import Module, run_simulation

from litenpu.common import (
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerFlags,
    PackageHeader,
    get_build_dir,
    is_w4_double_k,
    load_hw_config_from_dir,
)
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package
from litenpu.core import (
    DMA2DOpEngine,
    NormReduceEngine,
    Spatial2DUnit,
    TileEngine,
    TileTransposeUnit,
    WeightUnpacker,
)
from test.harness import (
    LITENPU_ERR_HAL_CFG,
    LITENPU_ERR_HW_CAPS_MISMATCH,
    AlignedBuffer,
    CTileDesc,
    HostCSWRuntime,
    build_parametric_spatial2d_onnx,
    build_w4a8_comprehensive_onnx,
    select_model_specs,
)


class TestHWFeaturesAndGating(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = get_build_dir("harness")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=base, prefix="hw_gating_")
        cls.work_dir = Path(cls._tmp.name)
        cls.c_sw = HostCSWRuntime(cls.work_dir)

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

        # Verify `PackageHeader` preserves unsigned `UINT8` zero-points (`0..255`) and `required_features`.
        hdr = PackageHeader(
            flags=int(HWFeature.VIT),
            num_layers=3,
            arena_bytes=4096,
            input_dtype=int(DType.UINT8),
            output_dtype=int(DType.UINT8),
            input_zp=205,
            output_zp=248,
        )
        unpacked = PackageHeader.unpack(hdr.pack())
        self.assertEqual((unpacked.input_zp, unpacked.output_zp), (205, 248))
        self.assertEqual(unpacked.required_features, HWFeature.VIT)

    def test_02_static_subengine_elaboration_and_rtl_hal_cfg_err_gates(self):
        """Verify sub-engines elaborate iff enabled, and RTL + C HAL reject unauthorized tile configs."""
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

        dummy = AlignedBuffer(512)
        for preset, op_m, in_dt, w_dt, flut, sp_im, mod_f in probes:
            cfg = HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=2, lanes_n=4, dma_bus_width=32, features=preset)
            td  = CTileDesc(
                in_base=dummy.addr, weight_base=dummy.addr, epi_base=dummy.addr,
                in2_base=dummy.addr, lut_base=dummy.addr, out_base=dummy.addr + 256,
                in_row_stride=4, out_row_stride=4, in2_stride=4, k_len=4,
                spatial_cfg=(1 << 16) | 1,
                op_mode=int(op_m), accum_init=1, accum_out=1,
                in_dtype=int(in_dt), w_dtype=int(w_dt), out_dtype=int(in_dt),
                fused_lut=flut, spatial_im2col=sp_im, modifier_flag=mod_f,
            )
            rc, _, _ = self.c_sw.run_tile(td, cfg=cfg)
            self.assertEqual(rc, LITENPU_ERR_HAL_CFG, f"C SW HAL accepted illegal {preset} {op_m.name}")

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
        """Verify compile-time `UINT8` guard on `CORE_BASE` and runtime `LITENPU_ERR_HW_CAPS_MISMATCH`."""
        u8_model = build_parametric_spatial2d_onnx(in_c=3, in_h=8, in_w=8, act_dtype=DType.UINT8, seed=71)
        u8_path  = self.work_dir / "u8_guard.onnx"
        with open(u8_path, "wb") as f:
            f.write(u8_model.SerializeToString())

        u8_pkg = compile_onnx_to_package(str(u8_path), hw_config=HardwareConfig(features="CORE_BASE"))
        self.assertEqual(u8_pkg.header.required_features, HWFeature.CORE_BASE)
        self.assertTrue(all((d.flags & int(LayerFlags.HW_ACCELERATED)) == 0 for d in u8_pkg.lowered.layer_descs))

        w4_model = build_w4a8_comprehensive_onnx(m_rows=4, seed=72)
        w4_pkg   = compile_onnx_to_package(w4_model, hw_config=HardwareConfig(features="FULL"))
        for bad in ("VIT", "CNN", "SEQ_TF", "CORE_BASE"):
            bad_cfg = HardwareConfig(features=bad)
            with self.assertRaises(ValueError):
                GoldenTileEmulator(w4_pkg.pkg_bytes, hw_config=bad_cfg)
            self.assertEqual(self.c_sw.check_init(w4_pkg.pkg_bytes, bad_cfg), LITENPU_ERR_HW_CAPS_MISMATCH)

        # Verify `select_model_specs(compatible_with_hw_features=...)` compiles cleanly across all presets:
        for preset in ("CORE_BASE", "POINTWISE", "CNN", "SEQ_TF", "VIT", "CNN+LOWBIT", "FULL"):
            selected = select_model_specs(scales=("micro",), compatible_with_hw_features=HWFeature.parse(preset))
            self.assertGreaterEqual(len(selected), 5, preset)
            for s in selected:
                comp = compile_onnx_to_package(s.build_fn(self.work_dir), hw_config=HardwareConfig(features=preset))
                self.assertGreater(len(comp.pkg_bytes), 64)


if __name__ == "__main__":
    unittest.main()
