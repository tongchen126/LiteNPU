#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 end-to-end v6-only accept / clean-reject verification.

Consolidates deterministic accept and reject behavior across the compiler packer
(`compile_onnx_to_package`/`build_v6_package_from_onnx`/`parse_package`), CLI,
`plan_schema` validator, clean-room `GoldenTileEmulator` oracle, and the C
`lp_pkg_load_and_validate_ctx` loader probe:

  * valid v6 package positive accept through Python parser/schema/oracle/CLI/C loader;
  * v4/v5/unknown ABI (minimal and full mutated v6 package with corrupted payload)
    rejected deterministically with `BAD_ABI` (-4) before payload parsing;
  * `BAD_MAGIC` (-3), `CRC_MISMATCH` (-6), `PKG_TRUNCATED` (-5), `PLAN_COUNT` (-28),
    `UNSUPPORTED_OP` (-9 for active `pipe_depth > 0`), and `BAD_PLAN` (-27 for
    tensor/step bounds) rejects with deterministic codes;
  * all seven `hw_geometry` fields and `required_features` mismatch rejects with
    `HW_CAPS_MISMATCH` (-8) through parser/schema/oracle/C loader.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (  # noqa: E402
    GoldenTileEmulator,
    PackageParseError,
    build_metadata_dict,
    compile_onnx_to_package,
    format_c_header,
    parse_package,
)
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import V6PackageError  # noqa: E402
from test.harness import build_parametric_spatial2d_onnx  # noqa: E402
from test.test_abi_compat import (  # noqa: E402
    _build_v6_fixture_model,
    _compile_v6_loader_probe,
    _run_v6_loader_probe,
)


def _pipeline_plan(pipe_depth: int) -> ps.Plan:
    buffers = (
        ps.BufferSlot(slot=0, owner_class=int(ps.BufferOwner.ARENA), copies=2, size=256, alignment=64),
    )
    acc = (ps.Access(buffer_slot=0, mode=int(ps.AccessMode.WRITE), byte_offset=0, byte_len=64),)
    loop = ps.TileLoop(
        tile_count=1,
        pipe_depth=int(pipe_depth),
        stages=(ps.TileStage(engine_id=int(ps.EngineId.TILE), lag=0, access=acc),),
    )
    step = ps.Step(
        kind=int(ps.StepKind.COMPUTE_HW),
        engine_id=int(ps.EngineId.TILE),
        flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
        payload_kind=int(ps.PayloadKind.NONE),
        source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
        name_ref=int(ps.NAME_REF_NONE),
        access=acc,
        tile_loop=loop,
        template_offset=0,
        template_size=64,
    )
    return ps.Plan(buffers=buffers, steps=(step,), templates=b"\x00" * 64, constants=b"")


class TestV6CleanRejectE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P4", "TESTA", "test_v6_clean_reject_e2e")
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.env = get_tool_env(include_vivado=False)
        cc = shutil.which("gcc") or shutil.which("cc")
        if cc is None:
            raise AssertionError("host gcc is required for C loader probe (no silent skip)")
        cls.cc = cc
        cls.probe = _compile_v6_loader_probe(cls.work, cc, cls.env)

        cls.cfg = HardwareConfig(features=HWFeature.CNN)
        cls.onnx_path = cls.work / "v6_clean_fixture.onnx"
        onnx.save(_build_v6_fixture_model(), str(cls.onnx_path))
        cls.compiled = compile_onnx_to_package(str(cls.onnx_path), hw_config=cls.cfg)
        cls.valid = bytes(cls.compiled.pkg_bytes)
        cls.parsed = parse_package(cls.valid, hw_config=cls.cfg)

        cls.feat_cfg = HardwareConfig(features=HWFeature.CNN)
        cls.feat_compiled = compile_onnx_to_package(
            build_parametric_spatial2d_onnx(in_c=3, in_h=8, in_w=8, act_dtype=DType.UINT8, seed=71),
            hw_config=cls.feat_cfg,
        )
        # The UINT8 spatial2d graph requires POINTWISE+SPATIAL2D (CNN) hardware support.
        assert int(cls.feat_compiled.header.required_features) == int(HWFeature.CNN)

    def _run_probe(
        self,
        pkg: bytes,
        *,
        expect_rc: int,
        geometry=None,
        available_features: int = 0,
    ) -> dict[str, str]:
        return _run_v6_loader_probe(
            self.probe,
            pkg,
            expect_rc=int(expect_rc),
            geometry=geometry,
            available_features=int(available_features),
            cwd=_REPO_ROOT,
            env=self.env,
        )

    def test_01_positive_v6_accept_packer_cli_oracle_and_c_loader(self) -> None:
        valid = self.valid
        parsed = self.parsed
        cfg = self.cfg

        # Packer compile alias is deterministic and byte-identical.
        alias = pb.build_v6_package_from_onnx(str(self.onnx_path), hw_config=cfg)
        self.assertEqual(alias.pkg_bytes, valid)
        self.assertIsInstance(parsed, ps.ParsedPackage)
        self.assertEqual(parsed.header.abi_version, 6)
        self.assertEqual(parsed.header.magic, int(ps.PKG_V6_MAGIC))
        self.assertEqual(parsed.hw_geometry, ps.hw_geometry_from_hw_config(cfg))
        self.assertEqual(parsed.constants[:4], b"LCP2")

        # plan_schema and packer parser agree.
        schema_parsed = ps.parse_v6_package(
            valid,
            expected_hw_geometry=ps.hw_geometry_from_hw_config(cfg),
            feature_mask=int(cfg.feature_mask),
        )
        self.assertEqual(schema_parsed.header, parsed.header)
        self.assertEqual(schema_parsed.plan_header, parsed.plan_header)
        self.assertEqual(parse_package(valid, hw_config=cfg).plan_header, parsed.plan_header)

        # Metadata/C header are v6 raw-array artifacts (no v5 structs/MIN macro).
        meta = build_metadata_dict(self.compiled)
        self.assertEqual(meta, self.compiled.metadata)
        self.assertEqual(meta["schema"], "litenpu_v6_package_metadata_v1")
        self.assertEqual(meta["abi_version"], 6)
        self.assertEqual(meta["pkg_bytes"], len(valid))
        header_text = format_c_header(valid, self.compiled)
        self.assertIn("#define LITENPU_MODEL_PKG_ABI_VERSION  6u", header_text)
        self.assertNotIn("LITENPU_PKG_ABI_VERSION_MIN", header_text)
        self.assertNotIn("litenpu_pkg_header_t", header_text)

        # Clean-room oracle accepts and executes.
        emu = GoldenTileEmulator(valid, hw_config=cfg)
        self.assertEqual(emu.header.abi_version, 6)
        q_in = np.zeros(tuple(self.compiled.graph_ir.input_nchw_shape), dtype=np.int8)
        self.assertGreaterEqual(np.asarray(emu.run(q_in)).size, 1)

        # Compiler CLI accepts the ONNX and emits the same validated v6 package.
        cli_pkg = self.work / "cli_clean.pkg.bin"
        cli_meta = self.work / "cli_clean.json"
        for path in (cli_pkg, cli_meta):
            if path.exists():
                path.unlink()
        cli = subprocess.run(
            [
                sys.executable, "compiler/cli.py",
                "--model", str(self.onnx_path),
                "--output", str(cli_pkg),
                "--meta-json", str(cli_meta),
                "--quiet",
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(cli.returncode, 0, f"CLI failed:\n{cli.stdout}\n{cli.stderr}")
        self.assertEqual(cli_pkg.read_bytes(), valid)
        self.assertEqual(parse_package(cli_pkg.read_bytes(), hw_config=cfg).header.abi_version, 6)
        cli_meta_obj = json.loads(cli_meta.read_text(encoding="utf-8"))
        self.assertEqual(cli_meta_obj["abi_version"], 6)
        self.assertEqual(cli_meta_obj["pkg_bytes"], len(valid))

        # C loader positive accept with explicit geometry/features and admission.
        fields = self._run_probe(
            valid,
            expect_rc=int(ps.LP_ERR_OK),
            geometry=ps.hw_geometry_from_hw_config(cfg),
            available_features=int(cfg.feature_mask),
        )
        self.assertEqual(fields["load_rc"], "0")
        self.assertEqual(fields["diag_code"], "0")
        self.assertEqual(int(fields["views"].split(",")[1]), 6)

    def test_02_legacy_abi_magic_crc_truncation_count_pipe_bounds_rejects(self) -> None:
        valid = self.valid
        parsed = self.parsed
        code_names = {int(v): str(k) for k, v in ps.ERROR_CODES.items()}
        fixtures: list[tuple[str, bytes, int]] = []

        for abi in (0, 3, 4, 5, 7, 99, 0xFFFFFFFF):
            minimal = struct.pack("<II", int(ps.PKG_V6_MAGIC), abi)
            fixtures.append((f"legacy_abi_{abi:x}.bin", minimal, int(ps.LP_ERR_BAD_ABI)))
        for abi in (4, 5, 99):
            mutated = bytearray(valid)
            struct.pack_into("<I", mutated, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), abi)
            mutated[-1] ^= 0xFF  # corrupt payload too: BAD_ABI must win before CRC parsing.
            fixtures.append((f"full_mut_abi_{abi}.bin", bytes(mutated), int(ps.LP_ERR_BAD_ABI)))

        bad_magic = bytearray(valid)
        struct.pack_into("<I", bad_magic, 0, 0x12345678)
        fixtures.append(("bad_magic_full.bin", bytes(bad_magic), int(ps.LP_ERR_BAD_MAGIC)))
        fixtures.append(("bad_magic_min.bin", struct.pack("<II", 0x12345678, 5), int(ps.LP_ERR_BAD_MAGIC)))

        bad_crc = bytearray(valid)
        bad_crc[-17] ^= 0x5A
        fixtures.append(("bad_crc_payload.bin", bytes(bad_crc), int(ps.LP_ERR_CRC_MISMATCH)))
        bad_crc_hdr = bytearray(valid)
        old_crc = struct.unpack_from(
            "<I", bad_crc_hdr, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32)
        )[0]
        struct.pack_into(
            "<I", bad_crc_hdr, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
            old_crc ^ 0xFFFFFFFF,
        )
        fixtures.append(("bad_crc_header.bin", bytes(bad_crc_hdr), int(ps.LP_ERR_CRC_MISMATCH)))

        for label, blob in (
            ("empty", b""),
            ("short_4", valid[:4]),
            ("short_8", valid[:8]),
            ("short_63", valid[:63]),
            ("short_127", valid[:127]),
            ("header_only_128", valid[:128]),
            ("minus_64", valid[:-64]),
            ("minus_1", valid[:-1]),
        ):
            fixtures.append((f"truncated_{label}.bin", blob, int(ps.LP_ERR_PKG_TRUNCATED)))

        for count in (0, 2):
            pkg = ps.build_v6_package(parsed.plan, exec_plan_count=count)
            fixtures.append((f"plan_count_{count}.bin", pkg, int(ps.LP_ERR_PLAN_COUNT)))

        # Schema-valid active pipe_depth > 0 -> UNSUPPORTED_OP capability gate.
        pipe_pkg = ps.build_v6_package(_pipeline_plan(pipe_depth=1))
        fixtures.append(("pipe_depth_1.bin", pipe_pkg, int(ps.LP_ERR_UNSUPPORTED_OP)))

        # Tensor span and step payload bounds violations -> BAD_PLAN.
        t0 = parsed.tensors[0]
        span0 = t0.spans[0]
        bad_tensor_plan = replace(
            parsed.plan,
            tensors=(replace(t0, spans=(replace(span0, byte_len=0xFFFFF),)),) + tuple(parsed.tensors[1:]),
        )
        fixtures.append(("bad_tensor_bounds.bin", ps.build_v6_package(bad_tensor_plan), int(ps.LP_ERR_BAD_PLAN)))
        s0 = parsed.steps[0]
        bad_step_plan = replace(
            parsed.plan,
            steps=(replace(s0, payload_offset=0xFFFFF),) + tuple(parsed.steps[1:]),
        )
        fixtures.append(("bad_step_bounds.bin", ps.build_v6_package(bad_step_plan), int(ps.LP_ERR_BAD_PLAN)))

        # Deterministic repeated rejection across packer/plan_schema/oracle/C loader.
        for name, blob, expected in fixtures:
            with self.subTest(fixture=name):
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(blob)
                err = cm.exception
                self.assertEqual(err.code, int(expected))
                self.assertEqual(err.code_name, code_names[int(expected)])
                self.assertIsInstance(err, ValueError)
                with self.assertRaises(PackageParseError) as cm_rep:
                    parse_package(blob)
                self.assertEqual(
                    (cm_rep.exception.code, str(cm_rep.exception)),
                    (err.code, str(err)),
                )
                if int(expected) == int(ps.LP_ERR_BAD_ABI):
                    self.assertEqual(err.code_name, "BAD_ABI")
                    self.assertIn("ABI version", str(err))

                with self.assertRaises(ps.PlanValidationError) as cm_schema:
                    ps.parse_v6_package(blob)
                self.assertEqual(cm_schema.exception.code, int(expected))

                with self.assertRaises(V6PackageError) as cm_emu:
                    GoldenTileEmulator(blob)
                self.assertEqual(cm_emu.exception.code, int(expected))

                fields = self._run_probe(blob, expect_rc=int(expected))
                self.assertEqual(int(fields["load_rc"]), int(expected))
                self.assertEqual(int(fields["diag_code"]), int(expected))

    def test_03_geometry_and_required_features_mismatch_rejects(self) -> None:
        valid = self.valid
        cfg = self.cfg
        geom = ps.hw_geometry_from_hw_config(cfg)

        # All 7 hw_geometry fields mismatches -> HW_CAPS_MISMATCH (-8).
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
            with self.subTest(geometry_field=field):
                kwargs = {
                    "features": cfg.features,
                    "tile_m": cfg.tile_m,
                    "tile_n": cfg.tile_n,
                    "tile_k": cfg.tile_k,
                    "simd_k": cfg.simd_k,
                    "lanes_n": cfg.lanes_n,
                    "dma_bus_width": cfg.dma_bus_width,
                    "onchip_arena_bytes": cfg.onchip_arena_bytes,
                }
                kwargs[field] = value
                bad_cfg = HardwareConfig(**kwargs)
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(valid, hw_config=bad_cfg)
                self.assertEqual(cm.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))
                self.assertEqual(cm.exception.code_name, "HW_CAPS_MISMATCH")
                with self.assertRaises(ps.PlanValidationError) as cm_schema:
                    ps.parse_v6_package(
                        valid, expected_hw_geometry=ps.hw_geometry_from_hw_config(bad_cfg)
                    )
                self.assertEqual(cm_schema.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))
                with self.assertRaises(ValueError) as cm_emu:
                    GoldenTileEmulator(valid, hw_config=bad_cfg)
                self.assertIn(field, str(cm_emu.exception))
                fields = self._run_probe(
                    valid,
                    expect_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
                    geometry=ps.hw_geometry_from_hw_config(bad_cfg),
                    available_features=int(cfg.feature_mask),
                )
                self.assertEqual(int(fields["load_rc"]), int(ps.LP_ERR_HW_CAPS_MISMATCH))

        # required_features mismatch -> HW_CAPS_MISMATCH (-8); superset features accepted.
        feat_pkg = bytes(self.feat_compiled.pkg_bytes)
        feat_cfg = self.feat_cfg
        feat_geom = ps.hw_geometry_from_hw_config(feat_cfg)
        required_mask = int(self.feat_compiled.header.required_features)
        self.assertEqual(required_mask, int(HWFeature.CNN))
        for bad_expr in ("CORE_BASE", "POINTWISE", "SPATIAL2D", "TRANSFORMER"):
            with self.subTest(features=bad_expr):
                bad_cfg = HardwareConfig(features=bad_expr)
                self.assertNotEqual(int(bad_cfg.feature_mask) & required_mask, required_mask)
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(feat_pkg, hw_config=bad_cfg)
                self.assertEqual(cm.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))
                self.assertEqual(cm.exception.code_name, "HW_CAPS_MISMATCH")
                with self.assertRaises(ps.PlanValidationError) as cm_schema:
                    ps.parse_v6_package(feat_pkg, feature_mask=int(bad_cfg.feature_mask))
                self.assertEqual(cm_schema.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))
                with self.assertRaises(ValueError) as cm_emu:
                    GoldenTileEmulator(feat_pkg, hw_config=bad_cfg)
                self.assertIn("requires HWFeature", str(cm_emu.exception))
                fields = self._run_probe(
                    feat_pkg,
                    expect_rc=int(ps.LP_ERR_HW_CAPS_MISMATCH),
                    geometry=feat_geom,
                    available_features=int(bad_cfg.feature_mask),
                )
                self.assertEqual(int(fields["load_rc"]), int(ps.LP_ERR_HW_CAPS_MISMATCH))

        # Exact/superset features accept the CNN package; same-geometry/features C loader accepts.
        self.assertEqual(parse_package(feat_pkg, hw_config=feat_cfg).required_features, required_mask)
        super_cfg = HardwareConfig(features="VIT")
        self.assertEqual(
            parse_package(feat_pkg, hw_config=super_cfg).required_features,
            required_mask,
        )
        fields_ok = self._run_probe(
            feat_pkg,
            expect_rc=int(ps.LP_ERR_OK),
            geometry=feat_geom,
            available_features=int(HWFeature.CNN),
        )
        self.assertEqual(int(fields_ok["load_rc"]), 0)


if __name__ == "__main__":
    unittest.main()
