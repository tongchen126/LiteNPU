#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 WP5B tests: v6-only compiler packer, parser rejection, C header, metadata, CLI."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import struct
import sys
import types
import unittest

import onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
)
from litenpu.compiler import (  # noqa: E402
    CompiledPackage,
    GoldenTileEmulator,
    PackageMetadata,
    PackageParseError,
    build_compile_diagnostics,
    build_metadata_dict,
    compile_onnx_to_package,
    compute_layer_ops,
    format_c_header,
    parse_package,
    parse_v6_package_bytes,
)
from litenpu.compiler import packer as packer_mod  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.cli import main as cli_main  # noqa: E402
from litenpu.compiler.compiler_diagnostics import diagnostics_to_json  # noqa: E402
from litenpu.compiler.diagnostics import validate_diagnostics  # noqa: E402


_FORBIDDEN_RATIO_KEYS = frozenset({
    "effective_ratio", "padded_ratio", "padding_ratio", "padded_to_effective_ratio",
    "effective_row_ratio", "nk_padded_ratio", "raw_onnx_ratio", "raw_onnx_padded_ratio",
    "ratio", "ratios", "padding_factor", "channel_expansion",
})


def _ratio_keys_in(obj, prefix=""):
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            low = str(key).lower()
            if low in _FORBIDDEN_RATIO_KEYS or low.endswith("_ratio"):
                found.append(path)
            found.extend(_ratio_keys_in(value, path))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            found.extend(_ratio_keys_in(value, f"{prefix}[{idx}]"))
    return found


def _load_model_builders():
    """Load harness/matrix proxy builders with lightweight stubs (no bench package init)."""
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
        return harness_models, catalog_mod
    finally:
        for name in added:
            sys.modules.pop(name, None)
        for name, mod in saved.items():
            sys.modules[name] = mod


def _extract_c_array_bytes(header_text: str, symbol: str) -> bytes:
    pattern = re.compile(
        rf"static const uint8_t {re.escape(symbol)}\[\d+\][^{{]*=\s*\{{(.*?)\}};",
        re.DOTALL,
    )
    match = pattern.search(header_text)
    if match is None:
        raise AssertionError(f"array symbol {symbol!r} not found in generated header")
    values = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]{2}", match.group(1))]
    return bytes(values)


class V6OnlyPackageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P4", "WP5B", "test_v6_only_package")
        cls.work.mkdir(parents=True, exist_ok=True)
        harness_models, catalog_mod = _load_model_builders()
        harness_catalog = harness_models.get_model_catalog()
        matrix_catalog = catalog_mod.get_matrix_catalog()

        model_specs = []
        for name, features in (
            ("micro_gemm_odd_m1", HWFeature.CORE_BASE),
            ("micro_pointwise_dma_odd", HWFeature.CNN),
            ("micro_spatial2d_ops", HWFeature.CNN),
        ):
            spec = harness_catalog[name]
            proto = spec.build_fn(cls.work)
            model_specs.append((name, proto, HardwareConfig(features=features)))
        for name in ("resnet18", "yolov8n_w4"):
            spec = matrix_catalog[name]
            proto = spec.build_fn()
            model_specs.append((name, proto, HardwareConfig(features=spec.features)))

        cls.compiled: dict[str, CompiledPackage] = {}
        cls.configs: dict[str, HardwareConfig] = {}
        cls.onnx_paths: dict[str, Path] = {}
        for name, proto, cfg in model_specs:
            onnx_path = cls.work / f"{name}.onnx"
            onnx.save(proto, str(onnx_path))
            cls.onnx_paths[name] = onnx_path
            cls.configs[name] = cfg
            cls.compiled[name] = compile_onnx_to_package(proto, hw_config=cfg)

    def test_v6_package_shape_parse_and_metadata_view(self):
        for name, compiled in self.compiled.items():
            with self.subTest(model=name):
                pkg = bytes(compiled.pkg_bytes)
                self.assertEqual(len(pkg) % int(ps.PKG_ALIGNMENT), 0)
                magic, abi = struct.unpack_from("<II", pkg, 0)
                self.assertEqual(magic, int(ps.PKG_V6_MAGIC))
                self.assertEqual(abi, int(ps.PKG_V6_ABI_VERSION))
                self.assertEqual(abi, 6)
                self.assertEqual(struct.unpack_from("<I", pkg, 8)[0], int(ps.PKG_V6_HEADER_BYTES))
                self.assertEqual(struct.unpack_from("<I", pkg, 12)[0], len(pkg))

                cfg = self.configs[name]
                parsed = parse_package(pkg, hw_config=cfg)
                self.assertIsInstance(parsed, ps.ParsedPackage)
                parsed_alias = parse_v6_package_bytes(pkg, hw_config=cfg)
                self.assertEqual(parsed_alias.header, parsed.header)
                self.assertEqual(parsed_alias.plan_header, parsed.plan_header)
                self.assertEqual(parsed.header.magic, int(ps.PKG_V6_MAGIC))
                self.assertEqual(parsed.header.abi_version, 6)
                self.assertEqual(parsed.header.total_size, len(pkg))
                section_ids = [int(e.section_id) for e in parsed.section_entries]
                self.assertEqual(
                    sorted(section_ids),
                    sorted(int(x) for x in ps.SECTION_IDS.values()),
                )
                self.assertEqual(section_ids.count(int(ps.SECTION_ID_EXEC_PLAN)), 1)
                for entry in parsed.section_entries:
                    self.assertEqual(int(entry.offset) % int(entry.alignment), 0)
                    self.assertLessEqual(int(entry.offset) + int(entry.size), len(pkg))

                # LCP2 CONSTANTS directory and records.
                self.assertEqual(parsed.constants[:4], b"LCP2")
                chdr = pp.unpack_constants_header(parsed.constants)
                self.assertEqual(int(chdr.version), 2)
                self.assertEqual(chdr.total_size, len(parsed.constants))
                self.assertEqual(int(chdr.record_count), len(parsed.steps))
                self.assertEqual(len(parsed.steps), len(compiled.lowered.layer_descs))
                regions = pp.split_constants_regions(parsed.constants)
                self.assertEqual(regions["weights"], compiled.lowered.weights_blob)
                self.assertEqual(regions["epilogue"], compiled.lowered.epilogue_blob)
                io_records = pp.unpack_v6_io_records(regions["io_records"])
                self.assertEqual(len(io_records), int(parsed.plan_header.num_io))
                self.assertEqual(len(io_records), len(compiled.lowered.io_bindings))

                # v6 compile result fields + compatibility metadata view.
                self.assertIsNotNone(compiled.plan)
                self.assertIsNotNone(compiled.parsed_package)
                self.assertIs(compiled.v6_package, compiled.parsed_package)
                self.assertEqual(compiled.plan.steps, parsed.steps)
                self.assertEqual(compiled.diagnostics.schema_version, 1)
                hdr = compiled.header
                self.assertIsInstance(hdr, PackageMetadata)
                self.assertEqual(type(hdr).__name__, "PackageMetadata")
                self.assertEqual(hdr.abi_version, 6)
                self.assertEqual(hdr.magic, int(ps.PKG_V6_MAGIC))
                self.assertEqual(hdr.total_size, len(pkg))
                self.assertEqual(hdr.header_size, int(ps.PKG_V6_HEADER_BYTES))
                self.assertEqual(hdr.tile_m, cfg.tile_m)
                self.assertEqual(hdr.tile_n, cfg.tile_n)
                self.assertEqual(hdr.tile_k, cfg.tile_k)
                self.assertEqual(hdr.simd_k, cfg.simd_k)
                self.assertEqual(hdr.lanes_n, cfg.lanes_n)
                self.assertEqual(hdr.dma_bus_width, cfg.dma_bus_width)
                self.assertEqual(hdr.onchip_arena_bytes, cfg.onchip_arena_bytes)
                self.assertEqual(int(hdr.required_features), int(parsed.required_features))
                self.assertEqual(hdr.required_feature_mask, int(parsed.required_features))
                self.assertEqual(hdr.num_layers, len(parsed.steps))
                self.assertEqual(hdr.num_steps, len(parsed.steps))
                self.assertEqual(hdr.source_op_count, int(parsed.plan_header.source_op_count))
                self.assertEqual(hdr.arena_bytes, int(parsed.plan_header.total_arena_bytes))
                self.assertEqual(hdr.workspace_bytes, int(parsed.plan_header.workspace_bytes))
                self.assertEqual(hdr.weights_bytes, len(compiled.lowered.weights_blob))
                self.assertEqual(hdr.epilogue_bytes, len(compiled.lowered.epilogue_blob))
                self.assertEqual(hdr.weights_offset % 64, 0)
                self.assertEqual(hdr.epilogue_offset % 64, 0)
                self.assertEqual(hdr.num_io_bindings, len(io_records))
                self.assertEqual(tuple(hdr.io_records), tuple(io_records))
                self.assertEqual(tuple(hdr.io_bindings), tuple(io_records))
                self.assertEqual(hdr.input_names, tuple(compiled.lowered.input_names))
                self.assertEqual(hdr.output_names, tuple(compiled.lowered.output_names))
                self.assertEqual(hdr.input_dtype, int(compiled.lowered.input_dtype))
                self.assertEqual(hdr.output_dtype, int(compiled.lowered.output_dtype))
                self.assertEqual(hdr.input_zp, int(compiled.lowered.input_zp))
                self.assertEqual(hdr.output_zp, int(compiled.lowered.output_zp))
                self.assertEqual(hdr.arena_bytes % 64, 0)
                self.assertEqual(hdr.input_offset % 64, 0)
                self.assertEqual(hdr.output_offset % 64, 0)
                self.assertEqual(hdr.required_onchip_bytes, int(parsed.plan_header.total_onchip_bytes))
                # No legacy binary-header semantics.
                self.assertFalse(hasattr(hdr, "layers_offset"))
                self.assertFalse(hasattr(hdr, "reserved_u8"))

                # v6 metadata completeness and counts-only ratio policy.
                meta = compiled.metadata
                self.assertIsInstance(meta, dict)
                self.assertEqual(meta, build_metadata_dict(compiled))
                self.assertEqual(
                    meta,
                    build_metadata_dict(hdr, compiled.lowered, len(pkg)),
                )
                self.assertEqual(meta["schema"], "litenpu_v6_package_metadata_v1")
                self.assertEqual(meta["abi_version"], 6)
                self.assertEqual(meta["pkg_abi_version"], 6)
                self.assertEqual(meta["pkg_bytes"], len(pkg))
                self.assertEqual(meta["magic"], int(ps.PKG_V6_MAGIC))
                self.assertEqual(meta["num_layers"], len(parsed.steps))
                self.assertEqual(meta["num_steps"], len(parsed.steps))
                self.assertEqual(meta["source_op_count"], int(parsed.plan_header.source_op_count))
                self.assertEqual(meta["required_feature_mask"], int(parsed.required_features))
                self.assertEqual(meta["required_features"], HWFeature.format_expr(int(parsed.required_features)))
                self.assertEqual(meta["hw_geometry"]["tile_m"], cfg.tile_m)
                self.assertEqual(meta["hw_geometry"]["hash"], int(parsed.hw_geometry.hash))
                self.assertEqual(meta["num_io_bindings"], len(io_records))
                self.assertEqual(meta["io_record_count"], len(io_records))
                self.assertEqual(len(meta["io_records"]), len(io_records))
                self.assertEqual(len(meta["steps"]), len(parsed.steps))
                self.assertEqual(len(meta["layers"]), len(parsed.steps))
                self.assertEqual(len(meta["tensors"]), len(parsed.tensors))
                self.assertEqual(len(meta["buffers"]), len(parsed.buffers))
                self.assertEqual(len(meta["op_records"]), len(parsed.steps))
                self.assertEqual(meta["plan_stats"]["step_count"], len(parsed.steps))
                self.assertEqual(meta["plan_stats"]["reloc_count"], len(parsed.relocs))
                self.assertEqual(meta["plan_stats"]["waits_count"], int(parsed.plan_header.waits_count))
                self.assertEqual(meta["plan_stats"]["access_count"], int(parsed.plan_header.access_count))
                self.assertEqual(meta["plan_stats"]["template_count"], len(parsed.templates) // 64)
                self.assertEqual(meta["template_format"]["bytes"], 64)
                self.assertEqual(len(meta["sections"]), len(parsed.section_entries))
                self.assertIn("constants_header", meta)
                self.assertEqual(meta["constants_bytes"], len(parsed.constants))
                self.assertEqual(meta["diagnostics"]["schema_version"], 1)
                self.assertEqual(meta["diagnostics_summary"]["num_layers"], len(parsed.steps))
                self.assertTrue(meta["padded_op_stats"]["counts_only"])
                self.assertTrue(meta["constraints"]["metadata_only"])
                self.assertEqual(meta["constraints"]["feature_claims"], {"h1": False, "h2": False, "h3": False})
                self.assertEqual(_ratio_keys_in(meta), [])
                self.assertNotIn("channel_expansion", json.dumps(meta))
                self.assertNotIn("overlap_potential_ratio", meta)
                self.assertNotIn("overlap_ratio", meta)
                json.dumps(meta, allow_nan=False)
                validate_diagnostics(meta["diagnostics"])
                diagnostics_to_json(meta["diagnostics"])
                for io_item in (*meta["inputs"], *meta["outputs"]):
                    self.assertNotIn("channel_expansion", io_item)

    def test_cli_outputs_v6_package_header_and_metadata(self):
        onnx_path = self.onnx_paths["micro_gemm_odd_m1"]
        cfg = self.configs["micro_gemm_odd_m1"]
        pkg_path = self.work / "cli_micro.pkg.bin"
        hdr_path = self.work / "cli_micro.h"
        meta_path = self.work / "cli_micro.json"
        diag_path = self.work / "cli_micro_diag.json"
        for p in (pkg_path, hdr_path, meta_path, diag_path):
            if p.exists():
                p.unlink()

        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli_main([
                "--model", str(onnx_path),
                "--output", str(pkg_path),
                "--c-header", str(hdr_path),
                "--meta-json", str(meta_path),
                "--diagnostics-json", str(diag_path),
                "--quiet",
            ])
        self.assertEqual(rc, 0, err.getvalue())
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "")
        pkg = pkg_path.read_bytes()
        parsed = ps.parse_v6_package(
            pkg,
            expected_hw_geometry=ps.hw_geometry_from_hw_config(cfg),
            feature_mask=int(cfg.feature_mask),
        )
        self.assertEqual(parsed.header.abi_version, 6)
        parsed_packer = parse_package(pkg, hw_config=cfg)
        self.assertEqual(parsed_packer.plan_header, parsed.plan_header)

        header_text = hdr_path.read_text(encoding="utf-8")
        self.assertIn(f"#define LITENPU_MODEL_PKG_LEN          {len(pkg)}u", header_text)
        self.assertIn("#define LITENPU_MODEL_PKG_ABI_VERSION  6u", header_text)
        self.assertIn(f"#define LITENPU_MODEL_PKG_MAGIC        0x{int(ps.PKG_V6_MAGIC):08x}u", header_text)
        self.assertEqual(_extract_c_array_bytes(header_text, "litenpu_model_pkg"), pkg)
        self.assertNotIn("litenpu_pkg_header_t", header_text)
        self.assertNotIn("PackageHeader", header_text)

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["abi_version"], 6)
        self.assertEqual(meta["pkg_bytes"], len(pkg))
        self.assertEqual(meta["schema"], "litenpu_v6_package_metadata_v1")
        self.assertEqual(meta["graph_name"], self.compiled["micro_gemm_odd_m1"].lowered.graph_name)
        self.assertEqual(_ratio_keys_in(meta), [])
        self.assertEqual(meta["plan_stats"]["plan_bytes"], len(pkg))
        self.assertEqual(len(meta["sections"]), len(parsed.section_entries))
        self.assertEqual(len(meta["steps"]), len(parsed.steps))
        self.assertEqual(meta["steps"][0]["step_kind_name"], "COMPUTE_HW")
        self.assertIn("padded_op_stats", meta)
        self.assertIn("constraints", meta)
        self.assertIn("pass_diagnostics", meta)
        self.assertEqual(meta["diagnostics"]["schema_version"], 1)
        json.dumps(meta, allow_nan=False)

        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        self.assertEqual(validate_diagnostics(diag).to_dict(), diag)
        self.assertEqual(_ratio_keys_in(diag), [])
        self.assertTrue(diag["pure_hw_single_seg"])

        # Repeated CLI compile yields byte-identical v6 package/C header/metadata.
        pkg2 = self.work / "cli_micro_2.pkg.bin"
        hdr2 = self.work / "cli_micro_2.h"
        meta2 = self.work / "cli_micro_2.json"
        for p in (pkg2, hdr2, meta2):
            if p.exists():
                p.unlink()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc2 = cli_main([
                "--model", str(onnx_path),
                "--output", str(pkg2),
                "--c-header", str(hdr2),
                "--meta-json", str(meta2),
                "--quiet",
            ])
        self.assertEqual(rc2, 0)
        self.assertEqual(pkg2.read_bytes(), pkg)
        self.assertEqual(hdr2.read_bytes(), hdr_path.read_bytes())
        meta2_obj = json.loads(meta2.read_text(encoding="utf-8"))
        # Source path is recorded identically; strip path-sensitive source field for comparison.
        meta_cmp = dict(meta)
        meta2_cmp = dict(meta2_obj)
        meta_cmp.pop("source", None)
        meta2_cmp.pop("source", None)
        self.assertEqual(meta_cmp, meta2_cmp)

    def test_determinism_format_c_header_and_compile_result(self):
        proto_path = self.onnx_paths["micro_gemm_odd_m1"]
        cfg = self.configs["micro_gemm_odd_m1"]
        first = compile_onnx_to_package(str(proto_path), hw_config=cfg)
        second = compile_onnx_to_package(str(proto_path), hw_config=cfg)
        self.assertEqual(first.pkg_bytes, second.pkg_bytes)
        self.assertEqual(first.metadata, second.metadata)
        meta_proto = dict(self.compiled["micro_gemm_odd_m1"].metadata)
        meta_path = dict(first.metadata)
        meta_proto.pop("source", None)
        meta_path.pop("source", None)
        self.assertEqual(meta_path, meta_proto)

        parsed = parse_package(first.pkg_bytes, hw_config=cfg)
        headers = {
            format_c_header(first.pkg_bytes, first, symbol_name="litenpu_model_pkg"),
            format_c_header(first.pkg_bytes, first.lowered, symbol_name="litenpu_model_pkg"),
            format_c_header(first.pkg_bytes, parsed, symbol_name="litenpu_model_pkg"),
            format_c_header(first.pkg_bytes, symbol_name="litenpu_model_pkg"),
        }
        self.assertEqual(len(headers), 1)
        header_text = next(iter(headers))
        self.assertEqual(
            _extract_c_array_bytes(header_text, "litenpu_model_pkg"),
            first.pkg_bytes,
        )
        self.assertIn(f"#define LITENPU_MODEL_PKG_LEN          {len(first.pkg_bytes)}u", header_text)
        self.assertIn("#define LITENPU_MODEL_PKG_ABI_VERSION  6u", header_text)
        self.assertIn("#define LITENPU_MODEL_PKG_MAGIC", header_text)
        self.assertNotIn("litenpu_pkg_header_t", header_text)
        self.assertNotIn("LayerDesc", header_text)
        custom = format_c_header(first.pkg_bytes, first, symbol_name="custom_model_pkg")
        self.assertIn("static const uint8_t custom_model_pkg[", custom)
        self.assertEqual(_extract_c_array_bytes(custom, "custom_model_pkg"), first.pkg_bytes)

        forwarded = compile_onnx_to_package(
            str(proto_path),
            hw_config=cfg,
            output_pkg_path=self.work / "det.pkg.bin",
            output_c_header_path=self.work / "det.h",
            output_meta_json_path=self.work / "det.json",
        )
        self.assertEqual(forwarded.pkg_bytes, first.pkg_bytes)
        self.assertEqual(Path(forwarded.pkg_path).read_bytes(), first.pkg_bytes)
        self.assertEqual(Path(forwarded.c_header_path).read_text(encoding="utf-8"), header_text)
        self.assertEqual(json.loads(Path(forwarded.meta_json_path).read_text(encoding="utf-8")), first.metadata)
        self.assertEqual(forwarded.meta_json_path, str(self.work / "det.json"))

    def test_bad_abi_and_corruption_rejected_deterministically(self):
        valid = self.compiled["micro_gemm_odd_m1"].pkg_bytes
        cfg = self.configs["micro_gemm_odd_m1"]

        for abi in (0, 4, 5, 99, 0xFFFFFFFF):
            with self.subTest(abi_version=abi):
                minimal = struct.pack("<II", int(ps.PKG_V6_MAGIC), abi)
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(minimal)
                err = cm.exception
                self.assertIsInstance(err, ValueError)
                self.assertIsInstance(err, ps.PlanValidationError)
                self.assertEqual(err.code, int(ps.LP_ERR_BAD_ABI))
                self.assertEqual(err.code_name, "BAD_ABI")
                self.assertIn("BAD_ABI", str(err))
                self.assertIn("ABI version", str(err))
                self.assertEqual(int(err.details["abi_version"]), abi)
                self.assertEqual(int(err.details["expected_abi_version"]), 6)
                # Deterministic repeated rejection.
                with self.assertRaises(PackageParseError) as cm2:
                    parse_package(minimal)
                self.assertEqual((cm2.exception.code, str(cm2.exception)), (err.code, str(err)))

                # Full v6-shaped package with mutated ABI + corrupted payload: BAD_ABI must win.
                mutated = bytearray(valid)
                struct.pack_into("<I", mutated, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), abi)
                mutated[-1] ^= 0xFF
                with self.assertRaises(PackageParseError) as cm3:
                    parse_package(bytes(mutated))
                self.assertEqual(cm3.exception.code, int(ps.LP_ERR_BAD_ABI))
                self.assertEqual(cm3.exception.code_name, "BAD_ABI")

        # Minimal v6 header with correct ABI proceeds to header truncation (not BAD_ABI).
        with self.assertRaises(PackageParseError) as cm_trunc:
            parse_package(struct.pack("<II", int(ps.PKG_V6_MAGIC), 6))
        self.assertEqual(cm_trunc.exception.code, int(ps.LP_ERR_PKG_TRUNCATED))
        self.assertEqual(cm_trunc.exception.code_name, "PKG_TRUNCATED")

        # Bad magic is rejected as BAD_MAGIC before ABI/payload checks.
        with self.assertRaises(PackageParseError) as cm_magic:
            parse_package(struct.pack("<II", 0x12345678, 5))
        self.assertEqual(cm_magic.exception.code, int(ps.LP_ERR_BAD_MAGIC))
        self.assertEqual(cm_magic.exception.code_name, "BAD_MAGIC")

        # Corrupted payload / truncated package / wrong geometry and features cleanly rejected.
        corrupted = bytearray(valid)
        corrupted[-17] ^= 0x5A
        with self.assertRaises(PackageParseError) as cm_crc:
            parse_package(bytes(corrupted))
        self.assertEqual(cm_crc.exception.code, int(ps.LP_ERR_CRC_MISMATCH))
        self.assertEqual(cm_crc.exception.code_name, "CRC_MISMATCH")
        with self.assertRaises(PackageParseError) as cm_trunc2:
            parse_package(valid[:-64])
        self.assertEqual(cm_trunc2.exception.code, int(ps.LP_ERR_PKG_TRUNCATED))
        bad_cfg = HardwareConfig(features=cfg.features, tile_m=cfg.tile_m + 1)
        with self.assertRaises(PackageParseError) as cm_geom:
            parse_package(valid, hw_config=bad_cfg)
        self.assertEqual(cm_geom.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))
        valid_feat = self.compiled["micro_pointwise_dma_odd"].pkg_bytes
        with self.assertRaises(PackageParseError) as cm_feat:
            parse_package(valid_feat, feature_mask=int(HWFeature.CORE_BASE))
        self.assertEqual(cm_feat.exception.code, int(ps.LP_ERR_HW_CAPS_MISMATCH))

        # Independent oracle rejects v4/v5/unknown ABI deterministically too.
        for abi in (4, 5, 99):
            mutated = bytearray(valid)
            struct.pack_into("<I", mutated, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), abi)
            with self.assertRaises(ValueError) as cm_emu:
                GoldenTileEmulator(bytes(mutated))
            self.assertEqual(int(getattr(cm_emu.exception, "code", 0)), int(ps.LP_ERR_BAD_ABI))
            self.assertIn("ABI version", str(cm_emu.exception))

    def test_compute_layer_ops_supports_v6_inputs_and_no_v5_acceptance(self):
        compiled = self.compiled["micro_gemm_odd_m1"]
        cfg = self.configs["micro_gemm_odd_m1"]
        ops_desc = compute_layer_ops(compiled.lowered.layer_descs, tile_m=cfg.tile_m)
        self.assertEqual(compute_layer_ops(compiled), ops_desc)
        self.assertEqual(compute_layer_ops(compiled.parsed_package), ops_desc)
        self.assertEqual(compute_layer_ops(compiled.plan), ops_desc)
        self.assertEqual(
            set(ops_desc),
            {
                "logical_macs_per_inf",
                "logical_ops_per_inf",
                "padded_macs_per_inf",
                "padded_ops_per_inf",
                "logical_w4_macs_per_inf",
                "padded_w4_macs_per_inf",
            },
        )
        self.assertGreater(ops_desc["logical_macs_per_inf"], 0)
        self.assertGreaterEqual(ops_desc["padded_macs_per_inf"], ops_desc["logical_macs_per_inf"])
        self.assertEqual(_ratio_keys_in(ops_desc), [])

        # No legacy v5 packer serialization/parser acceptance remains in compiler module.
        packer_src = (_REPO_ROOT / "compiler" / "packer.py").read_text(encoding="utf-8")
        init_src = (_REPO_ROOT / "compiler" / "__init__.py").read_text(encoding="utf-8")
        for token in (
            "PackageHeader",
            "serialize_package",
            "package_trailer_layout",
            "pack_package_io_bindings",
            "LITENPU_PKG_ABI_VERSION_MIN",
        ):
            self.assertNotIn(token, packer_src)
            self.assertNotIn(token, init_src)
        self.assertFalse(hasattr(packer_mod, "serialize_package"))
        self.assertFalse(hasattr(packer_mod, "PackageHeader"))
        self.assertFalse(hasattr(sys.modules[packer_mod.__package__], "serialize_package"))

        # parse_package returns a single ParsedPackage (never a v5 tuple).
        parsed = parse_package(compiled.pkg_bytes, hw_config=cfg)
        self.assertIsInstance(parsed, ps.ParsedPackage)
        self.assertNotIsInstance(parsed, tuple)
        with self.assertRaises(TypeError):
            build_metadata_dict(object())


if __name__ == "__main__":
    unittest.main()
