#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 WP4 tests: compiler CLI `--strict-hw` and deterministic diagnostics JSON output."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest

import onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir
from litenpu.compiler.cli import main as cli_main
from litenpu.compiler.compiler_diagnostics import (
    COMPILE_ERROR_EXIT_CODE,
    STRICT_HW_EXIT_CODE,
)
from litenpu.compiler.diagnostics import validate_diagnostics


_RATIO_KEYS = frozenset({
    "effective_ratio", "padded_ratio", "padding_ratio", "padded_to_effective_ratio",
    "effective_row_ratio", "nk_padded_ratio", "raw_onnx_ratio", "padded_to_effective_ratio",
    "ratio", "ratios", "padding_factor",
})


def _ratio_keys_in(obj, prefix=""):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if str(k).lower() in _RATIO_KEYS or str(k).lower().endswith("_ratio"):
                found.append(path)
            found.extend(_ratio_keys_in(v, path))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_ratio_keys_in(v, f"{prefix}[{i}]"))
    return found


def _load_harness_models():
    try:
        from test.harness import models as hm  # type: ignore
        return hm
    except Exception:
        pass
    stubs = (
        ("litenpu.bench", _REPO_ROOT / "bench"),
        ("litenpu.bench.fixtures", _REPO_ROOT / "bench" / "fixtures"),
        ("litenpu.bench.fixtures.mnist", _REPO_ROOT / "bench" / "fixtures" / "mnist"),
        ("test.harness", _REPO_ROOT / "test" / "harness"),
    )
    original = {name: sys.modules.get(name) for name, _path in stubs}
    for name, path in stubs:
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(path)]
            sys.modules[name] = pkg
    mod_name = "test.harness.models"
    spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / "test" / "harness" / "models.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load test.harness.models")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        prefixes = tuple(name for name, _path in stubs)
        for key in list(sys.modules):
            if key == mod_name:
                continue
            if any(key == pfx or key.startswith(pfx + ".") for pfx in prefixes):
                if key in original and original[key] is not None:
                    sys.modules[key] = original[key]
                else:
                    sys.modules.pop(key, None)
        if "test.harness.models" not in original:
            sys.modules.pop(mod_name, None)
    return mod


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(argv)
    return int(rc), out.getvalue(), err.getvalue()


class StrictHwCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P4", "WP4", "test_strict_hw_cli")
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.hm = _load_harness_models()
        catalog = cls.hm.get_model_catalog()

        cls.odd_m1 = cls.work / "micro_gemm_odd_m1.onnx"
        onnx.save(catalog["micro_gemm_odd_m1"].build_fn(cls.work), cls.odd_m1)

        cls.pointwise = cls.work / "micro_pointwise_dma_odd.onnx"
        onnx.save(catalog["micro_pointwise_dma_odd"].build_fn(cls.work), cls.pointwise)

        cls.w4 = cls.work / "micro_w4_group.onnx"
        onnx.save(
            cls.hm.build_parametric_gemm_onnx(
                m_rows=1, k_cols=48, n_cols=32, hidden_dim=0,
                w_bits=4, group_size=16, seed=77,
            ),
            cls.w4,
        )

    def _clean(self, *paths: Path) -> None:
        for path in paths:
            if path.exists():
                path.unlink()

    def test_cli_help_lists_new_flags(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(_REPO_ROOT) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        proc = subprocess.run(
            [sys.executable, "-m", "litenpu.compiler.cli", "--help"],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in (
            "--strict-hw", "--diagnostics-json", "--json-diagnostics",
            "--c-header", "--meta-json", "--features", "--hw-dir",
        ):
            self.assertIn(flag, proc.stdout)
        self.assertIn("schema-v1", proc.stdout)

    def test_cli_strict_hw_positive_and_deterministic_diagnostics(self):
        pkg1 = self.work / "strict_positive_1.bin"
        diag1 = self.work / "strict_positive_1.json"
        pkg2 = self.work / "strict_positive_2.bin"
        diag2 = self.work / "strict_positive_2.json"
        self._clean(pkg1, diag1, pkg2, diag2)

        rc, out, err = _run_cli([
            "--model", str(self.odd_m1),
            "--output", str(pkg1),
            "--strict-hw",
            "--diagnostics-json", str(diag1),
            "--quiet",
        ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(out, "")
        self.assertTrue(pkg1.is_file())
        self.assertGreater(pkg1.stat().st_size, 0)
        self.assertTrue(diag1.is_file())

        text = diag1.read_text(encoding="utf-8")
        data = json.loads(text)
        self.assertEqual(validate_diagnostics(data).to_dict(), data)
        self.assertTrue(data["pure_hw_single_seg"])
        self.assertEqual(data["strict_hw_violations"], [])
        self.assertEqual(_ratio_keys_in(data), [])
        self.assertNotIn("effective_ratio", text)
        self.assertNotIn("padded_ratio", text)
        self.assertEqual(text.strip(), json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
        for layer in data["layers"]:
            self.assertEqual(layer["exec_class"], "pure_hw")
            self.assertTrue(layer["pure_hw_single_seg"])
            self.assertEqual(layer["reason_code"], "hw_accelerated")
        stats = data["padded_op_stats"]
        self.assertTrue(stats["counts_only"])
        self.assertGreater(stats["logical_ops"], 0)
        self.assertGreater(stats["effective_row_ops"], 0)
        self.assertGreater(stats["nk_padded_ops"], 0)
        self.assertGreater(stats["padded_ops"], 0)
        self.assertGreater(stats["raw_onnx_ops"], 0)
        self.assertGreater(stats["padded_ops"], stats["effective_row_ops"])
        self.assertEqual(stats["layers"][0]["m_effective"], 1)
        self.assertGreater(stats["layers"][0]["m_padded"], 1)
        self.assertTrue(data["constraints"]["metadata_only"])
        self.assertEqual(data["constraints"]["feature_claims"], {"h1": False, "h2": False, "h3": False})
        self.assertIn("pass_diagnostics", data)

        # Second run produces byte-identical deterministic JSON diagnostics.
        rc2, _out2, err2 = _run_cli([
            "--model", str(self.odd_m1),
            "--output", str(pkg2),
            "--strict-hw",
            "--diagnostics-json", str(diag2),
            "--quiet",
        ])
        self.assertEqual(rc2, 0, err2)
        self.assertEqual(diag1.read_bytes(), diag2.read_bytes())

        # --json-diagnostics prints parseable validated JSON to stdout.
        pkg3 = self.work / "strict_positive_3.bin"
        self._clean(pkg3)
        rc3, out3, err3 = _run_cli([
            "--model", str(self.odd_m1),
            "--output", str(pkg3),
            "--strict-hw",
            "--json-diagnostics",
            "--quiet",
        ])
        self.assertEqual(rc3, 0, err3)
        self.assertTrue(pkg3.is_file())
        parsed = json.loads(out3)
        self.assertEqual(validate_diagnostics(parsed).to_dict(), parsed)
        self.assertEqual(parsed, data)

        # Existing --c-header / --meta-json flags remain compatible.
        pkg_legacy = self.work / "legacy_cli.bin"
        hdr_legacy = self.work / "legacy_cli.h"
        meta_legacy = self.work / "legacy_cli.json"
        self._clean(pkg_legacy, hdr_legacy, meta_legacy)
        rc4, _out4, err4 = _run_cli([
            "--model", str(self.odd_m1),
            "--output", str(pkg_legacy),
            "--c-header", str(hdr_legacy),
            "--meta-json", str(meta_legacy),
            "--quiet",
        ])
        self.assertEqual(rc4, 0, err4)
        self.assertTrue(pkg_legacy.is_file())
        self.assertTrue(hdr_legacy.is_file())
        self.assertTrue(meta_legacy.is_file())
        self.assertEqual(json.loads(meta_legacy.read_text(encoding="utf-8"))["pkg_bytes"],
                         pkg_legacy.stat().st_size)

    def test_cli_strict_hw_negative_missing_feature_deterministic_nonzero(self):
        pkg = self.work / "strict_negative.bin"
        diag1 = self.work / "strict_negative_1.json"
        diag2 = self.work / "strict_negative_2.json"
        self._clean(pkg, diag1, diag2)

        rc, out, err = _run_cli([
            "--model", str(self.pointwise),
            "--output", str(pkg),
            "--features", "CORE_BASE",
            "--strict-hw",
            "--diagnostics-json", str(diag1),
            "--quiet",
        ])
        self.assertNotEqual(rc, 0)
        self.assertEqual(rc, STRICT_HW_EXIT_CODE)
        self.assertEqual(out, "")
        self.assertFalse(pkg.exists(), "strict-hw failure must not write model package")
        self.assertTrue(diag1.is_file())
        self.assertNotIn("Traceback", err)
        err_payload = json.loads(err.strip().splitlines()[0])
        self.assertTrue(err_payload["error"])
        self.assertTrue(err_payload["strict_hw"])
        self.assertIn(err_payload["code"], {"UNSUPPORTED_OP", "UNSUPPORTED_DTYPE", "HW_CAPS_MISMATCH"})
        self.assertTrue(err_payload["violations"])
        self.assertIn("missing_hw_feature:POINTWISE", {v["reason_code"] for v in err_payload["violations"]})

        data = json.loads(diag1.read_text(encoding="utf-8"))
        self.assertEqual(validate_diagnostics(data).to_dict(), data)
        self.assertEqual(_ratio_keys_in(data), [])
        self.assertFalse(data["pure_hw_single_seg"])
        self.assertTrue(data["strict_hw_violations"])
        reasons = {v["reason_code"] for v in data["strict_hw_violations"]}
        self.assertIn("missing_hw_feature:POINTWISE", reasons)
        for layer in data["layers"]:
            if layer["exec_class"] != "pure_hw":
                self.assertTrue(layer["reason_code"])
                self.assertTrue(layer["fallback_reason"])
                self.assertTrue(layer["reason"])
        # Text reports clear reason codes and no derived ratio keys.
        for token in ("missing_hw_feature:POINTWISE", "UNSUPPORTED_OP", "HW_CAPS_MISMATCH"):
            self.assertIn(token, err)

        # Deterministic nonzero exit and identical diagnostics on repeated invocation.
        rc2, out2, err2 = _run_cli([
            "--model", str(self.pointwise),
            "--output", str(self.work / "strict_negative_2.bin"),
            "--features", "CORE_BASE",
            "--strict-hw",
            "--diagnostics-json", str(diag2),
            "--quiet",
        ])
        self.assertEqual((rc2, out2, err2), (rc, out, err))
        self.assertEqual(diag1.read_bytes(), diag2.read_bytes())
        self.assertFalse((self.work / "strict_negative_2.bin").exists())

    def test_cli_non_strict_allows_fallback_with_explicit_reasons(self):
        pkg = self.work / "nonstrict_fallback.bin"
        diag = self.work / "nonstrict_fallback.json"
        self._clean(pkg, diag)
        rc, out, err = _run_cli([
            "--model", str(self.pointwise),
            "--output", str(pkg),
            "--features", "CORE_BASE",
            "--diagnostics-json", str(diag),
            "--quiet",
        ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(out, "")
        self.assertTrue(pkg.is_file())
        self.assertTrue(diag.is_file())
        data = json.loads(diag.read_text(encoding="utf-8"))
        self.assertEqual(validate_diagnostics(data).to_dict(), data)
        self.assertNotIn("strict_hw_violations", data)
        self.assertFalse(data["pure_hw_single_seg"])
        non_pure = [l for l in data["layers"] if l["exec_class"] != "pure_hw"]
        self.assertTrue(non_pure)
        for layer in non_pure:
            self.assertTrue(layer["reason"])
            self.assertTrue(layer["reason_code"])
            self.assertIsNotNone(layer["fallback_reason"])
        self.assertGreater(data["padded_op_stats"]["raw_onnx_ops"], 0)
        self.assertEqual(_ratio_keys_in(data), [])
        self.assertIn("PLAN_HAS_CPU_FALLBACK", data["constraints"]["counts"])

    def test_cli_strict_rejects_unsupported_dtype_and_geometry(self):
        # Geometry mismatch rejected deterministically before compilation.
        pkg_geo = self.work / "strict_geometry.bin"
        self._clean(pkg_geo)
        rc_geo, out_geo, err_geo = _run_cli([
            "--model", str(self.odd_m1),
            "--output", str(pkg_geo),
            "--tile-k", "15",
            "--simd-k", "8",
            "--strict-hw",
            "--quiet",
        ])
        self.assertNotEqual(rc_geo, 0)
        self.assertEqual(rc_geo, COMPILE_ERROR_EXIT_CODE)
        self.assertFalse(pkg_geo.exists())
        err_payload = json.loads(err_geo.strip().splitlines()[0])
        self.assertEqual(err_payload["code"], "HW_CAPS_MISMATCH")
        self.assertEqual(err_payload["reason_code"], "HW_CAPS_MISMATCH")
        self.assertNotIn("Traceback", err_geo)

        # W4 model on CNN (no LOWBIT) is a strict-hw dtype/feature rejection.
        pkg_w4 = self.work / "strict_w4.bin"
        diag_w4 = self.work / "strict_w4.json"
        self._clean(pkg_w4, diag_w4)
        rc_w4, _out_w4, err_w4 = _run_cli([
            "--model", str(self.w4),
            "--output", str(pkg_w4),
            "--features", "CNN",
            "--strict-hw",
            "--diagnostics-json", str(diag_w4),
            "--quiet",
        ])
        self.assertNotEqual(rc_w4, 0)
        self.assertFalse(pkg_w4.exists())
        self.assertTrue(diag_w4.is_file())
        w4_data = json.loads(diag_w4.read_text(encoding="utf-8"))
        self.assertEqual(validate_diagnostics(w4_data).to_dict(), w4_data)
        self.assertTrue(w4_data["strict_hw_violations"])
        violation = w4_data["strict_hw_violations"][0]
        self.assertIn(violation["structured_code"], {"HW_CAPS_MISMATCH", "UNSUPPORTED_DTYPE", "UNSUPPORTED_OP"})
        self.assertTrue(
            "LOWBIT" in violation["reason_code"] or "unsupported_dtype" in violation["reason_code"]
        )
        if "LOWBIT" in violation["reason_code"]:
            self.assertIn("LOWBIT", err_w4)
        self.assertNotIn("Traceback", err_w4)


if __name__ == "__main__":
    unittest.main()
