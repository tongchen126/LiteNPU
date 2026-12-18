#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Read-only verification of the frozen Phase 3A v6 numpy-oracle golden corpus.

The golden corpus in `test/golden/` is frozen data generated from the v6
compiler package format and consumed by the independent v6 package-only
`GoldenTileEmulator`.  These tests:

* verify the manifest schema/version, composite oracle provenance SHA-256
  (covering `compiler/emulator.py` + private `compiler/emulator_math.py`),
  per-file oracle source hashes, byte sizes, and SHA-256 hashes of every
  frozen input/output file;
* re-run the current numpy oracle on the frozen inputs and require exact 0-ULP
  equality with the frozen output bytes;
* prove tampering (byte changes, manifest hash/runtime-state drift, missing
  files, unknown schema) is detected;
* prove verification is read-only and that the explicit re-freeze workflow is
  never triggered automatically (re-freeze only via
  `python3 test/golden/freeze_corpus.py --refreeze` in a dedicated commit).
"""

from __future__ import annotations

from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    LITENPU_PKG_ABI_VERSION,
    get_build_dir,
)
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from test.golden import freeze_corpus
from test.harness.models import build_parametric_gemm_onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
_GOLDEN_DIR = Path(__file__).resolve().parent / "golden"

_MANIFEST_SCHEMA = "litenpu_golden_corpus"
_MANIFEST_SCHEMA_VERSION = 1
_ORACLE_KIND = "numpy_golden_tile_emulator"
_ORACLE_MODULE = "litenpu.compiler.emulator"
_ORACLE_ENTRYPOINT = "GoldenTileEmulator"
_ORACLE_PACKAGE_ABI = 6
_ORACLE_SOURCE_REL = "compiler/emulator.py"
_ORACLE_SOURCE_RELS = ("compiler/emulator.py", "compiler/emulator_math.py")


class GoldenCorpusError(AssertionError):
    """Raised when the frozen golden corpus fails integrity or oracle checks."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _oracle_source_fingerprint(
    repo_root: Path,
    source_rels: tuple[str, ...] = _ORACLE_SOURCE_RELS,
) -> tuple[str, list[dict[str, str]]]:
    """Recompute composite oracle SHA-256 + per-file hashes (mirrors freeze_corpus.py)."""
    aggregate = hashlib.sha256()
    source_files: list[dict[str, str]] = []
    for rel in source_rels:
        data = (repo_root / rel).read_bytes()
        aggregate.update(rel.encode("utf-8"))
        aggregate.update(b"\x00")
        aggregate.update(data)
        aggregate.update(b"\x00")
        source_files.append({"path": rel, "sha256": _sha256_bytes(data)})
    return aggregate.hexdigest(), source_files


def _safe_corpus_member(corpus_dir: Path, rel: Any, *, label: str) -> Path:
    if not isinstance(rel, str) or not rel:
        raise GoldenCorpusError(f"{label}: expected non-empty relative file path.")
    rel_p = Path(rel)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise GoldenCorpusError(f"{label}: unsafe relative path {rel!r}.")
    return corpus_dir / rel_p


def _dtype_from_name(name: Any) -> np.dtype:
    if name == "int8":
        return np.dtype(np.int8)
    if name == "uint8":
        return np.dtype(np.uint8)
    raise GoldenCorpusError(f"Unsupported golden dtype {name!r}; expected int8/uint8.")


def _model_from_recipe(recipe: Any) -> object:
    if not isinstance(recipe, dict):
        raise GoldenCorpusError("model_recipe must be an object.")
    builder = recipe.get("builder")
    params = recipe.get("params")
    if builder != "test.harness.models.build_parametric_gemm_onnx" or not isinstance(params, dict):
        raise GoldenCorpusError(f"Unsupported frozen golden model recipe: {recipe!r}.")
    try:
        return build_parametric_gemm_onnx(**params)
    except Exception as exc:
        raise GoldenCorpusError(f"Failed to rebuild golden model from recipe: {exc}") from exc


def _load_manifest(corpus_dir: Path) -> dict:
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.is_file():
        raise GoldenCorpusError(f"Missing golden manifest: {manifest_path}.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise GoldenCorpusError(f"Invalid golden manifest JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise GoldenCorpusError("Golden manifest root must be a JSON object.")
    if manifest.get("schema") != _MANIFEST_SCHEMA:
        raise GoldenCorpusError(
            f"Unsupported golden manifest schema {manifest.get('schema')!r}; "
            f"expected {_MANIFEST_SCHEMA!r}."
        )
    if manifest.get("schema_version") != _MANIFEST_SCHEMA_VERSION:
        raise GoldenCorpusError(
            f"Unsupported golden manifest schema_version {manifest.get('schema_version')!r}; "
            f"expected {_MANIFEST_SCHEMA_VERSION}."
        )
    return manifest


def verify_golden_corpus(corpus_dir: Path | str = _GOLDEN_DIR) -> dict:
    """Verify golden corpus integrity + current numpy-oracle 0-ULP agreement (read-only)."""
    root = Path(corpus_dir)
    manifest = _load_manifest(root)

    if int(LITENPU_PKG_ABI_VERSION) != _ORACLE_PACKAGE_ABI:
        raise GoldenCorpusError(
            f"Golden corpus requires package ABI {_ORACLE_PACKAGE_ABI}, "
            f"compiler reports {int(LITENPU_PKG_ABI_VERSION)}."
        )
    oracle = manifest.get("oracle")
    if not isinstance(oracle, dict):
        raise GoldenCorpusError("Manifest missing oracle provenance object.")
    for key, expected in (
        ("kind", _ORACLE_KIND),
        ("module", _ORACLE_MODULE),
        ("entrypoint", _ORACLE_ENTRYPOINT),
        ("package_abi_version", _ORACLE_PACKAGE_ABI),
        ("source_path", _ORACLE_SOURCE_REL),
    ):
        if oracle.get(key) != expected:
            raise GoldenCorpusError(
                f"Golden oracle metadata {key!r}={oracle.get(key)!r} != expected {expected!r}."
            )
    if oracle.get("source_paths") != list(_ORACLE_SOURCE_RELS):
        raise GoldenCorpusError(
            f"Golden oracle source_paths {oracle.get('source_paths')!r} != expected "
            f"{list(_ORACLE_SOURCE_RELS)!r}."
        )
    source_files = oracle.get("source_files")
    if not isinstance(source_files, list):
        raise GoldenCorpusError("Manifest missing oracle source_files provenance list.")
    current_src_sha, current_source_files = _oracle_source_fingerprint(_REPO_ROOT)
    if [item.get("path") for item in source_files if isinstance(item, dict)] != list(_ORACLE_SOURCE_RELS):
        raise GoldenCorpusError(
            "Golden oracle source_files paths do not match required oracle source_paths."
        )
    for item, current in zip(source_files, current_source_files):
        if item.get("sha256") != current["sha256"]:
            raise GoldenCorpusError(
                "Golden oracle source SHA-256 drift: manifest "
                f"{current['path']} {item.get('sha256')!r} != current {current['sha256']!r}; "
                "intentional oracle changes require explicit re-freeze."
            )
    if oracle.get("source_sha256") != current_src_sha:
        raise GoldenCorpusError(
            "Golden oracle source SHA-256 drift: manifest "
            f"{oracle.get('source_sha256')!r} != current {current_src_sha!r}; "
            "intentional oracle changes require explicit re-freeze."
        )

    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise GoldenCorpusError("Golden manifest entries must be a non-empty list.")
    seen_ids: set[str] = set()
    checked_total = 0
    verified_entries: list[dict] = []

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise GoldenCorpusError(f"entries[{idx}] must be an object.")
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not entry_id:
            raise GoldenCorpusError(f"entries[{idx}] missing non-empty id.")
        if entry_id in seen_ids:
            raise GoldenCorpusError(f"Duplicate golden entry id {entry_id!r}.")
        seen_ids.add(entry_id)
        model_name = entry.get("model")
        if not isinstance(model_name, str) or not model_name:
            raise GoldenCorpusError(f"{entry_id}: missing model name.")
        features = entry.get("features")
        try:
            feat_mask = int(HWFeature.parse(features))
        except Exception as exc:
            raise GoldenCorpusError(f"{entry_id}: invalid features {features!r}: {exc}") from exc
        if int(entry.get("features_mask", -1)) != feat_mask:
            raise GoldenCorpusError(f"{entry_id}: features_mask does not match features {features!r}.")
        sample_meta = entry.get("sample")
        if not isinstance(sample_meta, dict) or "distribution" not in sample_meta or "seed" not in sample_meta:
            raise GoldenCorpusError(f"{entry_id}: missing sample distribution/seed metadata.")

        in_meta = entry.get("input")
        out_meta = entry.get("output")
        if not isinstance(in_meta, dict) or not isinstance(out_meta, dict):
            raise GoldenCorpusError(f"{entry_id}: missing input/output metadata.")
        in_path = _safe_corpus_member(root, in_meta.get("file"), label=f"{entry_id}.input")
        out_path = _safe_corpus_member(root, out_meta.get("file"), label=f"{entry_id}.output")
        if not in_path.is_file():
            raise GoldenCorpusError(f"{entry_id}: missing frozen input file {in_meta.get('file')!r}.")
        if not out_path.is_file():
            raise GoldenCorpusError(f"{entry_id}: missing frozen output file {out_meta.get('file')!r}.")
        input_bytes = in_path.read_bytes()
        output_bytes = out_path.read_bytes()
        if len(input_bytes) != int(in_meta.get("bytes", -1)):
            raise GoldenCorpusError(
                f"{entry_id}: frozen input size {len(input_bytes)} != manifest {in_meta.get('bytes')}."
            )
        if len(output_bytes) != int(out_meta.get("bytes", -1)):
            raise GoldenCorpusError(
                f"{entry_id}: frozen output size {len(output_bytes)} != manifest {out_meta.get('bytes')}."
            )
        if _sha256_bytes(input_bytes) != in_meta.get("sha256"):
            raise GoldenCorpusError(f"{entry_id}: frozen input SHA-256 mismatch.")
        if _sha256_bytes(output_bytes) != out_meta.get("sha256"):
            raise GoldenCorpusError(f"{entry_id}: frozen output SHA-256 mismatch (tampering detected).")
        if int(entry.get("checked_bytes", -1)) != len(output_bytes):
            raise GoldenCorpusError(
                f"{entry_id}: checked_bytes {entry.get('checked_bytes')} != output size {len(output_bytes)}."
            )
        in_dt = _dtype_from_name(in_meta.get("dtype"))
        out_dt = _dtype_from_name(out_meta.get("dtype"))
        in_shape = tuple(int(d) for d in in_meta.get("shape", ()))
        out_shape = tuple(int(d) for d in out_meta.get("shape", ()))
        if not in_shape or int(np.prod(in_shape)) * in_dt.itemsize != len(input_bytes):
            raise GoldenCorpusError(f"{entry_id}: input shape/dtype disagree with byte length.")
        if not out_shape or int(np.prod(out_shape)) * out_dt.itemsize != len(output_bytes):
            raise GoldenCorpusError(f"{entry_id}: output shape/dtype disagree with byte length.")

        model_proto = _model_from_recipe(entry.get("model_recipe"))
        cfg = HardwareConfig(features=HWFeature.parse(features))
        compiled = compile_onnx_to_package(model_proto, hw_config=cfg)
        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg)
        q_in = np.frombuffer(input_bytes, dtype=in_dt).reshape(in_shape).copy()
        got_arr = np.asarray(emu.run(q_in, max_k_chunk=65536), dtype=out_dt).reshape(-1)
        got_bytes = got_arr.view(np.uint8).tobytes()
        if got_bytes != output_bytes:
            n = min(len(got_bytes), len(output_bytes))
            diffs = [
                int(got_bytes[i]) - int(output_bytes[i])
                for i in range(n) if got_bytes[i] != output_bytes[i]
            ]
            raise GoldenCorpusError(
                f"{entry_id}: current numpy oracle output differs from frozen golden bytes (0-ULP violation): "
                f"got {len(got_bytes)}B vs frozen {len(output_bytes)}B, differing_bytes={len(diffs)}"
            )
        checked_total += len(output_bytes)
        verified_entries.append({
            "id": entry_id,
            "model": model_name,
            "sample": sample_meta.get("distribution"),
            "checked_bytes": len(output_bytes),
            "input_sha256": _sha256_bytes(input_bytes),
            "output_sha256": _sha256_bytes(output_bytes),
        })

    return {
        "corpus_id": manifest.get("corpus_id"),
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "entries_verified": len(verified_entries),
        "checked_bytes": checked_total,
        "oracle_source_sha256": current_src_sha,
        "oracle_source_files": current_source_files,
        "entries": verified_entries,
    }


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str, int]]:
    snap: dict[str, tuple[int, str, int]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[p.relative_to(root).as_posix()] = (int(st.st_size), _sha256_file(p), int(st.st_mtime_ns))
    return snap


class TestGoldenCorpus(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_root = get_build_dir("test_tmp") / "golden_corpus"
        self._tmp_root.mkdir(parents=True, exist_ok=True)

    def _copy_corpus(self) -> Path:
        dst = Path(tempfile.mkdtemp(prefix="corpus_", dir=str(self._tmp_root)))
        copied = dst / "golden"
        shutil.copytree(_GOLDEN_DIR, copied)
        return copied

    def test_manifest_provenance_and_frozen_oracle_equality(self) -> None:
        before = _snapshot_tree(_GOLDEN_DIR)
        summary = verify_golden_corpus(_GOLDEN_DIR)
        after = _snapshot_tree(_GOLDEN_DIR)
        self.assertEqual(before, after, "golden verification must be strictly read-only")
        self.assertGreaterEqual(summary["entries_verified"], 2)
        self.assertGreater(summary["checked_bytes"], 0)
        self.assertEqual(summary["schema_version"], _MANIFEST_SCHEMA_VERSION)
        manifest = json.loads((_GOLDEN_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], _MANIFEST_SCHEMA)
        self.assertEqual(manifest["oracle"]["kind"], _ORACLE_KIND)
        self.assertEqual(manifest["oracle"]["source_path"], _ORACLE_SOURCE_REL)
        self.assertEqual(_ORACLE_PACKAGE_ABI, 6)
        self.assertEqual(int(LITENPU_PKG_ABI_VERSION), _ORACLE_PACKAGE_ABI)
        self.assertEqual(int(manifest["oracle"]["package_abi_version"]), _ORACLE_PACKAGE_ABI)
        expected_sha, expected_files = _oracle_source_fingerprint(_REPO_ROOT)
        self.assertEqual(manifest["oracle"]["source_paths"], list(_ORACLE_SOURCE_RELS))
        self.assertEqual(manifest["oracle"]["source_files"], expected_files)
        self.assertEqual(manifest["oracle"]["source_sha256"], expected_sha)
        self.assertEqual(manifest["oracle"]["source_files"][0]["sha256"], _sha256_file(_REPO_ROOT / _ORACLE_SOURCE_REL))
        self.assertEqual(
            manifest["oracle"]["source_files"][1]["path"],
            "compiler/emulator_math.py",
        )
        self.assertIn("--refreeze", manifest["oracle"]["refreeze_command"])
        ids = {e["id"] for e in manifest["entries"]}
        self.assertIn("micro_gemm_odd_m1_uniform", ids)
        self.assertIn("micro_gemm_odd_m1_boundary", ids)
        for e in manifest["entries"]:
            self.assertGreater(int(e["checked_bytes"]), 0)
            self.assertEqual(e["model"], "micro_gemm_odd_m1")
            self.assertEqual(e["features"], "CORE_BASE")

    def test_tampered_output_bytes_detected_by_hash(self) -> None:
        corpus = self._copy_corpus()
        out_file = corpus / "outputs" / "micro_gemm_odd_m1_uniform.bin"
        raw = bytearray(out_file.read_bytes())
        raw[0] ^= 0x01
        out_file.write_bytes(bytes(raw))
        with self.assertRaises(GoldenCorpusError) as cm:
            verify_golden_corpus(corpus)
        self.assertIn("SHA-256 mismatch", str(cm.exception))

    def test_tampered_output_with_recomputed_manifest_hash_detected_by_oracle(self) -> None:
        corpus = self._copy_corpus()
        manifest_path = corpus / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out_file = corpus / "outputs" / "micro_gemm_odd_m1_uniform.bin"
        raw = bytearray(out_file.read_bytes())
        raw[0] ^= 0x01
        tampered = bytes(raw)
        out_file.write_bytes(tampered)
        entry = next(e for e in manifest["entries"] if e["id"] == "micro_gemm_odd_m1_uniform")
        entry["output"]["sha256"] = _sha256_bytes(tampered)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(GoldenCorpusError) as cm:
            verify_golden_corpus(corpus)
        self.assertIn("0-ULP", str(cm.exception))

    def test_tampered_oracle_helper_source_provenance_detected(self) -> None:
        corpus = self._copy_corpus()
        manifest_path = corpus / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["oracle"]["source_files"][1]["sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(GoldenCorpusError) as cm:
            verify_golden_corpus(corpus)
        self.assertIn("Golden oracle source SHA-256 drift", str(cm.exception))
        self.assertIn("compiler/emulator_math.py", str(cm.exception))

        corpus2 = self._copy_corpus()
        manifest_path2 = corpus2 / "manifest.json"
        manifest2 = json.loads(manifest_path2.read_text(encoding="utf-8"))
        manifest2["oracle"]["source_paths"] = ["compiler/emulator.py"]
        manifest_path2.write_text(json.dumps(manifest2, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(GoldenCorpusError) as cm2:
            verify_golden_corpus(corpus2)
        self.assertIn("source_paths", str(cm2.exception))

    def test_tampered_input_and_manifest_provenance_detected(self) -> None:
        corpus = self._copy_corpus()
        in_file = corpus / "inputs" / "micro_gemm_odd_m1_boundary.bin"
        raw = bytearray(in_file.read_bytes())
        raw[0] ^= 0x80
        in_file.write_bytes(bytes(raw))
        with self.assertRaises(GoldenCorpusError) as cm:
            verify_golden_corpus(corpus)
        self.assertIn("input SHA-256 mismatch", str(cm.exception))

        corpus2 = self._copy_corpus()
        manifest_path = corpus2 / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["oracle"]["source_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(GoldenCorpusError) as cm2:
            verify_golden_corpus(corpus2)
        self.assertIn("oracle source SHA-256 drift", str(cm2.exception))

    def test_missing_file_and_bad_schema_detected(self) -> None:
        corpus = self._copy_corpus()
        (corpus / "outputs" / "micro_gemm_odd_m1_boundary.bin").unlink()
        with self.assertRaises(GoldenCorpusError) as cm:
            verify_golden_corpus(corpus)
        self.assertIn("missing frozen output file", str(cm.exception))

        corpus2 = self._copy_corpus()
        manifest_path = corpus2 / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["schema_version"] = 999
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(GoldenCorpusError) as cm2:
            verify_golden_corpus(corpus2)
        self.assertIn("schema_version", str(cm2.exception))

    def test_tampered_manifest_package_abi_detected(self) -> None:
        corpus = self._copy_corpus()
        manifest_path = corpus / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["oracle"]["package_abi_version"] = 5
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(GoldenCorpusError) as cm:
            verify_golden_corpus(corpus)
        self.assertIn("package_abi_version", str(cm.exception))

    def test_no_auto_refreeze_without_explicit_flag(self) -> None:
        before = _snapshot_tree(_GOLDEN_DIR)
        err = io.StringIO()
        with redirect_stderr(err):
            rc = freeze_corpus.main([])
        self.assertNotEqual(rc, 0)
        self.assertIn("--refreeze", err.getvalue())
        after = _snapshot_tree(_GOLDEN_DIR)
        self.assertEqual(before, after, "refusal path must not modify frozen golden corpus")

    def test_no_onnx_or_pkg_bin_blobs_in_frozen_corpus(self) -> None:
        for p in _GOLDEN_DIR.rglob("*"):
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix.lower(), (".onnx", ".pkg", ".so", ".o"))
            self.assertFalse(p.name.endswith(".pkg.bin"), f"package blob must not be committed: {p.name}")


if __name__ == "__main__":
    unittest.main()
