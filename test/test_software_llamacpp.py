#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit tests for the pure-stdlib ``software/llamacpp/`` orchestration package."""

from __future__ import annotations

import ast
import ctypes
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from software.llamacpp import (
    GgufMetadata,
    LitenpuMonitorCore,
    LitenpuMonitorDeviceDesc,
    LitenpuMonitorInfo,
    LitenpuMonitorSnapshot,
    NpuDeviceInfo,
    build_int_range_regex,
    build_launch_plan,
    compute_layer_partitions,
    compute_tensor_split,
    discover_artifacts,
    discover_npu_devices,
    format_launch_plan,
    get_build_dir,
    get_repo_root,
    inspect_gguf_metadata,
    parse_uri_list,
    run_launch_plan,
    split_passthrough_args,
    validate_device_uri,
)
from software.llamacpp import chat as llamacpp_chat
from software.llamacpp import serve as llamacpp_serve


REPO_ROOT = get_repo_root()
LLAMACPP_PKG_DIR = REPO_ROOT / "software" / "llamacpp"

# GGUF type codes matching the GGUF v2/v3 binary specification
_GGUF_UINT8 = 0
_GGUF_INT8 = 1
_GGUF_UINT16 = 2
_GGUF_INT16 = 3
_GGUF_UINT32 = 4
_GGUF_INT32 = 5
_GGUF_FLOAT32 = 6
_GGUF_BOOL = 7
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_UINT64 = 10
_GGUF_INT64 = 11
_GGUF_FLOAT64 = 12


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_value(vtype: int, value: object) -> bytes:
    if vtype == _GGUF_UINT8:
        return struct.pack("<B", int(value))
    if vtype == _GGUF_INT8:
        return struct.pack("<b", int(value))
    if vtype == _GGUF_UINT16:
        return struct.pack("<H", int(value))
    if vtype == _GGUF_INT16:
        return struct.pack("<h", int(value))
    if vtype == _GGUF_UINT32:
        return struct.pack("<I", int(value))
    if vtype == _GGUF_INT32:
        return struct.pack("<i", int(value))
    if vtype == _GGUF_FLOAT32:
        return struct.pack("<f", float(value))
    if vtype == _GGUF_BOOL:
        return struct.pack("<B", 1 if value else 0)
    if vtype == _GGUF_UINT64:
        return struct.pack("<Q", int(value))
    if vtype == _GGUF_INT64:
        return struct.pack("<q", int(value))
    if vtype == _GGUF_FLOAT64:
        return struct.pack("<d", float(value))
    if vtype == _GGUF_STRING:
        return _pack_gguf_str(str(value))
    if vtype == _GGUF_ARRAY:
        elem_type, items = value  # type: ignore[misc]
        buf = bytearray(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            buf.extend(_pack_gguf_value(elem_type, item))
        return bytes(buf)
    raise AssertionError(f"Unsupported test GGUF type: {vtype}")


def _write_synthetic_gguf(
    path: Path,
    kvs: list[tuple[str, int, object]],
    *,
    version: int = 3,
    tensor_count: int = 4,
    trailing_bytes: bytes = b"\xaa" * 64,
) -> Path:
    buf = bytearray()
    buf.extend(struct.pack("<4sIQQ", b"GGUF", version, tensor_count, len(kvs)))
    for key, vtype, val in kvs:
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(_pack_gguf_value(vtype, val))
    buf.extend(trailing_bytes)
    path.write_bytes(bytes(buf))
    return path


def _extract_ot_rules(argv: list[str]) -> list[str]:
    rules: list[str] = []
    for idx, tok in enumerate(argv):
        if tok == "-ot" and idx + 1 < len(argv):
            rules.append(argv[idx + 1])
    return rules


def _env_without_pythonpath() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return env


class TestIsolationAndHygiene(unittest.TestCase):
    """Verify strict stdlib-only isolation and zero hardcoded absolute paths."""

    def test_ast_pure_stdlib_imports_only(self) -> None:
        forbidden_roots = {
            "numpy",
            "onnx",
            "onnxruntime",
            "fastapi",
            "uvicorn",
            "pydantic",
            "torch",
            "litenpu",
            "software",
        }
        allowed_local_fallback = {"launcher"}
        stdlib_names = set(sys.stdlib_module_names)

        py_files = sorted(LLAMACPP_PKG_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 4)

        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".", 1)[0]
                        self.assertNotIn(root_mod, forbidden_roots, msg=f"{py_file}: {alias.name}")
                        self.assertIn(
                            root_mod,
                            stdlib_names | allowed_local_fallback,
                            msg=f"{py_file} imports non-stdlib module {alias.name!r}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    root_mod = (node.module or "").split(".", 1)[0]
                    self.assertNotIn(root_mod, forbidden_roots, msg=f"{py_file}: {node.module}")
                    self.assertIn(
                        root_mod,
                        stdlib_names | allowed_local_fallback,
                        msg=f"{py_file} imports non-stdlib module {node.module!r}",
                    )

    def test_runtime_subprocess_imports_zero_heavy_deps(self) -> None:
        probe = (
            "import sys; "
            "sys.path.insert(0, 'software/llamacpp'); "
            "import launcher, chat, serve; "
            "bad = [m for m in ('numpy','onnx','onnxruntime','fastapi','uvicorn',"
            "'litenpu.common','software.llm') if m in sys.modules]; "
            "assert not bad, f'Forbidden modules loaded: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            env=_env_without_pythonpath(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_zero_hardcoded_absolute_paths_in_package(self) -> None:
        abs_path_re = re.compile(
            r"(?:^|[\s'\"=(:])(/(?:root|home|Users|opt|usr|var|tmp|etc|mnt|srv)/[^\s'\")]*)"
        )
        for path in sorted(LLAMACPP_PKG_DIR.iterdir()):
            if path.is_file() and path.suffix in (".py", ".md"):
                content = path.read_text(encoding="utf-8")
                matches = abs_path_re.findall(content)
                self.assertEqual(
                    matches,
                    [],
                    msg=f"Hardcoded absolute path found in {path.name}: {matches}",
                )


class TestMonitorCtypesAbi(unittest.TestCase):
    """Verify exact C ABI struct sizes and offsets for ``litenpu_monitor.h``."""

    def test_monitor_struct_sizes_and_offsets(self) -> None:
        self.assertEqual(ctypes.sizeof(LitenpuMonitorDeviceDesc), 80)
        self.assertEqual(ctypes.sizeof(LitenpuMonitorInfo), 168)
        self.assertEqual(LitenpuMonitorInfo.mem_total_bytes.offset, 152)
        self.assertEqual(LitenpuMonitorInfo.onchip_total_bytes.offset, 160)
        self.assertEqual(ctypes.sizeof(LitenpuMonitorCore), 56)
        self.assertEqual(ctypes.sizeof(LitenpuMonitorSnapshot), 544)
        self.assertEqual(LitenpuMonitorSnapshot.mem_free_bytes.offset, 24)
        self.assertEqual(LitenpuMonitorSnapshot.cores.offset, 96)

    def test_monitor_struct_sizes_match_host_gcc(self) -> None:
        gcc = shutil.which("gcc")
        header = REPO_ROOT / "driver" / "include" / "litenpu_monitor.h"
        if not gcc or not header.is_file():
            self.skipTest("gcc or driver/include/litenpu_monitor.h not available")

        c_src = """
        #include <stdio.h>
        #include <stddef.h>
        #include "litenpu_monitor.h"
        int main(void) {
            printf("%zu %zu %zu %zu %zu %zu %zu %zu\\n",
                sizeof(litenpu_monitor_device_desc_t),
                sizeof(litenpu_monitor_info_t),
                offsetof(litenpu_monitor_info_t, mem_total_bytes),
                offsetof(litenpu_monitor_info_t, onchip_total_bytes),
                sizeof(litenpu_monitor_core_t),
                sizeof(litenpu_monitor_snapshot_t),
                offsetof(litenpu_monitor_snapshot_t, mem_free_bytes),
                offsetof(litenpu_monitor_snapshot_t, cores));
            return 0;
        }
        """
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "abi_probe.c"
            bin_path = Path(td) / "abi_probe"
            c_path.write_text(c_src, encoding="utf-8")
            subprocess.run(
                [gcc, "-I", str(REPO_ROOT / "driver" / "include"), str(c_path), "-o", str(bin_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            out = subprocess.check_output([str(bin_path)], text=True).strip()
            vals = [int(x) for x in out.split()]

        self.assertEqual(
            vals,
            [
                ctypes.sizeof(LitenpuMonitorDeviceDesc),
                ctypes.sizeof(LitenpuMonitorInfo),
                LitenpuMonitorInfo.mem_total_bytes.offset,
                LitenpuMonitorInfo.onchip_total_bytes.offset,
                ctypes.sizeof(LitenpuMonitorCore),
                ctypes.sizeof(LitenpuMonitorSnapshot),
                LitenpuMonitorSnapshot.mem_free_bytes.offset,
                LitenpuMonitorSnapshot.cores.offset,
            ],
        )


class TestDiscoveryAndUris(unittest.TestCase):
    """Test URI validation, env precedence, artifact discovery, and live monitor smoke."""

    def test_uri_validation_and_list_parsing(self) -> None:
        self.assertEqual(validate_device_uri("npu://0"), "npu://0")
        self.assertEqual(validate_device_uri("baremetal://0"), "baremetal://0")
        self.assertEqual(validate_device_uri("mock://2"), "mock://2")
        self.assertEqual(parse_uri_list("npu://0, npu://1"), ["npu://0", "npu://1"])

        for bad in ("", "   ", "cuda://0", "pcie://0", "file://npu0"):
            with self.assertRaises(ValueError):
                validate_device_uri(bad)

    def test_explicit_mock_and_env_precedence(self) -> None:
        devs = discover_npu_devices(uri="mock://2,mock://4", env={})
        self.assertEqual(len(devs), 2)
        self.assertEqual([d.uri for d in devs], ["mock://2", "mock://4"])
        self.assertEqual([d.ggml_device_name for d in devs], ["LiteNPU0", "LiteNPU1"])
        self.assertEqual([d.moe_buft_name for d in devs], ["LiteNPU0_MoE", "LiteNPU1_MoE"])
        self.assertEqual([d.mem_total_bytes for d in devs], [0, 0])

        devs_env = discover_npu_devices(
            env={"LITENPU_HW_URI": "mock://1", "LITENPU_DEVICE_URI": "mock://9"}
        )
        self.assertEqual([d.uri for d in devs_env], ["mock://1"])

        devs_fallback = discover_npu_devices(env={"LITENPU_DEVICE_URI": "mock://3"})
        self.assertEqual([d.uri for d in devs_fallback], ["mock://3"])

    def test_artifact_discovery_mock_vs_prod_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            (bdir / "driver_prod").mkdir()
            (bdir / "driver_prod" / "liblitenpu.so").write_bytes(b"")
            (bdir / "ggml_litenpu_prod").mkdir()
            (bdir / "ggml_litenpu_prod" / "libggml-litenpu.so").write_bytes(b"")
            (bdir / "driver_mock").mkdir()
            (bdir / "driver_mock" / "liblitenpu.so").write_bytes(b"")
            (bdir / "ggml_litenpu_mock").mkdir()
            (bdir / "ggml_litenpu_mock" / "libggml-litenpu.so").write_bytes(b"")

            art_prod = discover_artifacts(is_mock=False, build_dir=bdir, env={})
            self.assertEqual(art_prod.driver_dir, bdir / "driver_prod")
            self.assertEqual(art_prod.plugin_dir, bdir / "ggml_litenpu_prod")

            art_mock = discover_artifacts(is_mock=True, build_dir=bdir, env={})
            self.assertEqual(art_mock.driver_dir, bdir / "driver_mock")
            self.assertEqual(art_mock.plugin_dir, bdir / "ggml_litenpu_mock")

            # Fallback to cmake / driver dirs when prod dirs are absent
            (bdir / "driver_prod" / "liblitenpu.so").unlink()
            (bdir / "ggml_litenpu_prod" / "libggml-litenpu.so").unlink()
            (bdir / "driver").mkdir()
            (bdir / "driver" / "liblitenpu.so").write_bytes(b"")
            (bdir / "ggml_litenpu_cmake").mkdir()
            (bdir / "ggml_litenpu_cmake" / "libggml-litenpu.so").write_bytes(b"")

            art_fb = discover_artifacts(is_mock=False, build_dir=bdir, env={})
            self.assertEqual(art_fb.driver_dir, bdir / "driver")
            self.assertEqual(art_fb.plugin_dir, bdir / "ggml_litenpu_cmake")

    def test_live_monitor_discovery_smoke_when_driver_built(self) -> None:
        build_dir = get_build_dir()
        driver_so = build_dir / "driver_prod" / "liblitenpu.so"
        if not driver_so.is_file():
            self.skipTest("build/driver_prod/liblitenpu.so not built")

        devices = discover_npu_devices(driver_dir=driver_so.parent, env={})
        self.assertIsInstance(devices, list)
        for idx, dev in enumerate(devices):
            self.assertTrue(dev.uri.startswith("npu://"), msg=dev.uri)
            self.assertEqual(dev.ggml_device_name, f"LiteNPU{idx}")
            self.assertEqual(dev.moe_buft_name, f"LiteNPU{idx}_MoE")
            self.assertGreaterEqual(dev.mem_total_bytes, 0)
            self.assertGreaterEqual(dev.mem_free_bytes, 0)


class TestGgufInspector(unittest.TestCase):
    """Test pure-stdlib GGUF v2/v3 metadata parsing."""

    def test_dense_gguf_v3_with_complex_arrays_and_scalars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "dense.gguf"
            _write_synthetic_gguf(
                gguf_path,
                [
                    ("llama.block_count", _GGUF_UINT32, 32),
                    ("llama.context_length", _GGUF_UINT32, 8192),
                    ("general.quantization_version", _GGUF_INT32, 2),
                    ("general.flag", _GGUF_BOOL, True),
                    ("general.scale", _GGUF_FLOAT32, 1.5),
                    ("general.scale64", _GGUF_FLOAT64, 2.25),
                    ("general.tiny_u8", _GGUF_UINT8, 7),
                    ("general.tiny_i8", _GGUF_INT8, -3),
                    ("general.u16", _GGUF_UINT16, 1024),
                    ("general.i16", _GGUF_INT16, -512),
                    ("general.u64", _GGUF_UINT64, 1 << 40),
                    ("general.i64", _GGUF_INT64, -(1 << 40)),
                    ("tokenizer.ggml.tokens", _GGUF_ARRAY, (_GGUF_STRING, ["<s>", "hello", "world"])),
                    ("tokenizer.ggml.scores", _GGUF_ARRAY, (_GGUF_FLOAT32, [0.0, -1.2, -2.3])),
                    (
                        "custom.nested_arrays",
                        _GGUF_ARRAY,
                        (_GGUF_ARRAY, [(_GGUF_UINT32, [1, 2]), (_GGUF_UINT32, [3, 4, 5])]),
                    ),
                    # Put general.architecture LAST to verify key-order independence
                    ("general.architecture", _GGUF_STRING, "llama"),
                ],
                version=3,
                tensor_count=291,
            )
            meta = inspect_gguf_metadata(gguf_path)

        self.assertIsNotNone(meta)
        assert meta is not None
        self.assertEqual(meta.architecture, "llama")
        self.assertEqual(meta.block_count, 32)
        self.assertEqual(meta.context_length, 8192)
        self.assertIsNone(meta.expert_count)
        self.assertIsNone(meta.expert_used_count)
        self.assertFalse(meta.is_moe)
        self.assertEqual(meta.version, 3)
        self.assertEqual(meta.tensor_count, 291)
        self.assertGreater(meta.file_size_bytes, 64)

    def test_moe_gguf_v3_and_v2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for ver in (2, 3):
                gguf_path = Path(td) / f"moe_v{ver}.gguf"
                _write_synthetic_gguf(
                    gguf_path,
                    [
                        ("general.architecture", _GGUF_STRING, "qwen3moe"),
                        ("qwen3moe.block_count", _GGUF_UINT32, 48),
                        ("qwen3moe.expert_count", _GGUF_UINT32, 128),
                        ("qwen3moe.expert_used_count", _GGUF_UINT32, 8),
                        ("qwen3moe.context_length", _GGUF_UINT32, 32768),
                        ("tokenizer.ggml.merges", _GGUF_ARRAY, (_GGUF_STRING, ["a b", "c d"])),
                    ],
                    version=ver,
                )
                meta = inspect_gguf_metadata(gguf_path)
                self.assertIsNotNone(meta)
                assert meta is not None
                self.assertEqual(meta.architecture, "qwen3moe")
                self.assertEqual(meta.block_count, 48)
                self.assertEqual(meta.expert_count, 128)
                self.assertEqual(meta.expert_used_count, 8)
                self.assertEqual(meta.context_length, 32768)
                self.assertTrue(meta.is_moe)

    def test_missing_and_invalid_gguf_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "does_not_exist.gguf"
            self.assertIsNone(inspect_gguf_metadata(missing))

            bad_magic = Path(td) / "bad.gguf"
            bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
            with self.assertRaises(ValueError):
                inspect_gguf_metadata(bad_magic)

            truncated = Path(td) / "trunc.gguf"
            truncated.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + struct.pack("<Q", 999))
            with self.assertRaises(ValueError):
                inspect_gguf_metadata(truncated)

    def test_gguf_parser_hardening_caps_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Huge unused string value (> 1 MiB) is skipped via seek without OOM
            huge_val_path = Path(td) / "huge_unused_val.gguf"
            huge_payload_len = 1024 * 1024 + 128
            buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 1, 3))
            buf.extend(_pack_gguf_str("general.architecture"))
            buf.extend(struct.pack("<I", _GGUF_STRING))
            buf.extend(_pack_gguf_str("qwen3moe"))
            buf.extend(_pack_gguf_str("tokenizer.chat_template"))
            buf.extend(struct.pack("<I", _GGUF_STRING))
            buf.extend(struct.pack("<Q", huge_payload_len))
            buf.extend(b"A" * huge_payload_len)
            buf.extend(_pack_gguf_str("qwen3moe.block_count"))
            buf.extend(struct.pack("<I", _GGUF_UINT32))
            buf.extend(struct.pack("<I", 48))
            huge_val_path.write_bytes(bytes(buf))
            meta = inspect_gguf_metadata(huge_val_path)
            self.assertIsNotNone(meta)
            assert meta is not None
            self.assertEqual(meta.architecture, "qwen3moe")
            self.assertEqual(meta.block_count, 48)

            # 2. Huge unused metadata key (> 1 MiB) is skipped without OOM
            huge_key_path = Path(td) / "huge_key.gguf"
            buf2 = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 1, 2))
            buf2.extend(struct.pack("<Q", huge_payload_len))
            buf2.extend(b"k" * huge_payload_len)
            buf2.extend(struct.pack("<I", _GGUF_UINT32))
            buf2.extend(struct.pack("<I", 123))
            buf2.extend(_pack_gguf_str("general.architecture"))
            buf2.extend(struct.pack("<I", _GGUF_STRING))
            buf2.extend(_pack_gguf_str("llama"))
            huge_key_path.write_bytes(bytes(buf2))
            meta2 = inspect_gguf_metadata(huge_key_path)
            self.assertIsNotNone(meta2)
            assert meta2 is not None
            self.assertEqual(meta2.architecture, "llama")

            # 3. Oversized needed string value (general.architecture > 1 MiB) raises ValueError
            huge_arch_path = Path(td) / "huge_arch.gguf"
            buf3 = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 1, 1))
            buf3.extend(_pack_gguf_str("general.architecture"))
            buf3.extend(struct.pack("<I", _GGUF_STRING))
            buf3.extend(struct.pack("<Q", huge_payload_len))
            buf3.extend(b"x" * huge_payload_len)
            huge_arch_path.write_bytes(bytes(buf3))
            with self.assertRaises(ValueError):
                inspect_gguf_metadata(huge_arch_path)

            # 4. Huge kv_count exceeding remaining bytes fails fast without looping
            bad_kv = Path(td) / "bad_kv.gguf"
            bad_kv.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 500_000) + b"\x00" * 64)
            with self.assertRaises(ValueError):
                inspect_gguf_metadata(bad_kv)

            # 5. Huge kv_count exceeding hard cap fails fast even on sparse multi-GiB file
            sparse_kv = Path(td) / "sparse_kv.gguf"
            with sparse_kv.open("wb") as fh:
                fh.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2_000_000))
                fh.truncate(64 * 1024 * 1024)
            with self.assertRaises(ValueError):
                inspect_gguf_metadata(sparse_kv)

            # 6. Corrupted STRING array count exceeding remaining bytes fails fast
            bad_str_arr = Path(td) / "bad_str_arr.gguf"
            buf4 = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1))
            buf4.extend(_pack_gguf_str("tokenizer.ggml.tokens"))
            buf4.extend(struct.pack("<I", _GGUF_ARRAY))
            buf4.extend(struct.pack("<IQ", _GGUF_STRING, 1_000_000))
            buf4.extend(b"\x00" * 32)
            bad_str_arr.write_bytes(bytes(buf4))
            with self.assertRaises(ValueError):
                inspect_gguf_metadata(bad_str_arr)

            # 7. Corrupted nested ARRAY count exceeding remaining bytes fails fast
            bad_nested_arr = Path(td) / "bad_nested_arr.gguf"
            buf5 = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1))
            buf5.extend(_pack_gguf_str("custom.nested"))
            buf5.extend(struct.pack("<I", _GGUF_ARRAY))
            buf5.extend(struct.pack("<IQ", _GGUF_ARRAY, 500_000))
            buf5.extend(b"\x00" * 32)
            bad_nested_arr.write_bytes(bytes(buf5))
            with self.assertRaises(ValueError):
                inspect_gguf_metadata(bad_nested_arr)


class TestRangeRegexAndPartitioning(unittest.TestCase):
    """Exhaustively test ``build_int_range_regex`` and dynamic layer partitioning."""

    def test_build_int_range_regex_exhaustive_0_to_127(self) -> None:
        # 1. Exhaustive check of ALL 8,256 (start, end) pairs in 0..127
        boundary_pool = {0, 1, 8, 9, 10, 11, 19, 20, 50, 98, 99, 100, 101, 126, 127, 128}
        for start in range(128):
            for end in range(start, 128):
                rx = build_int_range_regex(start, end)
                self.assertNotIn(",", rx, msg=f"Comma forbidden in -ot regex for [{start}, {end}]")
                pat = re.compile(rf"^(?:{rx})$")
                probes = boundary_pool | {
                    max(0, start - 1),
                    start,
                    min(127, start + 1),
                    (start + end) // 2,
                    max(0, end - 1),
                    end,
                    end + 1,
                }
                for val in probes:
                    expected = start <= val <= end
                    matched = pat.match(str(val)) is not None
                    self.assertEqual(
                        matched,
                        expected,
                        msg=f"Range [{start}, {end}] regex={rx!r} mismatch on {val}",
                    )
                # Reject leading zeros for multi-digit zero-prefixed strings
                self.assertIsNone(pat.match(f"0{start}"), msg=f"Accepted leading zero 0{start}")

        # 2. Full 0..140 integer sweep across representative ranges
        sample_ranges = [
            (0, 0),
            (0, 9),
            (0, 15),
            (16, 31),
            (0, 31),
            (7, 23),
            (10, 99),
            (12, 115),
            (0, 127),
            (64, 127),
            (99, 101),
        ]
        for start, end in sample_ranges:
            rx = build_int_range_regex(start, end)
            tensor_pat = re.compile(rf"^blk\.({rx})\.ffn_.*_exps$")
            for layer in range(141):
                matched = tensor_pat.match(f"blk.{layer}.ffn_gate_exps") is not None
                self.assertEqual(matched, start <= layer <= end)

    def test_invalid_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_int_range_regex(-1, 5)
        with self.assertRaises(ValueError):
            build_int_range_regex(10, 9)


class TestLaunchPlanMatrix(unittest.TestCase):
    """Test single-card Dense/MoE and multi-card symmetric/asymmetric launch plans."""

    def _make_dev(self, idx: int, vram_mib: int) -> NpuDeviceInfo:
        vram_bytes = vram_mib * 1024 * 1024
        return NpuDeviceInfo(
            uri=f"npu://{idx}",
            ggml_device_name=f"LiteNPU{idx}",
            moe_buft_name=f"LiteNPU{idx}_MoE",
            name=f"Card{idx}",
            num_cores=2,
            mem_total_bytes=vram_bytes,
            mem_free_bytes=vram_bytes,
        )

    def _assert_ot_layers_exact_cover(
        self,
        ot_rules: list[str],
        num_layers: int,
    ) -> dict[str, list[int]]:
        """Verify every layer 0..num_layers-1 matches exactly one card's -ot regex."""
        compiled: list[tuple[re.Pattern[str], str]] = []
        for rule in ot_rules:
            pattern_str, buft = rule.split("=", 1)
            compiled.append((re.compile(rf"^{pattern_str}$"), buft))

        per_buft: dict[str, list[int]] = {}
        for layer in range(num_layers):
            tname = f"blk.{layer}.ffn_gate_exps"
            hits = [buft for pat, buft in compiled if pat.match(tname)]
            self.assertEqual(
                len(hits),
                1,
                msg=f"Layer {layer} matched {hits} across rules {ot_rules}",
            )
            per_buft.setdefault(hits[0], []).append(layer)

        # Out-of-bounds layer must not match any rule
        oob_hits = [buft for pat, buft in compiled if pat.match(f"blk.{num_layers}.ffn_gate_exps")]
        self.assertEqual(oob_hits, [], msg=f"OOB layer {num_layers} matched {oob_hits}")

        # Each card's assigned layers must be contiguous
        for buft, layers in per_buft.items():
            self.assertEqual(layers, list(range(layers[0], layers[-1] + 1)), msg=f"{buft}: {layers}")
        return per_buft

    def test_single_card_dense_auto(self) -> None:
        dense = GgufMetadata(architecture="llama", block_count=32, is_moe=False)
        plan = build_launch_plan(
            binary_name="llama-cli",
            model_path="model.gguf",
            devices=[self._make_dev(0, 2048)],
            gguf=dense,
            moe_mode="auto",
            base_env={},
        )
        self.assertEqual(plan.effective_moe_mode, "none")
        self.assertEqual(plan.effective_multi_npu, "off")
        self.assertEqual(_extract_ot_rules(plan.argv), [])
        self.assertNotIn("--cpu-moe", plan.argv)
        self.assertNotIn("-sm", plan.argv)
        self.assertNotIn("LITENPU_MOE_SCHED_MODE", plan.env_overrides)
        self.assertEqual(plan.env_overrides["LITENPU_HW_URI"], "npu://0")
        self.assertTrue(
            plan.env_overrides["GGML_BACKEND_PATH"].endswith("libggml-litenpu.so")
        )
        self.assertEqual(plan.argv[plan.argv.index("--fit") + 1], "off")
        self.assertIn("-nkvo", plan.argv)

    def test_single_card_moe_modes_and_env_overrides(self) -> None:
        moe = GgufMetadata(
            architecture="qwen3moe",
            block_count=48,
            expert_count=128,
            expert_used_count=8,
            is_moe=True,
        )
        dev = self._make_dev(0, 4096)

        # auto -> cache
        p_auto = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=[dev],
            gguf=moe,
            moe_mode="auto",
            base_env={},
        )
        self.assertEqual(p_auto.effective_moe_mode, "cache")
        self.assertEqual(_extract_ot_rules(p_auto.argv), ["exps=LiteNPU0_MoE"])
        self.assertEqual(p_auto.env_overrides["LITENPU_MOE_SCHED_MODE"], "auto")

        # cache with explicit knobs
        p_cache = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=[dev],
            gguf=moe,
            moe_mode="cache",
            moe_sched_mode="additive",
            moe_npu_cap=2,
            moe_vram_budget_mb=1536,
            moe_bg_promote="0",
            moe_promote_interval=8,
            moe_cpu_threads=4,
            moe_stats=True,
            offload_lm_head=True,
            base_env={"LD_LIBRARY_PATH": "existing/lib"},
        )
        self.assertEqual(p_cache.env_overrides["LITENPU_MOE_SCHED_MODE"], "additive")
        self.assertEqual(p_cache.env_overrides["LITENPU_MOE_NPU_CAP"], "2")
        self.assertEqual(p_cache.env_overrides["LITENPU_MOE_VRAM_BUDGET_MB"], "1536")
        self.assertEqual(p_cache.env_overrides["LITENPU_MOE_BG_PROMOTE"], "0")
        self.assertEqual(p_cache.env_overrides["LITENPU_MOE_PROMOTE_INTERVAL"], "8")
        self.assertEqual(p_cache.env_overrides["LITENPU_MOE_CPU_THREADS"], "4")
        self.assertEqual(p_cache.env_overrides["LITENPU_MOE_STATS"], "1")
        self.assertEqual(p_cache.env_overrides["LITENPU_GGML_OFFLOAD_LM_HEAD"], "1")
        ld_parts = p_cache.env_overrides["LD_LIBRARY_PATH"].split(":")
        self.assertEqual(ld_parts[-1], "existing/lib")
        self.assertEqual(len(ld_parts), len(set(ld_parts)))

        # cpu-moe
        p_cpu = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=[dev],
            gguf=moe,
            moe_mode="cpu-moe",
            base_env={},
        )
        self.assertIn("--cpu-moe", p_cpu.argv)
        self.assertEqual(_extract_ot_rules(p_cpu.argv), [])

        # none
        p_none = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=[dev],
            gguf=moe,
            moe_mode="none",
            base_env={},
        )
        self.assertNotIn("--cpu-moe", p_none.argv)
        self.assertEqual(_extract_ot_rules(p_none.argv), [])

    def test_multi_card_symmetric_2gib_plus_2gib(self) -> None:
        moe = GgufMetadata(architecture="qwen3moe", block_count=32, expert_count=64, is_moe=True)
        devs = [self._make_dev(0, 2048), self._make_dev(1, 2048)]
        plan = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=devs,
            gguf=moe,
            base_env={},
        )
        self.assertEqual(plan.effective_multi_npu, "layer")
        self.assertEqual(plan.tensor_split, "1,1")
        self.assertIn("-sm", plan.argv)
        self.assertEqual(plan.argv[plan.argv.index("-sm") + 1], "layer")
        self.assertEqual(plan.argv[plan.argv.index("-ts") + 1], "1,1")

        per_buft = self._assert_ot_layers_exact_cover(_extract_ot_rules(plan.argv), 32)
        # Upstream llama-model.cpp includes +1 output layer (act_gpu_layers=33):
        # 16/33 = 0.4848 < 0.5 -> card 0 (0..16), 17/33 = 0.5152 > 0.5 -> card 1 (17..31 + output)
        self.assertEqual(per_buft["LiteNPU0_MoE"], list(range(0, 17)))
        self.assertEqual(per_buft["LiteNPU1_MoE"], list(range(17, 32)))

    def test_multi_card_asymmetric_2gib_plus_8gib(self) -> None:
        moe = GgufMetadata(architecture="qwen3moe", block_count=30, expert_count=64, is_moe=True)
        devs = [self._make_dev(0, 2048), self._make_dev(1, 8192)]
        plan = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=devs,
            gguf=moe,
            base_env={},
        )
        self.assertEqual(plan.tensor_split, "1,4")
        per_buft = self._assert_ot_layers_exact_cover(_extract_ot_rules(plan.argv), 30)
        # act_gpu_layers=31: 6/31 = 0.1935 < 0.2 -> card 0 (0..6), 7/31 = 0.2258 > 0.2 -> card 1 (7..29)
        self.assertEqual(per_buft["LiteNPU0_MoE"], list(range(0, 7)))
        self.assertEqual(per_buft["LiteNPU1_MoE"], list(range(7, 30)))

    def test_multi_card_extreme_asymmetric_256mib_plus_16gib(self) -> None:
        moe = GgufMetadata(architecture="deepseek2", block_count=32, expert_count=64, is_moe=True)
        devs = [self._make_dev(0, 256), self._make_dev(1, 16384)]
        plan = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=devs,
            gguf=moe,
            base_env={},
        )
        self.assertEqual(plan.tensor_split, "1,64")
        per_buft = self._assert_ot_layers_exact_cover(_extract_ot_rules(plan.argv), 32)
        self.assertEqual(per_buft["LiteNPU0_MoE"], [0])
        self.assertEqual(per_buft["LiteNPU1_MoE"], list(range(1, 32)))

    def test_multi_card_missing_gguf_num_layers_override_and_fallback(self) -> None:
        devs = [self._make_dev(0, 2048), self._make_dev(1, 2048)]

        p_fallback = build_launch_plan(
            binary_name="llama-cli",
            model_path="missing_model.gguf",
            devices=devs,
            gguf=None,
            inspect_gguf=False,
            moe_mode="cache",
            base_env={},
        )
        self.assertEqual(_extract_ot_rules(p_fallback.argv), ["exps=LiteNPU0_MoE"])
        self.assertTrue(p_fallback.notes)

        p_override = build_launch_plan(
            binary_name="llama-cli",
            model_path="missing_model.gguf",
            devices=devs,
            gguf=None,
            inspect_gguf=False,
            moe_mode="cache",
            num_layers=24,
            base_env={},
        )
        per_buft = self._assert_ot_layers_exact_cover(_extract_ot_rules(p_override.argv), 24)
        # act_gpu_layers=25: 12/25 = 0.48 < 0.5 -> card 0 (0..12), 13/25 = 0.52 > 0.5 -> card 1 (13..23)
        self.assertEqual(per_buft["LiteNPU0_MoE"], list(range(0, 13)))
        self.assertEqual(per_buft["LiteNPU1_MoE"], list(range(13, 24)))

    def test_compute_tensor_split_and_partitions_edge_cases(self) -> None:
        devs_unknown = [
            NpuDeviceInfo(uri="mock://2", ggml_device_name="LiteNPU0", moe_buft_name="LiteNPU0_MoE"),
            NpuDeviceInfo(uri="mock://2", ggml_device_name="LiteNPU1", moe_buft_name="LiteNPU1_MoE"),
        ]
        ts_str, weights = compute_tensor_split(devs_unknown)
        self.assertEqual(ts_str, "1,1")
        self.assertEqual(weights, [1.0, 1.0])

        ts_exp, w_exp = compute_tensor_split(devs_unknown, explicit_split="3,1")
        self.assertEqual(ts_exp, "3,1")
        self.assertEqual(w_exp, [3.0, 1.0])
        # act_gpu_layers=17: 12/17 = 0.7059 < 0.75 -> card 0 (0..12), 13/17 = 0.7647 > 0.75 -> card 1 (13..15)
        parts = compute_layer_partitions(16, w_exp)
        self.assertEqual(parts, [(0, 0, 12), (1, 13, 15)])

        # Dry-run formatter produces clean summary and command
        plan = build_launch_plan(
            binary_name="llama-cli",
            model_path="model.gguf",
            devices=devs_unknown,
            gguf=None,
            inspect_gguf=False,
            base_env={},
        )
        rendered = format_launch_plan(plan)
        self.assertIn("[LiteNPU llama.cpp Launch Plan]", rendered)
        self.assertIn("LITENPU_HW_URI=mock://2,mock://2", rendered)

    def test_layer_partition_upstream_ngl_and_partial_vram_parity(self) -> None:
        # 1. Partial ngl offset: block_count=32, ngl=17 -> i_gpu_start = 33-17 = 16, act=17
        #    Layers 0..15 stay on CPU; 16..24 (0..8 / 17 < 0.5) on card 0; 25..31 (9..15 / 17 > 0.5) on card 1
        parts_partial = compute_layer_partitions(32, [1.0, 1.0], n_gpu_layers=17)
        self.assertEqual(parts_partial, [(0, 16, 24), (1, 25, 31)])

        # Verify "all", "auto", and negative ngl match full offload
        for ngl_val in ("all", "auto", -1, -2, 99):
            self.assertEqual(
                compute_layer_partitions(32, [1.0, 1.0], n_gpu_layers=ngl_val),
                [(0, 0, 16), (1, 17, 31)],
            )

        # ngl=0 and ngl=1 offload 0 repeating layers (ngl=1 only offloads output layer)
        self.assertEqual(compute_layer_partitions(32, [1.0, 1.0], n_gpu_layers=0), [])
        self.assertEqual(compute_layer_partitions(32, [1.0, 1.0], n_gpu_layers=1), [])

        moe = GgufMetadata(architecture="qwen3moe", block_count=32, expert_count=64, is_moe=True)
        devs = [self._make_dev(0, 2048), self._make_dev(1, 2048)]
        p_ngl0 = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=devs,
            gguf=moe,
            ngl=0,
            base_env={},
        )
        self.assertEqual(p_ngl0.layer_partitions, [])
        self.assertEqual(_extract_ot_rules(p_ngl0.argv), [])
        self.assertTrue(any("No repeating layers offloaded" in n for n in p_ngl0.notes))

        # 2. Returned weights from compute_tensor_split match exact -ts string tokens
        devs_unaligned = [
            NpuDeviceInfo(
                uri="npu://0", ggml_device_name="LiteNPU0", moe_buft_name="LiteNPU0_MoE",
                mem_total_bytes=2048 * 1024 * 1024 + 300_000,
            ),
            NpuDeviceInfo(
                uri="npu://1", ggml_device_name="LiteNPU1", moe_buft_name="LiteNPU1_MoE",
                mem_total_bytes=4096 * 1024 * 1024 - 200_000,
            ),
        ]
        ts_str, w_vals = compute_tensor_split(devs_unaligned)
        self.assertEqual([float(tok) for tok in ts_str.split(",")], w_vals)

        # 3. Partial vram == 0 falls back to equal split with a clear note
        devs_partial_vram = [
            self._make_dev(0, 2048),
            NpuDeviceInfo(
                uri="npu://1", ggml_device_name="LiteNPU1", moe_buft_name="LiteNPU1_MoE",
                mem_total_bytes=0,
            ),
        ]
        p_pv = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=devs_partial_vram,
            gguf=moe,
            base_env={},
        )
        self.assertEqual(p_pv.tensor_split, "1,1")
        self.assertTrue(any("Partial VRAM discovery" in n and "LiteNPU1" in n for n in p_pv.notes))

    def test_minor_cli_and_plan_edge_cases(self) -> None:
        dev0 = self._make_dev(0, 2048)

        # 1. --num-layers <= 0 raises ValueError
        for bad_layers in (0, -1, -32):
            with self.assertRaises(ValueError):
                build_launch_plan(
                    binary_name="llama-cli",
                    model_path="moe.gguf",
                    devices=[dev0],
                    gguf=None,
                    inspect_gguf=False,
                    num_layers=bad_layers,
                    base_env={},
                )

        # 2. --multi-npu layer with 1 device resolves effective_multi_npu == "off" + note
        p_single_layer = build_launch_plan(
            binary_name="llama-cli",
            model_path="dense.gguf",
            devices=[dev0],
            gguf=GgufMetadata(architecture="llama", block_count=16, is_moe=False),
            multi_npu="layer",
            base_env={},
        )
        self.assertEqual(p_single_layer.effective_multi_npu, "off")
        self.assertNotIn("-sm", p_single_layer.argv)
        self.assertTrue(any("only 1 device" in n for n in p_single_layer.notes))

        # 3. run_launch_plan pre-checks plugin_so existence before exec/spawn
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bin_dir = td_path / "llama" / "build" / "bin"
            bin_dir.mkdir(parents=True)
            fake_bin = bin_dir / "llama-cli"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)

            plan_no_plugin = build_launch_plan(
                binary_name="llama-cli",
                model_path="model.gguf",
                devices=[dev0],
                gguf=None,
                inspect_gguf=False,
                llama_cpp_dir=td_path / "llama",
                plugin_dir=td_path / "missing_plugin_dir",
                base_env={},
            )
            self.assertTrue(plan_no_plugin.binary_found)
            self.assertFalse(plan_no_plugin.artifacts.plugin_so.is_file())
            rc = run_launch_plan(plan_no_plugin)
            self.assertEqual(rc, 127)

        # 4. split_passthrough_args preserves "--" when it is a value for a value-taking option
        norm_p, pass_p = split_passthrough_args(
            ["-m", "model.gguf", "-p", "--", "--dry-run"]
        )
        self.assertEqual(pass_p, [])
        self.assertIn("-p--", norm_p)
        self.assertIn("--dry-run", norm_p)

        args_chat, plan_chat = llamacpp_chat.build_chat_launch_plan(
            ["-m", "model.gguf", "--uri", "mock://2", "-p", "--", "--dry-run", "--", "--seed", "7"],
            base_env={},
        )
        self.assertTrue(args_chat.dry_run)
        self.assertEqual(args_chat.prompt, "--")
        self.assertEqual(plan_chat.argv[plan_chat.argv.index("-p") + 1], "--")
        self.assertEqual(plan_chat.argv[-2:], ["--seed", "7"])

        args_extra, plan_extra = llamacpp_chat.build_chat_launch_plan(
            ["-m", "model.gguf", "--uri", "mock://2", "--extra-arg", "--", "--dry-run"],
            base_env={},
        )
        self.assertTrue(args_extra.dry_run)
        self.assertEqual(args_extra.extra_arg, ["--"])
        self.assertIn("--", plan_extra.argv)


class TestCliEntrypoints(unittest.TestCase):
    """Test ``chat.py`` and ``serve.py`` via direct import, script, and module execution."""

    def test_chat_module_plan_and_flags(self) -> None:
        args, plan = llamacpp_chat.build_chat_launch_plan(
            [
                "-m", "model.gguf",
                "--uri", "mock://2",
                "-p", "Hello world",
                "--system", "Be concise",
                "-n", "64",
                "-c", "2048",
                "--temperature", "0.7",
                "--top-p", "0.9",
                "--top-k", "40",
                "-t", "4",
                "--moe-mode", "cache",
                "--moe-sched-mode", "npu_first",
                "--moe-stats",
                "--fit", "on",
                "--binary", "llama-completion",
                "--dry-run",
                "--extra-arg", "--no-perf",
                "--", "--seed", "42",
            ],
            base_env={},
        )
        self.assertTrue(args.dry_run)
        self.assertEqual(plan.binary.name, "llama-completion")
        self.assertIn("-sys", plan.argv)
        self.assertEqual(plan.argv[plan.argv.index("-sys") + 1], "Be concise")
        self.assertIn("-p", plan.argv)
        self.assertEqual(plan.argv[plan.argv.index("-p") + 1], "Hello world")
        self.assertIn("-st", plan.argv)
        self.assertIn("--temp", plan.argv)
        self.assertIn("--top-p", plan.argv)
        self.assertIn("--top-k", plan.argv)
        self.assertIn("--no-perf", plan.argv)
        self.assertIn("--seed", plan.argv)
        self.assertEqual(plan.argv[-2:], ["--seed", "42"])
        self.assertEqual(plan.env_overrides["LITENPU_MOE_SCHED_MODE"], "npu_first")
        self.assertEqual(plan.env_overrides["LITENPU_MOE_STATS"], "1")
        self.assertEqual(plan.argv[plan.argv.index("--fit") + 1], "on")
        self.assertNotIn("-ngl", plan.argv)
        self.assertTrue(
            plan.env_overrides["GGML_BACKEND_PATH"].endswith("libggml-litenpu.so")
        )

    def test_fit_on_omits_ngl_unless_explicitly_set(self) -> None:
        dev = NpuDeviceInfo(
            uri="npu://0",
            ggml_device_name="LiteNPU0",
            moe_buft_name="LiteNPU0_MoE",
            mem_total_bytes=2048 * 1024 * 1024,
            mem_free_bytes=2048 * 1024 * 1024,
        )
        dense = GgufMetadata(architecture="qwen3", block_count=36, is_moe=False)

        # 1. Default (--fit off, ngl=None) emits -ngl 99
        p_default = build_launch_plan(
            binary_name="llama-cli",
            model_path="model.gguf",
            devices=[dev],
            gguf=dense,
            base_env={},
        )
        self.assertEqual(p_default.argv[p_default.argv.index("--fit") + 1], "off")
        self.assertEqual(p_default.argv[p_default.argv.index("-ngl") + 1], "99")

        # 2. --fit on with ngl=None omits -ngl so llama.cpp auto-fits layers to free VRAM
        p_fit_auto = build_launch_plan(
            binary_name="llama-completion",
            model_path="model.gguf",
            devices=[dev],
            gguf=dense,
            fit="on",
            base_env={},
        )
        self.assertEqual(p_fit_auto.argv[p_fit_auto.argv.index("--fit") + 1], "on")
        self.assertNotIn("-ngl", p_fit_auto.argv)

        # 3. --fit on with explicit ngl=20 preserves user override
        p_fit_explicit = build_launch_plan(
            binary_name="llama-completion",
            model_path="model.gguf",
            devices=[dev],
            gguf=dense,
            fit="on",
            ngl=20,
            base_env={},
        )
        self.assertEqual(p_fit_explicit.argv[p_fit_explicit.argv.index("--fit") + 1], "on")
        self.assertEqual(p_fit_explicit.argv[p_fit_explicit.argv.index("-ngl") + 1], "20")

        # 4. CLI wrappers (chat.py / serve.py): --fit on omits -ngl; --fit on -ngl 18 keeps -ngl 18
        _, p_chat_fit = llamacpp_chat.build_chat_launch_plan(
            ["-m", "model.gguf", "--uri", "mock://2", "--fit", "on"],
            base_env={},
        )
        self.assertNotIn("-ngl", p_chat_fit.argv)
        self.assertEqual(p_chat_fit.argv[p_chat_fit.argv.index("--fit") + 1], "on")

        _, p_serve_fit = llamacpp_serve.build_serve_launch_plan(
            ["-m", "model.gguf", "--uri", "mock://2", "--fit", "on", "-ngl", "18"],
            base_env={},
        )
        self.assertEqual(p_serve_fit.argv[p_serve_fit.argv.index("-ngl") + 1], "18")

        # 5. Multi-card MoE with --fit on and ngl=None partitions all layers cleanly
        moe = GgufMetadata(architecture="qwen3moe", block_count=32, expert_count=64, is_moe=True)
        devs = [
            dev,
            NpuDeviceInfo(
                uri="npu://1",
                ggml_device_name="LiteNPU1",
                moe_buft_name="LiteNPU1_MoE",
                mem_total_bytes=2048 * 1024 * 1024,
                mem_free_bytes=2048 * 1024 * 1024,
            ),
        ]
        p_multi_fit = build_launch_plan(
            binary_name="llama-cli",
            model_path="moe.gguf",
            devices=devs,
            gguf=moe,
            fit="on",
            base_env={},
        )
        self.assertNotIn("-ngl", p_multi_fit.argv)
        self.assertEqual(p_multi_fit.layer_partitions, [(0, 0, 16), (1, 17, 31)])

    def test_serve_module_plan_and_flags(self) -> None:
        args, plan = llamacpp_serve.build_serve_launch_plan(
            [
                "-m", "model.gguf",
                "--uri", "mock://2,mock://2",
                "--host", "127.0.0.1",
                "--port", "8081",
                "--alias", "litenpu-test",
                "--api-key", "secret123",
                "-c", "4096",
                "-np", "2",
                "-t", "6",
                "--jinja",
                "--moe-mode", "cache",
                "--num-layers", "24",
                "--dry-run",
                "--", "--flash-attn", "on",
            ],
            base_env={},
        )
        self.assertTrue(args.dry_run)
        self.assertEqual(plan.binary.name, "llama-server")
        self.assertEqual(plan.argv[plan.argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(plan.argv[plan.argv.index("--port") + 1], "8081")
        self.assertEqual(plan.argv[plan.argv.index("--alias") + 1], "litenpu-test")
        self.assertEqual(plan.argv[plan.argv.index("--api-key") + 1], "secret123")
        self.assertEqual(plan.argv[plan.argv.index("-c") + 1], "4096")
        self.assertEqual(plan.argv[plan.argv.index("-np") + 1], "2")
        self.assertEqual(plan.argv[plan.argv.index("--fit") + 1], "off")
        self.assertIn("-nkvo", plan.argv)
        self.assertIn("--jinja", plan.argv)
        self.assertTrue(
            plan.env_overrides["GGML_BACKEND_PATH"].endswith("libggml-litenpu.so")
        )
        self.assertEqual(plan.argv[-2:], ["--flash-attn", "on"])
        self.assertEqual(plan.tensor_split, "1,1")
        self.assertEqual(len(_extract_ot_rules(plan.argv)), 2)

    def test_script_and_module_dry_run_without_pythonpath(self) -> None:
        env = _env_without_pythonpath()
        commands = [
            [
                sys.executable,
                "software/llamacpp/chat.py",
                "-m", "nonexistent_model.gguf",
                "--uri", "mock://2",
                "-p", "Hello",
                "--dry-run",
            ],
            [
                sys.executable,
                "software/llamacpp/serve.py",
                "-m", "nonexistent_model.gguf",
                "--uri", "mock://2",
                "--port", "8082",
                "--dry-run",
            ],
            [
                sys.executable,
                "-m", "litenpu.software.llamacpp.chat",
                "-m", "nonexistent_model.gguf",
                "--uri", "mock://2",
                "-p", "Hello",
                "--dry-run",
            ],
            [
                sys.executable,
                "-m", "litenpu.software.llamacpp.serve",
                "-m", "nonexistent_model.gguf",
                "--uri", "mock://2",
                "--port", "8082",
                "--dry-run",
            ],
        ]
        for cmd in commands:
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Command failed: {cmd}\nstdout={proc.stdout}\nstderr={proc.stderr}",
            )
            self.assertIn("[LiteNPU llama.cpp Launch Plan]", proc.stdout)
            self.assertIn("LITENPU_HW_URI=mock://2", proc.stdout)
            self.assertIn("GGML_BACKEND_PATH=", proc.stdout)
            self.assertIn("--fit off", proc.stdout)


if __name__ == "__main__":
    unittest.main()
