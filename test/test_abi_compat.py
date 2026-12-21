"""Phase 2/3B/4 ABI/header/capability/v6 package contract tests (Phase 4 clean tree).

Fast host-only tests (no board access):
  * public `litenpu.h` self-contained strict C99/C++17 compile and ABI snapshot;
  * removed public `litenpu_linux_init()` declaration, internal declaration and
    public-header-only static-link auto-registration;
  * internal header self-containment and include-order compositions (v6-only package
    ABI 6, no legacy `LITENPU_PKG_ABI_VERSION_MIN`, no v5 package header/layer/IO
    trailer/layout64 symbols);
  * backend ops v1 vtable contract, profile no-op/enabled semantics, and clean-tree
    rejection of removed legacy URI aliases (`npu_dev://`, `soc://`, `litex://`);
  * v6-only package acceptance (`compile_onnx_to_package`/`build_v6_package_from_onnx`
    -> `parse_package`/`plan_schema`/`GoldenTileEmulator`/compiler CLI/`lp_pkg_load_and_validate_ctx`
    /mock driver) and deterministic clean rejects (`BAD_MAGIC`/`BAD_ABI`/`PKG_TRUNCATED`/
    `CRC_MISMATCH`/`PLAN_COUNT`/`BAD_PLAN`) for legacy v4/v5/unknown ABI and corrupted
    v6 fixtures (no v4/v5 acceptance fixtures remain; E-09 clean-build);
  * A-03 single-source contract generator `--check` and tamper reverse test;
  * public load/admission diagnostic ABI snapshot (`litenpu_load_diag_t`
    layout, `litenpu_model_load_buffer_ex`/`litenpu_model_create_context_ex`/
    `litenpu_model_get_load_diag` declarations, export map and library symbols).
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import litenpu.common as common  # noqa: E402
from litenpu.common import (  # noqa: E402
    HWFeature,
    HardwareConfig,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_MAGIC,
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
from litenpu.driver import (  # noqa: E402
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.validator_sources import _validator_sources  # noqa: E402


def _find_tool(env_var: str, *names: str) -> str | None:
    candidate = os.environ.get(env_var, "").strip()
    if candidate:
        resolved = shutil.which(candidate)
        return resolved or candidate
    for name in names:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


def _rel_to_repo(path: Path) -> str:
    return os.path.relpath(str(path), str(_REPO_ROOT))


def _portable_assert_macro() -> str:
    return (
        "#if defined(__cplusplus)\n"
        "#define P2_SA(cond, name) static_assert((cond), #name)\n"
        "#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)\n"
        "#define P2_SA(cond, name) _Static_assert((cond), #name)\n"
        "#else\n"
        "#define P2_SA(cond, name) typedef char p2_sa_##name[(cond) ? 1 : -1]\n"
        "#endif\n"
    )


# Deterministic v6 Package Fixture & C Loader Probe Helpers --------------------------------------

def _build_v6_fixture_model() -> onnx.ModelProto:
    """Build a deterministic tiny INT8 QDQ GEMM model for v6 package fixtures."""
    rng = np.random.default_rng(7007)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def qdq(src: str, tag: str, scale: float, zp: int) -> str:
        inits.extend([
            numpy_helper.from_array(np.array(scale, dtype=np.float32), f"{tag}_s"),
            numpy_helper.from_array(np.array(zp, dtype=np.int8), f"{tag}_z"),
        ])
        q, dq = f"{tag}_q", f"{tag}_dq"
        nodes.append(helper.make_node("QuantizeLinear", [src, f"{tag}_s", f"{tag}_z"], [q]))
        nodes.append(helper.make_node("DequantizeLinear", [q, f"{tag}_s", f"{tag}_z"], [dq]))
        return dq

    x_dq = qdq("X", "in", 0.03, -4)
    k_cols, n_cols = 16, 16
    w_fp = (rng.standard_normal((k_cols, n_cols)) * 0.2).astype(np.float32)
    w_sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 100.0, 1e-4).astype(np.float32)
    w_q = np.clip(np.rint(w_fp / w_sc[None, :]), -127, 127).astype(np.int8)
    inits.extend([
        numpy_helper.from_array(np.ascontiguousarray(w_q.T), "w_q"),
        numpy_helper.from_array(w_sc, "w_sc"),
        numpy_helper.from_array(np.zeros((n_cols,), dtype=np.int8), "w_zp"),
        numpy_helper.from_array(np.zeros((n_cols,), dtype=np.float32), "b_fp"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=0))
    nodes.append(helper.make_node("Gemm", [x_dq, "w_dq", "b_fp"], ["mm"], transB=1))
    y_dq = qdq("mm", "out", 0.04, 0)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
    graph = helper.make_graph(
        nodes,
        "abi_v6_fixture_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, k_cols])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, n_cols])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)


def _compile_v6_loader_probe(work: Path, cc: str, env: dict[str, str]) -> Path:
    build_dir = work / "v6_loader_probe_build"
    build_dir.mkdir(parents=True, exist_ok=True)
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
             "-c", str(src), "-o", str(build_dir / obj_name)],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"v6 loader probe compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            )
    probe_bin = build_dir / "v6_loader_probe"
    link = subprocess.run(
        [cc, str(build_dir / "v6_loader_probe.o"), str(build_dir / "litenpu_plan_loader.o"),
         *[str(build_dir / f"{src.stem}.o") for src in validator_sources],
         str(build_dir / "litenpu_reloc_binding.o"),
         "-o", str(probe_bin)],
        cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    if link.returncode != 0:
        raise AssertionError(f"v6 loader probe link failed:\n{link.stdout}{link.stderr}")
    return probe_bin


def _run_v6_loader_probe(
    probe: Path,
    pkg: bytes,
    *,
    expect_rc: int,
    geometry=None,
    available_features: int = 0,
    cwd: Path,
    env: dict[str, str],
) -> dict[str, str]:
    geom_present = 1 if geometry is not None else 0
    header = struct.pack(
        "<12I3Q",
        len(pkg),
        geom_present,
        int(available_features) & 0xFFFFFFFF,
        int(expect_rc) & 0xFFFFFFFF,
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
        [str(probe)], input=bytes(payload), cwd=str(cwd), env=env,
        capture_output=True, timeout=120, check=False,
    )
    out_text = proc.stdout.decode("utf-8", "replace")
    err_text = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise AssertionError(
            f"v6 loader probe failed rc={proc.returncode}:\n{out_text}\n{err_text}"
        )
    fields = dict(line.split("=", 1) for line in out_text.splitlines() if "=" in line)
    if fields.get("result") != "PASS":
        raise AssertionError(f"v6 loader probe did not pass:\n{out_text}")
    if int(fields.get("load_rc", "-999")) != int(expect_rc):
        raise AssertionError(
            f"v6 loader probe load_rc mismatch expected={expect_rc} got={fields.get('load_rc')}\n{out_text}"
        )
    if int(fields.get("diag_code", "-999")) != int(expect_rc):
        raise AssertionError(
            f"v6 loader probe diag_code mismatch expected={expect_rc} got={fields.get('diag_code')}\n{out_text}"
        )
    return fields


class TestABICompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P4", "TESTA", "test_abi_compat")
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.env = get_tool_env(include_vivado=False)
        cls._driver_builds: dict[str, Path] = {}

    # Helpers --------------------------------------------------------------------------------------

    def _compile(
        self,
        compiler: str,
        std: str,
        language: str,
        src_path: Path,
        out_path: Path,
        include_flags: list[str],
        extra_flags: list[str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [
            compiler,
            f"-std={std}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            *include_flags,
            *(extra_flags or []),
            "-c",
            str(src_path),
            "-o",
            str(out_path),
        ]
        return subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def _compile_and_run_c(
        self,
        cc: str,
        std: str,
        name: str,
        source: str,
        include_flags: list[str],
        extra_flags: list[str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        src = self.work / f"{name}.c"
        exe = self.work / name
        src.write_text(source, encoding="utf-8")
        comp = subprocess.run(
            [
                cc,
                f"-std={std}",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                *include_flags,
                *(extra_flags or []),
                str(src),
                "-o",
                str(exe),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"compile {name} failed:\n{comp.stdout}\n{comp.stderr}")
        return subprocess.run(
            [str(exe)],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def _ensure_driver_build(self, mode: str) -> Path | None:
        if mode in self._driver_builds:
            return self._driver_builds[mode]
        make_bin = shutil.which("make")
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if make_bin is None or cc is None:
            return None
        out_dir = self.work / f"driver_{mode}"
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            make_bin,
            "-C",
            "driver",
            "all",
            f"OUT_DIR={_rel_to_repo(out_dir)}",
            f"CC={cc}",
            f"-j{os.cpu_count() or 4}",
        ]
        if mode == "mock":
            cmd.append("LITENPU_ENABLE_MOCK_BACKEND=1")
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"driver make ({mode}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self._driver_builds[mode] = out_dir
        return out_dir

    # 1. Public header self-contained strict C99 / C++17 compile -----------------------------------

    def test_public_header_self_contained_context_compile(self) -> None:
        """ADR-0007 named Phase 2 check: public opaque `litenpu_context_t` handle compiles standalone."""
        self.test_01_public_header_self_contained_c99_and_cpp17()

    def test_01_public_header_self_contained_c99_and_cpp17(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cc is None and cxx is None:
            self.skipTest("host C/C++ compiler unavailable")
        public_inc = [f"-I{get_driver_include_dir()}"]
        body = (
            '#include "litenpu.h"\n\n'
            "int litenpu_phase2_public_self_contained_probe(void)\n"
            "{\n"
            "    litenpu_tensor_view_t view;\n"
            "    litenpu_context_t *ctx = NULL;\n"
            "    litenpu_device_t *dev = NULL;\n"
            "    litenpu_bo_t *bo = NULL;\n"
            "    litenpu_model_t *model = NULL;\n"
            "    litenpu_session_t *sess = NULL;\n"
            "    litenpu_delegate_t *dlg = NULL;\n"
            "    litenpu_load_diag_t ldiag;\n"
            "    litenpu_tensor_view_init(&view);\n"
            "    litenpu_load_diag_init(&ldiag);\n"
            "    return (ctx == NULL && dev == NULL && bo == NULL && model == NULL &&\n"
            "            sess == NULL && dlg == NULL && view.ndim == 0u &&\n"
            "            ldiag.code == LITENPU_OK &&\n"
            "            ldiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&\n"
            "            (int)LITENPU_DRV_VERSION == 0x00040000) ? 0 : 1;\n"
            "}\n"
        )
        if cc is not None:
            src = self.work / "public_header_c99.c"
            obj = self.work / "public_header_c99.o"
            src.write_text(body, encoding="utf-8")
            proc = self._compile(cc, "c99", "c", src, obj, public_inc)
            self.assertEqual(proc.returncode, 0, f"public header C99 compile failed:\n{proc.stderr}")
            self.assertTrue(obj.is_file())
        if cxx is not None:
            self.assertIsNotNone(cxx)
            src = self.work / "public_header_cpp17.cpp"
            obj = self.work / "public_header_cpp17.o"
            src.write_text(body, encoding="utf-8")
            proc = self._compile(cxx, "c++17", "c++", src, obj, public_inc)
            self.assertEqual(proc.returncode, 0, f"public header C++17 compile failed:\n{proc.stderr}")
            self.assertTrue(obj.is_file())
        if cc is None:
            self.skipTest("host C compiler unavailable (C++17 compile passed)")
        if cxx is None:
            self.skipTest("host C++ compiler unavailable (C99 compile passed)")

    # 2. Public ABI snapshot fixture (C99/C11; opaque handle compiles) ------------------------------

    def test_02_public_abi_snapshot_fixture_c99_c11(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        src = _REPO_ROOT / "test" / "c_fixtures" / "phase2_abi_check.c"
        public_inc = [f"-I{get_driver_include_dir()}"]
        objs: dict[str, Path] = {}
        for std in ("c99", "c11"):
            obj = self.work / f"phase2_abi_check_{std}.o"
            proc = self._compile(cc, std, "c", src, obj, public_inc)
            self.assertEqual(
                proc.returncode,
                0,
                f"phase2_abi_check.c ({std}) compile failed:\n{proc.stdout}\n{proc.stderr}",
            )
            self.assertTrue(obj.is_file())
            objs[std] = obj
        # Link/run the C99 fixture object to ensure the opaque-handle function compiles and links.
        main_c = self.work / "phase2_abi_fixture_main.c"
        main_bin = self.work / "phase2_abi_fixture_main"
        main_c.write_text(
            "extern int litenpu_phase2_public_abi_ok(void);\n"
            "int main(void) { return litenpu_phase2_public_abi_ok() == 0x00040000 ? 0 : 1; }\n",
            encoding="utf-8",
        )
        link = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", *public_inc,
             str(main_c), str(objs["c99"]), "-o", str(main_bin)],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(link.returncode, 0, f"fixture link failed:\n{link.stdout}\n{link.stderr}")
        run = subprocess.run(
            [str(main_bin)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(run.returncode, 0, f"fixture run failed:\n{run.stdout}\n{run.stderr}")

    # 3. Public header must not declare litenpu_linux_init; internal header must --------------------

    def test_03_linux_init_hidden_from_public_internal_declares(self) -> None:
        public_text = (_REPO_ROOT / "driver" / "include" / "litenpu.h").read_text(encoding="utf-8")
        self.assertNotIn("litenpu_linux_init", public_text,
                         "public litenpu.h must not declare or mention litenpu_linux_init")
        internal_text = (_REPO_ROOT / "driver" / "include" / "internal" / "litenpu_linux.h").read_text(
            encoding="utf-8"
        )
        self.assertRegex(
            internal_text,
            r"LITENPU_API\s+int\s+litenpu_linux_init\s*\(\s*void\s*\)\s*;",
            "internal litenpu_linux.h must declare LITENPU_API int litenpu_linux_init(void);",
        )
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        # Internal include sees the declaration.
        int_src = self.work / "internal_linux_init_probe.c"
        int_obj = self.work / "internal_linux_init_probe.o"
        int_src.write_text(
            '#include "litenpu_linux.h"\n'
            "int (*litenpu_phase2_linux_init_fn)(void) = litenpu_linux_init;\n",
            encoding="utf-8",
        )
        inc_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
        ]
        proc = self._compile(cc, "c99", "c", int_src, int_obj, inc_flags)
        self.assertEqual(proc.returncode, 0, f"internal litenpu_linux.h probe failed:\n{proc.stderr}")
        # Public-only header cannot resolve the symbol.
        bad_src = self.work / "public_linux_init_forbidden.c"
        bad_obj = self.work / "public_linux_init_forbidden.o"
        bad_src.write_text(
            '#include "litenpu.h"\n'
            "int litenpu_phase2_bad_probe(void) { return litenpu_linux_init(); }\n",
            encoding="utf-8",
        )
        proc = self._compile(cc, "c99", "c", bad_src, bad_obj, [f"-I{get_driver_include_dir()}"])
        self.assertNotEqual(proc.returncode, 0,
                            "public-only include must not compile a call to litenpu_linux_init")
        self.assertIn("litenpu_linux_init", proc.stderr)

    # 4. Production/mock library symbol export + public-only static auto-registration ---------------

    def test_04_library_symbol_export_and_public_static_auto_registration(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        nm_bin = shutil.which("nm")
        if cc is None or nm_bin is None or shutil.which("make") is None:
            self.skipTest("host C compiler / make / nm unavailable")
        self.assertIsNotNone(cc)
        self.assertIsNotNone(nm_bin)
        public_inc = [f"-I{get_driver_include_dir()}"]
        probe_src = self.work / "public_static_auto_reg_probe.c"
        probe_bin = self.work / "public_static_auto_reg_probe"
        probe_src.write_text(
            '#include <stdio.h>\n'
            '#include "litenpu.h"\n\n'
            "int main(void)\n"
            "{\n"
            "    litenpu_device_t *dev = NULL;\n"
            "    int rc;\n"
            "    rc = litenpu_open_uri(\"npu://99\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_INVALID_ARG || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL npu://99 rc=%d\\n\", rc);\n"
            "        return 1;\n"
            "    }\n"
            "    rc = litenpu_open(\"npu://not-a-bdf\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_INVALID_ARG || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL npu bdf rc=%d\\n\", rc);\n"
            "        return 2;\n"
            "    }\n"
            "    rc = litenpu_open_uri(\"npu_dev://0\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_NOT_FOUND || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL legacy npu_dev rc=%d\\n\", rc);\n"
            "        return 6;\n"
            "    }\n"
            "    rc = litenpu_open_uri(\"soc://\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_NOT_FOUND || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL legacy soc rc=%d\\n\", rc);\n"
            "        return 7;\n"
            "    }\n"
            "    rc = litenpu_open_uri(\"litex://\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_NOT_FOUND || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL legacy litex rc=%d\\n\", rc);\n"
            "        return 8;\n"
            "    }\n"
            "#ifdef LITENPU_PROBE_EXPECT_MOCK\n"
            "    rc = litenpu_open(\"mock://\", NULL, &dev);\n"
            "    if (rc != LITENPU_OK || dev == NULL) {\n"
            "        fprintf(stderr, \"FAIL mock open rc=%d\\n\", rc);\n"
            "        return 3;\n"
            "    }\n"
            "    if (litenpu_get_num_cores(dev) == 0u) {\n"
            "        litenpu_close(dev);\n"
            "        fprintf(stderr, \"FAIL mock cores\\n\");\n"
            "        return 4;\n"
            "    }\n"
            "    litenpu_close(dev);\n"
            "    dev = NULL;\n"
            "#else\n"
            "    rc = litenpu_open_uri(\"mock://\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_NOT_FOUND || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL prod mock rejection rc=%d\\n\", rc);\n"
            "        return 5;\n"
            "    }\n"
            "#endif\n"
            "    printf(\"PASS PUBLIC_STATIC_AUTO_REG\\n\");\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        for mode in ("prod", "mock"):
            with self.subTest(mode=mode):
                out = self._ensure_driver_build(mode)
                self.assertIsNotNone(out)
                assert out is not None  # type narrow
                lib_a = out / "liblitenpu.a"
                lib_so = out / "liblitenpu.so"
                self.assertTrue(lib_a.is_file(), f"missing {lib_a}")
                self.assertTrue(lib_so.is_file(), f"missing {lib_so}")

                nm_a = subprocess.run(
                    [nm_bin, "-g", "--defined-only", str(lib_a)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_a.returncode, 0, nm_a.stderr)
                self.assertIn("litenpu_linux_init", nm_a.stdout)
                self.assertIn("litenpu_backend_npu_dev_ops", nm_a.stdout)
                if mode == "mock":
                    self.assertIn("litenpu_backend_mock_ops", nm_a.stdout)
                else:
                    self.assertNotIn("litenpu_backend_mock_ops", nm_a.stdout)

                nm_so = subprocess.run(
                    [nm_bin, "-D", "--defined-only", str(lib_so)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_so.returncode, 0, nm_so.stderr)
                self.assertRegex(nm_so.stdout, r"\blitenpu_linux_init(?:@@|@|\b)")

                bin_path = self.work / f"public_static_auto_reg_probe_{mode}"
                extra = ["-DLITENPU_PROBE_EXPECT_MOCK=1"] if mode == "mock" else []
                comp = subprocess.run(
                    [
                        cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        *public_inc, *extra, str(probe_src), str(lib_a),
                        "-pthread", "-lm", "-o", str(bin_path),
                    ],
                    cwd=str(_REPO_ROOT), env=self.env,
                    capture_output=True, text=True, timeout=60, check=False,
                )
                self.assertEqual(
                    comp.returncode, 0,
                    f"public-only static link ({mode}) failed:\n{comp.stdout}\n{comp.stderr}",
                )
                run = subprocess.run(
                    [str(bin_path)], cwd=str(_REPO_ROOT), env=self.env,
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(
                    run.returncode, 0,
                    f"public-only auto-registration ({mode}) failed:\n{run.stdout}\n{run.stderr}",
                )
                self.assertIn("PASS PUBLIC_STATIC_AUTO_REG", run.stdout)

    # 5. Internal headers self-contained + composition/include-order checks -------------------------

    def test_05_internal_headers_self_contained_and_include_orders(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cc is None and cxx is None:
            self.skipTest("host C/C++ compiler unavailable")

        include_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{_REPO_ROOT / 'software' / 'include'}",
            f"-I{_REPO_ROOT / 'driver' / 'kernel' / 'include'}",
            f"-I{_REPO_ROOT / 'driver' / 'kernel' / 'include' / 'uapi'}",
        ]
        internal_headers = [
            "litenpu_backend.h",
            "litenpu_baremetal.h",
            "litenpu_bo.h",
            "litenpu_capability_gen.h",
            "litenpu_cmd_builder.h",
            "litenpu_context.h",
            "litenpu_driver.h",
            "litenpu_hw_regs.h",
            "litenpu_linux.h",
            "litenpu_package.h",
            "litenpu_plan.h",
            "litenpu_plan_loader.h",
            "litenpu_profile.h",
            "litenpu_reloc.h",
            "litenpu_runner.h",
            "litenpu_scheduler.h",
            "litenpu_session.h",
            "litenpu_types.h",
        ]
        compilers: list[tuple[str, str, str, str]] = []
        if cc is not None:
            compilers.append((cc, "c99", "c", ".c"))
        if cxx is not None:
            compilers.append((cxx, "c++17", "c++", ".cpp"))

        for compiler, std, _lang, ext in compilers:
            for hdr in internal_headers:
                with self.subTest(std=std, header=hdr):
                    src = self.work / f"hdr_{hdr.replace('.', '_')}_{std.replace('+', 'p')}{ext}"
                    obj = src.with_suffix(".o")
                    src.write_text(
                        f'#include "{hdr}"\n'
                        "int litenpu_phase2_header_probe(int x) { return x + (int)sizeof(void *); }\n",
                        encoding="utf-8",
                    )
                    proc = self._compile(compiler, std, _lang, src, obj, include_flags)
                    self.assertEqual(
                        proc.returncode, 0,
                        f"standalone internal header {hdr} ({std}) failed:\n{proc.stderr}",
                    )

        pkg_asserts = (
            "#if defined(LITENPU_PKG_ABI_VERSION_MIN)\n"
            "#error \"legacy LITENPU_PKG_ABI_VERSION_MIN must not be defined\"\n"
            "#endif\n"
            "typedef char p2_pkg_ver[(LITENPU_PKG_ABI_VERSION == 6u) ? 1 : -1];\n"
            "typedef char p2_pkg_magic[(LITENPU_PKG_MAGIC == 0x4E4E584Cu) ? 1 : -1];\n"
            "typedef char p2_pkg_epi[(LITENPU_CHANNEL_EPILOGUE_BYTES == 12u) ? 1 : -1];\n"
        )
        plan_asserts = (
            "#if defined(LITENPU_PKG_ABI_VERSION_MIN)\n"
            "#error \"legacy LITENPU_PKG_ABI_VERSION_MIN must not be defined\"\n"
            "#endif\n"
            "typedef char p2_plan_abi[(LP_PKG_V6_ABI_VERSION == 6u) ? 1 : -1];\n"
            "typedef char p2_plan_magic[(LP_PKG_V6_MAGIC == 0x4E4E584Cu) ? 1 : -1];\n"
            "typedef char p2_plan_hdr[(sizeof(lp_pkg_v6_header_t) == 128) ? 1 : -1];\n"
            "typedef char p2_plan_geom[(sizeof(lp_hw_geometry_t) == 40) ? 1 : -1];\n"
            "typedef char p2_plan_hdr_bytes[(LP_PKG_V6_HEADER_BYTES == 128u) ? 1 : -1];\n"
        )
        hwregs_asserts = (
            "typedef char p2_hwdesc_size[(sizeof(litenpu_hw_tile_desc_t) == 64) ? 1 : -1];\n"
            "typedef char p2_hwabi[(LITENPU_ABI_VERSION == 3u) ? 1 : -1];\n"
            "typedef char p2_feat_cnn[(LITENPU_FEAT_CNN == 0x03u) ? 1 : -1];\n"
        )
        public_asserts = (
            "typedef char p2_context_handle[(sizeof(litenpu_context_t *) == sizeof(void *)) ? 1 : -1];\n"
            "typedef char p2_public_io[(sizeof(litenpu_io_info_t) == 64) ? 1 : -1];\n"
        )
        profile_asserts = "typedef char p2_profile_default[(LITENPU_PROFILE_ENABLED == 0) ? 1 : -1];\n"
        backend_asserts = (
            "typedef char p2_backend_ver[(LITENPU_BACKEND_OPS_ABI_VERSION == 1u) ? 1 : -1];\n"
            "typedef char p2_backend_size[(sizeof(litenpu_backend_ops_t) == "
            "(LITENPU_BACKEND_OPS_PTR_FIELDS * sizeof(void *))) ? 1 : -1];\n"
        )
        combined_asserts = pkg_asserts + hwregs_asserts + public_asserts + profile_asserts + backend_asserts
        compositions: list[tuple[str, list[str], str]] = [
            ("pkg_then_abi", ["litenpu_package.h", "litenpu_abi.h"], pkg_asserts),
            ("abi_then_pkg", ["litenpu_abi.h", "litenpu_package.h"], pkg_asserts),
            ("hwregs_then_abi", ["litenpu_hw_regs.h", "litenpu_abi.h"], hwregs_asserts),
            ("abi_then_hwregs", ["litenpu_abi.h", "litenpu_hw_regs.h"], hwregs_asserts),
            ("pkg_then_hwregs", ["litenpu_package.h", "litenpu_hw_regs.h"], pkg_asserts + hwregs_asserts),
            ("hwregs_then_pkg", ["litenpu_hw_regs.h", "litenpu_package.h"], pkg_asserts + hwregs_asserts),
            ("pkg_then_plan", ["litenpu_package.h", "litenpu_plan.h"], pkg_asserts + plan_asserts),
            ("plan_then_pkg", ["litenpu_plan.h", "litenpu_package.h"], pkg_asserts + plan_asserts),
            ("plan_then_loader", ["litenpu_plan.h", "litenpu_plan_loader.h"], plan_asserts),
            ("loader_then_plan", ["litenpu_plan_loader.h", "litenpu_plan.h"], plan_asserts),
            ("pub_then_ctx", ["litenpu.h", "litenpu_context.h"], public_asserts),
            ("ctx_then_pub", ["litenpu_context.h", "litenpu.h"], public_asserts),
            ("pub_then_pkg", ["litenpu.h", "litenpu_package.h"], pkg_asserts + public_asserts),
            ("pkg_then_pub", ["litenpu_package.h", "litenpu.h"], pkg_asserts + public_asserts),
            ("pub_then_profile", ["litenpu.h", "litenpu_profile.h"], public_asserts + profile_asserts),
            ("profile_then_pub", ["litenpu_profile.h", "litenpu.h"], public_asserts + profile_asserts),
            ("pub_then_backend", ["litenpu.h", "litenpu_backend.h"], public_asserts + backend_asserts),
            ("backend_then_pub", ["litenpu_backend.h", "litenpu.h"], public_asserts + backend_asserts),
            (
                "combined_public_internal",
                ["litenpu.h", "litenpu_context.h", "litenpu_package.h",
                 "litenpu_profile.h", "litenpu_backend.h"],
                combined_asserts,
            ),
            (
                "combined_internal_public",
                ["litenpu_backend.h", "litenpu_profile.h", "litenpu_package.h",
                 "litenpu_context.h", "litenpu.h"],
                combined_asserts,
            ),
        ]
        for compiler, std, _lang, ext in compilers:
            for tag, headers, asserts in compositions:
                with self.subTest(std=std, composition=tag):
                    src = self.work / f"compose_{tag}_{std.replace('+', 'p')}{ext}"
                    obj = src.with_suffix(".o")
                    src.write_text(
                        "\n".join(f'#include "{h}"' for h in headers) + "\n"
                        + asserts
                        + "int litenpu_phase2_compose_probe(void) { return 0; }\n",
                        encoding="utf-8",
                    )
                    proc = self._compile(compiler, std, _lang, src, obj, include_flags)
                    self.assertEqual(
                        proc.returncode, 0,
                        f"composition {tag} ({std}) failed:\n{proc.stderr}",
                    )

        # Removed v5 package symbols must not be declared by internal/public v6 headers.
        removed_probes = (
            ("litenpu_pkg_header_t", "litenpu_pkg_header_t p2_removed_pkg_header;"),
            ("litenpu_pkg_io_binding_t", "litenpu_pkg_io_binding_t p2_removed_io_binding;"),
            ("litenpu_pkg_layout64", "void p2_removed_layout64(void) { (void)litenpu_pkg_layout64(0, 0, 0, 0); }"),
        )
        for compiler, std, lang, ext in compilers:
            for tag, body in removed_probes:
                with self.subTest(std=std, removed_symbol=tag):
                    src = self.work / f"removed_{tag}_{std.replace('+', 'p')}{ext}"
                    obj = src.with_suffix(".o")
                    src.write_text(
                        '#include "litenpu_package.h"\n'
                        '#include "litenpu_abi.h"\n'
                        + body + "\n",
                        encoding="utf-8",
                    )
                    proc = self._compile(compiler, std, lang, src, obj, include_flags)
                    self.assertNotEqual(
                        proc.returncode, 0,
                        f"removed v5 symbol {tag} unexpectedly compiled ({std})",
                    )

    # 6. Backend ops contract ----------------------------------------------------------------------

    def test_06_backend_ops_abi_version_and_vtable_layout_static_asserts(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cc is None and cxx is None:
            self.skipTest("host C/C++ compiler unavailable")
        header_text = (_REPO_ROOT / "driver" / "include" / "internal" / "litenpu_backend.h").read_text(
            encoding="utf-8"
        )
        self.assertRegex(header_text, r"#define\s+LITENPU_BACKEND_OPS_ABI_VERSION\s+1u\b")
        self.assertRegex(header_text, r"#define\s+LITENPU_BACKEND_OPS_PTR_FIELDS\s+12u\b")
        source = (
            '#include <stddef.h>\n'
            '#include "litenpu_backend.h"\n'
            + _portable_assert_macro()
            + "P2_SA(LITENPU_BACKEND_OPS_ABI_VERSION == 1u, abi_version);\n"
            + "P2_SA(LITENPU_BACKEND_OPS_PTR_FIELDS == 12u, ptr_fields);\n"
            + "P2_SA(sizeof(litenpu_backend_ops_t) == (12u * sizeof(void *)), struct_size);\n"
            + "P2_SA(LITENPU_BACKEND_OPS_STRUCT_SIZE == (uint32_t)sizeof(litenpu_backend_ops_t), macro_size);\n"
            + "int litenpu_phase2_backend_contract_probe(void) { return 0; }\n"
        )
        include_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
        ]
        for compiler, std, lang, ext in (
            ((cc, "c99", "c", ".c") if cc is not None else None),
            ((cxx, "c++17", "c++", ".cpp") if cxx is not None else None),
        ):
            if compiler is None:
                continue
            src = self.work / f"backend_contract_{std.replace('+', 'p')}{ext}"
            obj = src.with_suffix(".o")
            src.write_text(source, encoding="utf-8")
            proc = self._compile(compiler, std, lang, src, obj, include_flags)
            self.assertEqual(proc.returncode, 0, f"backend contract ({std}) failed:\n{proc.stderr}")

    # 7. Profile header semantics ------------------------------------------------------------------

    def test_07_profile_header_disabled_noops_and_enabled_smoke(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        include_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
        ]
        disabled_src = (
            "#include <stdio.h>\n"
            '#include "litenpu_profile.h"\n'
            "#if LITENPU_PROFILE_ENABLED != 0\n"
            '#error "LITENPU_PROFILE_ENABLED must default to 0"\n'
            "#endif\n"
            "typedef char p2_profile_schema[(LITENPU_PROFILE_SCHEMA_VERSION == 1u) ? 1 : -1];\n"
            "typedef char p2_profile_phases[(LITENPU_PROFILE_PHASE_COUNT == 12u) ? 1 : -1];\n"
            "typedef char p2_profile_counters[(LITENPU_PROFILE_COUNTER_COUNT == 16u) ? 1 : -1];\n"
            "static int g_side_effect_calls = 0;\n"
            "static int bump(void) { g_side_effect_calls++; return 1; }\n"
            "int main(void)\n"
            "{\n"
            "    litenpu_profile_counters_t c;\n"
            "    int live = 0;\n"
            "    uint32_t i;\n"
            "    litenpu_profile_init(&c);\n"
            "    LITENPU_PROFILE_MARK(&c, bump());\n"
            "    LITENPU_PROFILE_COUNTER(&c, bump());\n"
            "    LITENPU_PROFILE_ADD(&c, bump(), bump());\n"
            "    if (g_side_effect_calls == -1) { live = bump(); }\n"
            "    LITENPU_PROFILE_MARK(NULL, 0);\n"
            "    LITENPU_PROFILE_COUNTER(NULL, 0);\n"
            "    LITENPU_PROFILE_ADD(NULL, 0, 0);\n"
            "    if (g_side_effect_calls != 0) return 1;\n"
            "    if (live != 0) return 2;\n"
            "    for (i = 0u; i < LITENPU_PROFILE_PHASE_COUNT; ++i) {\n"
            "        if (c.phases[i] != 0ULL) return 3;\n"
            "    }\n"
            "    for (i = 0u; i < LITENPU_PROFILE_COUNTER_COUNT; ++i) {\n"
            "        if (c.counters[i] != 0ULL) return 4;\n"
            "    }\n"
            '    printf("PASS PROFILE_DISABLED\\n");\n'
            "    return 0;\n"
            "}\n"
        )
        run = self._compile_and_run_c(cc, "c99", "profile_disabled_probe", disabled_src, include_flags)
        self.assertEqual(run.returncode, 0, f"disabled profile probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS PROFILE_DISABLED", run.stdout)

        # Disabled hooks must not evaluate arguments / reference symbols in generated code.
        sym_src = self.work / "profile_disabled_symbols.c"
        sym_obj = self.work / "profile_disabled_symbols.o"
        sym_src.write_text(
            '#include "litenpu_profile.h"\n'
            "extern int profile_disabled_arg_symbol(void);\n"
            "void litenpu_phase2_profile_symbol_probe(litenpu_profile_counters_t *c)\n"
            "{\n"
            "    (void)c;\n"
            "    LITENPU_PROFILE_MARK(c, profile_disabled_arg_symbol());\n"
            "    LITENPU_PROFILE_COUNTER(c, profile_disabled_arg_symbol());\n"
            "    LITENPU_PROFILE_ADD(c, profile_disabled_arg_symbol(), profile_disabled_arg_symbol());\n"
            "}\n",
            encoding="utf-8",
        )
        comp = self._compile(cc, "c99", "c", sym_src, sym_obj, include_flags)
        self.assertEqual(comp.returncode, 0, f"disabled profile symbol probe failed:\n{comp.stderr}")
        nm_bin = shutil.which("nm")
        if nm_bin is not None:
            nm = subprocess.run([nm_bin, "-u", str(sym_obj)],
                                capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(nm.returncode, 0, nm.stderr)
            self.assertNotIn("profile_disabled_arg_symbol", nm.stdout)
            self.assertNotIn("litenpu_profile", nm.stdout)

        enabled_src = (
            "#include <stdio.h>\n"
            '#include "litenpu_profile.h"\n'
            "#if LITENPU_PROFILE_ENABLED != 1\n"
            '#error "LITENPU_PROFILE_ENABLED build override not applied"\n'
            "#endif\n"
            "static int bump(void) { return 5; }\n"
            "int main(void)\n"
            "{\n"
            "    litenpu_profile_counters_t c;\n"
            "    litenpu_profile_init(&c);\n"
            "    LITENPU_PROFILE_MARK(&c, LITENPU_PROFILE_PHASE_SESSION_RUN);\n"
            "    LITENPU_PROFILE_MARK(&c, LITENPU_PROFILE_PHASE_SESSION_RUN);\n"
            "    LITENPU_PROFILE_COUNTER(&c, LITENPU_PROFILE_COUNTER_HW_LAYERS);\n"
            "    LITENPU_PROFILE_ADD(&c, LITENPU_PROFILE_COUNTER_SYNC_BYTES, 123);\n"
            "    LITENPU_PROFILE_ADD(&c, LITENPU_PROFILE_COUNTER_SYNC_BYTES, bump());\n"
            "    LITENPU_PROFILE_MARK(NULL, LITENPU_PROFILE_PHASE_SYNC);\n"
            "    LITENPU_PROFILE_COUNTER(NULL, LITENPU_PROFILE_COUNTER_ERRORS);\n"
            "    LITENPU_PROFILE_ADD(NULL, LITENPU_PROFILE_COUNTER_ERRORS, 9);\n"
            "    if (c.phases[LITENPU_PROFILE_PHASE_SESSION_RUN] != 2ULL) return 1;\n"
            "    if (c.counters[LITENPU_PROFILE_COUNTER_HW_LAYERS] != 1ULL) return 2;\n"
            "    if (c.counters[LITENPU_PROFILE_COUNTER_SYNC_BYTES] != 128ULL) return 3;\n"
            "    if (c.counters[LITENPU_PROFILE_COUNTER_ERRORS] != 0ULL) return 4;\n"
            '    printf("PASS PROFILE_ENABLED\\n");\n'
            "    return 0;\n"
            "}\n"
        )
        run = self._compile_and_run_c(
            cc, "c99", "profile_enabled_probe", enabled_src, include_flags,
            extra_flags=["-DLITENPU_PROFILE_ENABLED=1"],
        )
        self.assertEqual(run.returncode, 0, f"enabled profile probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS PROFILE_ENABLED", run.stdout)

    # 8. v6-only package acceptance + clean rejects (legacy v4/v5/unknown ABI and corruption) ----

    def test_08_package_abi_v6_only_accept_and_clean_reject(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")

        cfg = HardwareConfig(features=HWFeature.CNN)
        model = _build_v6_fixture_model()
        onnx_path = self.work / "v6_fixture.onnx"
        onnx.save(model, str(onnx_path))
        compiled = compile_onnx_to_package(str(onnx_path), hw_config=cfg)
        alias = pb.build_v6_package_from_onnx(str(onnx_path), hw_config=cfg)
        self.assertEqual(alias.pkg_bytes, compiled.pkg_bytes)
        valid_v6 = bytes(compiled.pkg_bytes)

        self.assertEqual(LITENPU_PKG_ABI_VERSION, 6)
        self.assertEqual(compiled.header.abi_version, 6)
        parsed = parse_package(valid_v6, hw_config=cfg)
        self.assertIsInstance(parsed, ps.ParsedPackage)
        self.assertEqual(parsed.header.magic, LITENPU_PKG_MAGIC)
        self.assertEqual(parsed.header.abi_version, 6)
        self.assertEqual(parsed.header.magic, int(ps.PKG_V6_MAGIC))
        self.assertEqual(parsed.header.abi_version, int(ps.PKG_V6_ABI_VERSION))
        self.assertEqual(parsed.plan_header.schema_version, int(ps.LP_PLAN_SCHEMA_VERSION))
        self.assertEqual(parsed.hw_geometry, ps.hw_geometry_from_hw_config(cfg))
        self.assertEqual(parsed.required_features, int(compiled.header.required_features))
        parsed_schema = ps.parse_v6_package(
            valid_v6,
            expected_hw_geometry=ps.hw_geometry_from_hw_config(cfg),
            feature_mask=int(cfg.feature_mask),
        )
        self.assertEqual(parsed_schema.header, parsed.header)
        self.assertEqual(parsed_schema.plan_header, parsed.plan_header)
        self.assertEqual(compiled.header.num_io_bindings, int(parsed.plan_header.num_io))
        self.assertEqual(parsed.constants[:4], b"LCP2")
        regions = pp.split_constants_regions(parsed.constants)
        io_recs = pp.unpack_v6_io_records(regions["io_records"])
        self.assertEqual(len(io_recs), int(parsed.plan_header.num_io))
        self.assertEqual(
            [rec.name for rec in io_recs],
            [*compiled.graph_ir.input_names, *compiled.graph_ir.output_names],
        )
        self.assertEqual([rec.direction for rec in io_recs], [0, 1])

        # Independent v6 oracle accepts and executes the compiled package.
        emu = GoldenTileEmulator(valid_v6, hw_config=cfg)
        self.assertEqual(emu.header.abi_version, 6)
        self.assertEqual(emu.header.magic, LITENPU_PKG_MAGIC)
        self.assertEqual(len(emu.layers), len(parsed.steps))
        q_in = np.zeros(tuple(compiled.graph_ir.input_nchw_shape), dtype=np.int8)
        self.assertGreaterEqual(np.asarray(emu.run(q_in)).size, 1)

        # Compiler CLI emits the same deterministic v6 package + v6 metadata.
        cli_pkg = self.work / "cli_v6_fixture.pkg.bin"
        cli_meta = self.work / "cli_v6_fixture.json"
        for path in (cli_pkg, cli_meta):
            if path.exists():
                path.unlink()
        cli = subprocess.run(
            [
                sys.executable, "compiler/cli.py",
                "--model", str(onnx_path),
                "--output", str(cli_pkg),
                "--meta-json", str(cli_meta),
                "--quiet",
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(cli.returncode, 0, f"compiler CLI failed:\n{cli.stdout}\n{cli.stderr}")
        self.assertEqual(cli_pkg.read_bytes(), valid_v6)
        self.assertEqual(parse_package(cli_pkg.read_bytes(), hw_config=cfg).header.abi_version, 6)
        meta = json.loads(cli_meta.read_text(encoding="utf-8"))
        self.assertEqual(meta["abi_version"], 6)
        self.assertEqual(meta["pkg_bytes"], len(valid_v6))
        self.assertEqual(meta["schema"], "litenpu_v6_package_metadata_v1")
        self.assertEqual(build_metadata_dict(compiled), compiled.metadata)
        hdr_c = format_c_header(valid_v6, compiled)
        self.assertIn("#define LITENPU_MODEL_PKG_ABI_VERSION  6u", hdr_c)
        self.assertNotIn("LITENPU_PKG_ABI_VERSION_MIN", hdr_c)

        # v6-only ABI predicate + absence of legacy MIN macro/type (C helper probe).
        abi_probe_src = r'''
#include <stdio.h>
#include "litenpu_package.h"
#include "litenpu_abi.h"
#if !defined(LITENPU_PKG_ABI_VERSION) || (LITENPU_PKG_ABI_VERSION != 6u)
#error "LITENPU_PKG_ABI_VERSION must be 6"
#endif
#if defined(LITENPU_PKG_ABI_VERSION_MIN)
#error "LITENPU_PKG_ABI_VERSION_MIN must not be defined"
#endif
int main(void)
{
    if (litenpu_pkg_abi_supported(0u) != 0) return 2;
    if (litenpu_pkg_abi_supported(4u) != 0) return 3;
    if (litenpu_pkg_abi_supported(5u) != 0) return 4;
    if (litenpu_pkg_abi_supported(6u) != 1) return 5;
    if (litenpu_pkg_abi_supported(7u) != 0) return 6;
    if (litenpu_pkg_abi_supported(99u) != 0) return 7;
    printf("PASS ABI_V6_ONLY\n");
    return 0;
}
'''
        abi_run = self._compile_and_run_c(
            cc, "c99", "v6_abi_predicate_probe", abi_probe_src,
            [
                f"-I{get_driver_include_dir()}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{_REPO_ROOT / 'software' / 'include'}",
            ],
        )
        self.assertEqual(abi_run.returncode, 0, f"C ABI predicate probe failed:\n{abi_run.stdout}\n{abi_run.stderr}")
        self.assertIn("PASS ABI_V6_ONLY", abi_run.stdout)
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED"))

        # Build deterministic legacy-ABI + corrupted-v6 negative fixtures (never accepted).
        fixtures: list[tuple[str, bytes, int]] = []
        for abi in (0, 3, 4, 5, 7, 99, 0xFFFFFFFF):
            minimal = struct.pack("<II", LITENPU_PKG_MAGIC, abi)
            fixtures.append((f"legacy_abi_{abi:x}.bin", minimal, int(ps.LP_ERR_BAD_ABI)))
        for abi in (4, 5, 99):
            mutated = bytearray(valid_v6)
            struct.pack_into("<I", mutated, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), abi)
            mutated[-1] ^= 0xFF
            fixtures.append((f"v6_full_mut_abi_{abi}.bin", bytes(mutated), int(ps.LP_ERR_BAD_ABI)))

        bad_magic = bytearray(valid_v6)
        struct.pack_into("<I", bad_magic, 0, 0xDEADBEEF)
        fixtures.append(("bad_magic_full.bin", bytes(bad_magic), int(ps.LP_ERR_BAD_MAGIC)))
        fixtures.append(("bad_magic_min.bin", struct.pack("<II", 0xDEADBEEF, 6), int(ps.LP_ERR_BAD_MAGIC)))

        bad_crc_payload = bytearray(valid_v6)
        bad_crc_payload[-17] ^= 0x5A
        fixtures.append(("bad_crc_payload.bin", bytes(bad_crc_payload), int(ps.LP_ERR_CRC_MISMATCH)))
        bad_crc_header = bytearray(valid_v6)
        old_crc = struct.unpack_from(
            "<I", bad_crc_header, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32)
        )[0]
        struct.pack_into(
            "<I", bad_crc_header, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
            old_crc ^ 0xFFFFFFFF,
        )
        fixtures.append(("bad_crc_header.bin", bytes(bad_crc_header), int(ps.LP_ERR_CRC_MISMATCH)))

        for label, blob in (
            ("empty", b""),
            ("short_4", valid_v6[:4]),
            ("short_header_7", valid_v6[:7]),
            ("short_header_8", valid_v6[:8]),
            ("short_header_63", valid_v6[:63]),
            ("short_header_127", valid_v6[:127]),
            ("header_only_128", valid_v6[:128]),
            ("truncated_minus_64", valid_v6[:-64]),
            ("truncated_minus_1", valid_v6[:-1]),
        ):
            fixtures.append((f"truncated_{label}.bin", blob, int(ps.LP_ERR_PKG_TRUNCATED)))

        for count in (0, 2):
            pkg = ps.build_v6_package(parsed.plan, exec_plan_count=count)
            fixtures.append((f"plan_count_{count}.bin", pkg, int(ps.LP_ERR_PLAN_COUNT)))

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

        # Write deterministic fixture files for C loader/driver end-to-end checks.
        pkg_dir = self.work / "pkg_fixtures"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "valid_v6.bin").write_bytes(valid_v6)
        for name, blob, _ in fixtures:
            (pkg_dir / name).write_bytes(blob)

        # C loader (`lp_pkg_load_and_validate_ctx`) accepts the v6 positive fixture + geometry/features.
        probe = _compile_v6_loader_probe(self.work, cc, self.env)
        valid_fields = _run_v6_loader_probe(
            probe, valid_v6, expect_rc=int(ps.LP_ERR_OK),
            geometry=ps.hw_geometry_from_hw_config(cfg),
            available_features=int(cfg.feature_mask),
            cwd=_REPO_ROOT, env=self.env,
        )
        self.assertEqual(valid_fields["load_rc"], "0")
        self.assertEqual(valid_fields["diag_code"], "0")

        code_names = {int(v): str(k) for k, v in ps.ERROR_CODES.items()}
        for name, blob, expected_code in fixtures:
            with self.subTest(fixture=name):
                # parse_package rejects deterministically with exact numeric code/name.
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(blob)
                err = cm.exception
                self.assertIsInstance(err, ValueError)
                self.assertIsInstance(err, ps.PlanValidationError)
                self.assertEqual(err.code, int(expected_code))
                self.assertEqual(err.code_name, code_names[int(expected_code)])
                with self.assertRaises(PackageParseError) as cm2:
                    parse_package(blob)
                self.assertEqual((cm2.exception.code, str(cm2.exception)), (err.code, str(err)))

                # plan_schema parser rejects deterministically with same numeric code.
                with self.assertRaises(ps.PlanValidationError) as cm_schema:
                    ps.parse_v6_package(blob)
                self.assertEqual(cm_schema.exception.code, int(expected_code))
                self.assertEqual(cm_schema.exception.code, err.code)

                # Clean-room oracle rejects independently with same numeric code.
                with self.assertRaises(V6PackageError) as cm_emu:
                    GoldenTileEmulator(blob)
                self.assertEqual(cm_emu.exception.code, int(expected_code))
                self.assertIsInstance(cm_emu.exception, ValueError)

                # C loader/validator returns the same deterministic code.
                c_fields = _run_v6_loader_probe(
                    probe, blob, expect_rc=int(expected_code),
                    cwd=_REPO_ROOT, env=self.env,
                )
                self.assertEqual(int(c_fields["load_rc"]), int(expected_code))
                self.assertEqual(int(c_fields["diag_code"]), int(expected_code))

                # BAD_ABI specifically reports the rejected ABI before payload parsing.
                if int(expected_code) == int(ps.LP_ERR_BAD_ABI):
                    self.assertEqual(err.code_name, "BAD_ABI")
                    self.assertIn("ABI version", str(err))

        # C driver model loader end-to-end accept/reject via public-only mock static library.
        make_bin = shutil.which("make")
        if make_bin is None:
            self.skipTest("make unavailable for C driver package fixture check")
        out_dir = self._ensure_driver_build("mock")
        self.assertIsNotNone(out_dir)
        assert out_dir is not None
        driver_probe_src = self.work / "c_driver_pkg_fixture_probe.c"
        driver_probe_bin = self.work / "c_driver_pkg_fixture_probe"
        expected_layers = len(parsed.steps)
        driver_probe_src.write_text(
            r'''#include <stdio.h>
#include <stdlib.h>
#include "litenpu.h"

static int expect_load(litenpu_device_t *dev, const char *path, int expected,
                       unsigned expected_layers)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    unsigned char *buf = NULL;
    size_t n = 0u;
    litenpu_model_t *model = NULL;
    int rc;

    if (fp == NULL) { fprintf(stderr, "FAIL open %s\n", path); return 1; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return 2; }
    sz = ftell(fp);
    if (sz < 0) { fclose(fp); return 3; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return 4; }
    n = (size_t)sz;
    buf = (unsigned char *)malloc(n > 0u ? n : 1u);
    if (buf == NULL) { fclose(fp); return 5; }
    if (n > 0u && fread(buf, 1u, n, fp) != n) { free(buf); fclose(fp); return 6; }
    fclose(fp);
    rc = litenpu_model_load_buffer(dev, buf, n, NULL, &model);
    free(buf);
    if (rc != expected) {
        fprintf(stderr, "FAIL %s expected=%d got=%d\n", path, expected, rc);
        if (model != NULL) litenpu_model_destroy(model);
        return 7;
    }
    if (expected == LITENPU_OK) {
        litenpu_model_info_t info;
        if (model == NULL) return 8;
        if (litenpu_model_get_info(model, &info) != LITENPU_OK ||
            info.num_layers != expected_layers) {
            fprintf(stderr, "FAIL %s layers=%u expected=%u\n", path,
                    (unsigned)info.num_layers, expected_layers);
            litenpu_model_destroy(model);
            return 9;
        }
        litenpu_model_destroy(model);
    } else if (model != NULL) {
        litenpu_model_destroy(model);
        return 10;
    }
    return 0;
}

int main(int argc, char **argv)
{
    litenpu_device_t *dev = NULL;
    int i;
    int rc = 0;
    if (argc < 4 || ((argc - 1) % 3) != 0) return 64;
    if (litenpu_open("mock://?onchip_kb=0", NULL, &dev) != LITENPU_OK || dev == NULL) return 65;
    for (i = 1; i + 2 < argc; i += 3) {
        rc |= expect_load(dev, argv[i], atoi(argv[i + 1]),
                          (unsigned)strtoul(argv[i + 2], NULL, 0));
    }
    litenpu_close(dev);
    if (rc == 0) printf("PASS C_DRIVER_V6_PKG_FIXTURES\n");
    return (rc == 0) ? 0 : 1;
}
''',
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                f"-I{get_driver_include_dir()}", str(driver_probe_src),
                str(out_dir / "liblitenpu.a"), "-pthread", "-lm", "-o", str(driver_probe_bin),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            comp.returncode, 0,
            f"C driver fixture probe compile failed:\n{comp.stdout}\n{comp.stderr}",
        )
        args = [str(driver_probe_bin), str(pkg_dir / "valid_v6.bin"), "0", str(expected_layers)]
        for name, _blob, expected_code in fixtures:
            args.extend([str(pkg_dir / name), str(int(expected_code)), "0"])
        run = subprocess.run(
            args, cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"C driver fixture probe failed:\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("PASS C_DRIVER_V6_PKG_FIXTURES", run.stdout)

    # 9. A-03 contract generator --check + tamper reverse gate -------------------------------------

    def test_09_contract_generator_check_and_tamper_gate(self) -> None:
        env = get_tool_env(include_vivado=False)
        gen_rels = [
            "compiler/_contract_gen.py",
            "driver/include/internal/litenpu_capability_gen.h",
            "driver/kernel/include/uapi/litenpu_contract_gen.h",
        ]
        repo_before = {rel: hashlib.sha256((_REPO_ROOT / rel).read_bytes()).hexdigest() for rel in gen_rels}
        check = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check"],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            check.returncode, 0,
            f"gen_contracts.py --check failed:\nSTDOUT:\n{check.stdout}\nSTDERR:\n{check.stderr}",
        )
        self.assertIn("Contract check OK", check.stdout)

        base = get_build_dir("refactor", "P4", "TESTA", "test_abi_compat", "contract_tamper")
        shutil.rmtree(base, ignore_errors=True)
        root = base / "root"
        out = base / "out"
        (root / "spec").mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            _REPO_ROOT / "spec" / "capability_geometry.json",
            root / "spec" / "capability_geometry.json",
        )
        rel_root = _rel_to_repo(root)
        rel_out = _rel_to_repo(out)
        write = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--write",
                "--root", rel_root, "--output-dir", rel_out,
            ],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            write.returncode, 0,
            f"gen_contracts.py --write fixture failed:\n{write.stdout}\n{write.stderr}",
        )
        for rel in gen_rels:
            generated = out / rel
            self.assertTrue(generated.is_file(), f"generator did not write {rel}")
            self.assertEqual(
                generated.read_bytes(), (_REPO_ROOT / rel).read_bytes(),
                f"generated fixture differs from committed {rel}",
            )
        check_fixture = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--check",
                "--root", rel_root, "--output-dir", rel_out,
            ],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(check_fixture.returncode, 0, check_fixture.stderr)
        for rel in gen_rels:
            with self.subTest(tampered=rel):
                generated = out / rel
                original = generated.read_text(encoding="utf-8")
                marker = "\n# tampered\n" if rel.endswith(".py") else "\n/* tampered */\n"
                generated.write_text(original + marker, encoding="utf-8")
                tampered = subprocess.run(
                    [
                        sys.executable, "tools/gen_contracts.py", "--check",
                        "--root", rel_root, "--output-dir", rel_out,
                    ],
                    cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertNotEqual(
                    tampered.returncode, 0,
                    f"gen_contracts.py --check accepted tampered {rel}:\n{tampered.stdout}\n{tampered.stderr}",
                )
                self.assertIn(f"STALE {rel}", tampered.stderr)
                generated.write_text(original, encoding="utf-8")
        # Missing generated artifact must also be reported stale.
        missing = out / gen_rels[0]
        original = missing.read_text(encoding="utf-8")
        missing.unlink()
        absent = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--check",
                "--root", rel_root, "--output-dir", rel_out,
            ],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertNotEqual(absent.returncode, 0)
        self.assertIn(f"STALE {gen_rels[0]}", absent.stderr)
        missing.write_text(original, encoding="utf-8")
        # Repository generated artifacts must remain untouched by the fixture tamper test.
        repo_after = {rel: hashlib.sha256((_REPO_ROOT / rel).read_bytes()).hexdigest() for rel in gen_rels}
        self.assertEqual(repo_before, repo_after)

        # Cross-language constants: spec -> generated Python -> C/UAPI/public headers.
        spec = json.loads(
            (_REPO_ROOT / "spec" / "capability_geometry.json").read_text(encoding="utf-8")
        )
        from litenpu.compiler import _contract_gen  # noqa: WPS433

        self.assertEqual(_contract_gen.PKG_MAGIC, spec["abi"]["pkg_magic"])
        self.assertEqual(_contract_gen.PKG_ABI_VERSION, spec["abi"]["pkg_abi_version"])
        self.assertEqual(spec["abi"]["pkg_abi_version"], 6)
        self.assertEqual(_contract_gen.PKG_ABI_VERSION, 6)
        self.assertEqual(_contract_gen.PKG_ABI_VERSION, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(_contract_gen.PKG_MAGIC, LITENPU_PKG_MAGIC)
        self.assertEqual(LITENPU_PKG_ABI_VERSION, 6)
        self.assertFalse(hasattr(_contract_gen, "PKG_ABI_VERSION_MIN"))
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN"))
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED"))
        self.assertNotIn("pkg_abi_version_min", spec["abi"])
        spec_text = (_REPO_ROOT / "spec" / "capability_geometry.json").read_text(encoding="utf-8")
        self.assertNotIn("pkg_abi_version_min", spec_text)
        cap_text = (_REPO_ROOT / "driver/include/internal/litenpu_capability_gen.h").read_text(
            encoding="utf-8"
        )
        uapi_text = (_REPO_ROOT / "driver/kernel/include/uapi/litenpu_contract_gen.h").read_text(
            encoding="utf-8"
        )
        public_text = (_REPO_ROOT / "driver/include/litenpu.h").read_text(encoding="utf-8")
        abi_text = (_REPO_ROOT / "software/include/litenpu_abi.h").read_text(encoding="utf-8")
        for rel in gen_rels:
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("PKG_ABI_VERSION_MIN", text, f"legacy MIN symbol in {rel}")
        self.assertNotIn("LITENPU_PKG_ABI_VERSION_MIN", abi_text)
        self.assertRegex(abi_text, r"#define\s+LITENPU_PKG_ABI_VERSION\s+6u\b")
        self.assertRegex(cap_text, rf"#define\s+LITENPU_PKG_ABI_VERSION\s+{int(spec['abi']['pkg_abi_version'])}u\b")
        self.assertRegex(cap_text, rf"#define\s+LITENPU_PKG_MAGIC\s+0x{int(spec['abi']['pkg_magic']):08X}u\b")
        self.assertRegex(uapi_text, rf"#define\s+NPU_CONTRACT_HW_ABI_VERSION\s+{int(spec['abi']['hw_abi_version'])}u\b")
        self.assertRegex(public_text, rf"#define\s+LITENPU_MAX_CORES\s+{int(spec['abi']['max_cores'])}u\b")
        for name, val in spec["features"]["bits"].items():
            self.assertIn(f"LITENPU_FEAT_{name}", cap_text)
            self.assertIn(f"NPU_CONTRACT_FEAT_{name}", uapi_text)
            self.assertIn(f"LITENPU_FEAT_{name}", public_text)
            self.assertEqual(int(_contract_gen.FEATURE_BITS[name]), int(val))

    # 10. Public load/admission diagnostic ABI snapshot + export/map contract ---------------------

    def test_10_public_load_diag_abi_snapshot_exports_and_map(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        public_inc = [f"-I{get_driver_include_dir()}"]
        source = (
            '#include <stddef.h>\n'
            '#include "litenpu.h"\n'
            + _portable_assert_macro()
            + "P2_SA(sizeof(litenpu_load_diag_t) == 64u, load_diag_size);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, code) == 0u, diag_code);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, cause) == 4u, diag_cause);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, section_id) == 8u, diag_section);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, reserved0) == 10u, diag_reserved0);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, step_index) == 12u, diag_step);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, tile_index) == 16u, diag_tile);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, field_offset) == 20u, diag_field);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, expected) == 24u, diag_expected);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, actual) == 32u, diag_actual);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, required_bytes) == 40u, diag_req);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, available_bytes) == 48u, diag_avail);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, required_onchip_bytes) == 56u, diag_req_oc);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, available_onchip_bytes) == 60u, diag_avail_oc);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_NONE == 0, cause_none);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM == 4, cause_dev_oom);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM == 5, cause_oc_oom);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED == 6, cause_pool);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL == 7, cause_arena);\n"
            + "int litenpu_phase5_load_diag_abi_probe(void)\n"
            + "{\n"
            + "    void (*init_fn)(litenpu_load_diag_t *) = litenpu_load_diag_init;\n"
            + "    const char *(*name_fn)(litenpu_load_diag_cause_t) = litenpu_load_diag_cause_name;\n"
            + "    int (*load_fn)(litenpu_device_t *, const void *, size_t,\n"
            + "                   const litenpu_model_cfg_t *, litenpu_model_t **,\n"
            + "                   litenpu_load_diag_t *) = litenpu_model_load_buffer_ex;\n"
            + "    int (*get_fn)(const litenpu_model_t *, litenpu_load_diag_t *) =\n"
            + "        litenpu_model_get_load_diag;\n"
            + "    int (*ctx_fn)(const litenpu_model_t *, const litenpu_context_cfg_t *,\n"
            + "                  litenpu_context_t **, litenpu_load_diag_t *) =\n"
            + "        litenpu_model_create_context_ex;\n"
            + "    litenpu_load_diag_t d;\n"
            + "    litenpu_load_diag_init(&d);\n"
            + "    return (init_fn != NULL && name_fn != NULL && load_fn != NULL &&\n"
            + "            get_fn != NULL && ctx_fn != NULL &&\n"
            + "            d.code == LITENPU_OK && d.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&\n"
            + "            name_fn(LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM) != NULL) ? 0 : 1;\n"
            + "}\n"
        )
        src = self.work / "public_load_diag_abi_probe.c"
        obj = self.work / "public_load_diag_abi_probe.o"
        src.write_text(source, encoding="utf-8")
        for std in ("c99", "c11"):
            proc = self._compile(cc, std, "c", src, obj, public_inc)
            self.assertEqual(
                proc.returncode, 0,
                f"public load diag ABI probe ({std}) failed:\n{proc.stdout}\n{proc.stderr}",
            )
            self.assertTrue(obj.is_file())

        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cxx is not None:
            cxx_src = self.work / "public_load_diag_abi_probe.cpp"
            cxx_obj = self.work / "public_load_diag_abi_probe_cpp17.o"
            cxx_src.write_text(source, encoding="utf-8")
            proc = self._compile(cxx, "c++17", "c++", cxx_src, cxx_obj, public_inc)
            self.assertEqual(
                proc.returncode, 0,
                f"public load diag ABI probe (c++17) failed:\n{proc.stdout}\n{proc.stderr}",
            )

        # Version-script export map snapshot: all new public symbols must be global.
        new_symbols = (
            "litenpu_load_diag_init",
            "litenpu_load_diag_cause_name",
            "litenpu_model_load_buffer_ex",
            "litenpu_model_get_load_diag",
            "litenpu_model_create_context_ex",
        )
        map_text = (_REPO_ROOT / "driver" / "liblitenpu.map").read_text(encoding="utf-8")
        for sym in new_symbols:
            self.assertRegex(map_text, rf"(?m)^\s*{re.escape(sym)};\s*$",
                             f"missing {sym} in driver/liblitenpu.map")
        public_text = (_REPO_ROOT / "driver" / "include" / "litenpu.h").read_text(encoding="utf-8")
        for sym in new_symbols:
            self.assertRegex(
                public_text,
                rf"LITENPU_API\s+[^;]*\b{re.escape(sym)}\s*\(",
                f"public litenpu.h missing LITENPU_API declaration for {sym}",
            )

        # Reject any accidental internal diagnostic type leak in the public header.
        self.assertNotIn("lp_load_diag_t", public_text)
        self.assertNotIn("litenpu_runtime_diag_t", public_text)

        # Built prod/mock static + shared libraries must export the new symbols.
        nm_bin = shutil.which("nm")
        if nm_bin is None or shutil.which("make") is None:
            self.skipTest("nm/make unavailable for library export snapshot")
        assert nm_bin is not None
        for mode in ("prod", "mock"):
            with self.subTest(mode=mode):
                out = self._ensure_driver_build(mode)
                self.assertIsNotNone(out)
                assert out is not None
                nm_a = subprocess.run(
                    [nm_bin, "-g", "--defined-only", str(out / "liblitenpu.a")],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_a.returncode, 0, nm_a.stderr)
                nm_so = subprocess.run(
                    [nm_bin, "-D", "--defined-only", str(out / "liblitenpu.so")],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_so.returncode, 0, nm_so.stderr)
                for sym in new_symbols:
                    self.assertIn(sym, nm_a.stdout, f"{sym} missing from {mode} liblitenpu.a")
                    self.assertRegex(
                        nm_so.stdout,
                        rf"\b{re.escape(sym)}(?:@@|@|\b)",
                        f"{sym} not exported from {mode} liblitenpu.so",
                    )

        # Public-only compile+link+run against the production static library.
        out = self._ensure_driver_build("prod")
        self.assertIsNotNone(out)
        assert out is not None
        link_src = self.work / "public_load_diag_link_probe.c"
        link_bin = self.work / "public_load_diag_link_probe"
        link_src.write_text(
            '#include <stdio.h>\n'
            '#include "litenpu.h"\n'
            "int main(void)\n"
            "{\n"
            "    litenpu_load_diag_t d;\n"
            "    litenpu_load_diag_init(&d);\n"
            "    if (d.code != LITENPU_OK || d.cause != LITENPU_LOAD_DIAG_CAUSE_NONE) return 1;\n"
            "    if (litenpu_load_diag_cause_name(LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM) == NULL) return 2;\n"
            "    printf(\"PASS PUBLIC_LOAD_DIAG_LINK\\n\");\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                *public_inc, str(link_src), str(out / "liblitenpu.a"),
                "-pthread", "-lm", "-o", str(link_bin),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            comp.returncode, 0,
            f"public load diag link probe failed:\n{comp.stdout}\n{comp.stderr}",
        )
        run = subprocess.run(
            [str(link_bin)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(run.returncode, 0, f"link probe run failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS PUBLIC_LOAD_DIAG_LINK", run.stdout)


if __name__ == "__main__":
    unittest.main()
