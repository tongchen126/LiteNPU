#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2/3B ABI/header/capability/packaging contract tests (Phase 3B clean tree).

Fast host-only tests (no board access, no slow Migen simulations):
  * public `litenpu.h` self-contained strict C99/C++17 compile and ABI snapshot;
  * removed public `litenpu_linux_init()` declaration, internal declaration and
    public-header-only static-link auto-registration;
  * internal header self-containment and include-order compositions;
  * backend ops v1 vtable contract, profile no-op/enabled semantics, and clean-tree
    rejection of removed legacy URI aliases (`npu_dev://`, `soc://`, `litex://`);
  * deterministic current-v5/v4 package acceptance and corruption rejection (Phase 2
    historical baseline retained until the Phase 4 v6-only switch; E-09 clean-build
    adds no old-version compatibility promise);
  * A-03 single-source contract generator `--check` and tamper reverse test.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_LAYOUT_NCHW,
    IO_PREPACK_NONE,
    ActType,
    ChannelEpilogue,
    DType,
    HardwareConfig,
    HWFeature,
    LayerDesc,
    LayerFlags,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED,
    LITENPU_PKG_MAGIC,
    OpType,
    PackageHeader,
    PackageIOBinding,
    align_up,
    compute_crc32,
    get_build_dir,
    get_tool_env,
    pack_package_flags,
    pack_package_io_bindings,
    package_trailer_layout,
    unpack_package_io_bindings,
)
from litenpu.compiler.packer import parse_package  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_include_dir,
    get_driver_internal_include_dir,
)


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


# Deterministic Package Fixture Generation ----------------------------------------------------------

def _package_fixture_parts() -> tuple[LayerDesc, bytes, bytes, list[PackageIOBinding]]:
    layer = LayerDesc(
        op_type         = int(OpType.GEMM),
        act_type        = int(ActType.RELU),
        in_dtype        = int(DType.INT8),
        w_dtype         = int(DType.INT8),
        out_dtype       = int(DType.INT8),
        flags           = int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
        in_h            = 1,
        in_w            = 1,
        in_c            = 16,
        out_h           = 1,
        out_w           = 1,
        out_c           = 16,
        m_padded        = 16,
        n_padded        = 16,
        k_padded        = 16,
        in_arena_off    = 0,
        out_arena_off   = 64,
        clamp_min       = -128,
        clamp_max       = 127,
        in_zp           = 0,
        out_zp          = 0,
    )
    weights = bytes(((i * 37 + 11) & 0xFF) for i in range(256))
    epi_rec = ChannelEpilogue(effective_bias=-17, mult=0x12345, rshift=7, w_zp=-3).pack()
    epilogue = epi_rec * 16
    bindings = [
        PackageIOBinding(
            direction         = IO_DIR_INPUT,
            dtype             = int(DType.INT8),
            zp                = 0,
            ndim              = 4,
            arena_offset      = 0,
            byte_size         = 16,
            row_stride_bytes  = 4,
            scale             = 0.0625,
            shape0            = 1,
            shape1            = 4,
            shape2            = 2,
            shape3            = 2,
            name              = "input",
            layout            = IO_LAYOUT_NCHW,
            prepack_kind      = IO_PREPACK_NONE,
            prepack_pad_value = 0,
            prepack_flags     = 0,
        ),
        PackageIOBinding(
            direction         = IO_DIR_OUTPUT,
            dtype             = int(DType.INT8),
            zp                = 0,
            ndim              = 4,
            arena_offset      = 64,
            byte_size         = 16,
            row_stride_bytes  = 4,
            scale             = 0.125,
            shape0            = 1,
            shape1            = 4,
            shape2            = 2,
            shape3            = 2,
            name              = "output",
            layout            = IO_LAYOUT_NCHW,
            prepack_kind      = IO_PREPACK_NONE,
            prepack_pad_value = 0,
            prepack_flags     = 0,
        ),
    ]
    return layer, weights, epilogue, bindings


def _build_deterministic_package(abi_version: int = LITENPU_PKG_ABI_VERSION) -> bytes:
    """Build a deterministic current-schema package byte image using `common` helpers/CRC32."""
    layer, weights, epilogue, bindings = _package_fixture_parts()
    layers_bytes = layer.pack()
    layers_end = PackageHeader.SIZE_BYTES + len(layers_bytes)
    weights_offset = align_up(layers_end, 64)
    epilogue_offset = align_up(weights_offset + len(weights), 64)
    trailer_off = align_up(max(layers_end, weights_offset + len(weights),
                               epilogue_offset + len(epilogue)), 64)
    trailer = pack_package_io_bindings(bindings)
    payload = (
        layers_bytes
        + b"\x00" * (weights_offset - layers_end)
        + weights
        + b"\x00" * (epilogue_offset - (weights_offset + len(weights)))
        + epilogue
        + b"\x00" * (trailer_off - (epilogue_offset + len(epilogue)))
        + trailer
    )
    hdr = PackageHeader(
        magic           = LITENPU_PKG_MAGIC,
        abi_version     = int(abi_version),
        flags           = pack_package_flags(int(HWFeature.CNN), 8, 0),
        num_layers      = 1,
        arena_bytes     = 256,
        input_offset    = 0,
        input_bytes     = 16,
        output_offset   = 64,
        output_bytes    = 16,
        tile_m          = 16,
        tile_n          = 16,
        tile_k          = 16,
        reserved_u8     = len(bindings),
        input_dtype     = int(DType.INT8),
        output_dtype    = int(DType.INT8),
        input_zp        = 0,
        output_zp       = 0,
        weights_offset  = weights_offset,
        weights_bytes   = len(weights),
        epilogue_offset = epilogue_offset,
        epilogue_bytes  = len(epilogue),
        payload_crc32   = compute_crc32(payload),
    )
    assert package_trailer_layout(hdr) == (trailer_off, len(bindings),
                                           PackageHeader.SIZE_BYTES + len(payload))
    return hdr.pack() + payload


class TestABICompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P3B", "test_t4", "test_abi_compat")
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
            "    litenpu_tensor_view_init(&view);\n"
            "    return (ctx == NULL && dev == NULL && bo == NULL && model == NULL &&\n"
            "            sess == NULL && dlg == NULL && view.ndim == 0u &&\n"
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
            "litenpu_profile.h",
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
            "typedef char p2_pkg_size[(sizeof(litenpu_pkg_header_t) == 64) ? 1 : -1];\n"
            "typedef char p2_layer_size[(sizeof(litenpu_layer_desc_t) == 64) ? 1 : -1];\n"
            "typedef char p2_io_size[(sizeof(litenpu_pkg_io_binding_t) == 64) ? 1 : -1];\n"
            "typedef char p2_pkg_ver[(LITENPU_PKG_ABI_VERSION == 5u) ? 1 : -1];\n"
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

    # 8. Deterministic package fixtures (historical v5 + baseline v4) and corruption rejection -----

    def test_08_package_abi_v5_v4_accept_and_corruption_reject(self) -> None:
        valid5 = _build_deterministic_package(LITENPU_PKG_ABI_VERSION)
        self.assertEqual(valid5, _build_deterministic_package(LITENPU_PKG_ABI_VERSION),
                         "package fixture generation must be deterministic")
        hdr5, layers5, weights5, epilogue5 = parse_package(valid5)
        self.assertEqual(hdr5.magic, LITENPU_PKG_MAGIC)
        self.assertEqual(hdr5.abi_version, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(hdr5.abi_version, 5)
        self.assertEqual(hdr5.num_io_bindings, 2)
        self.assertEqual(len(layers5), 1)
        self.assertEqual(layers5[0].op_type, int(OpType.GEMM))
        self.assertEqual(bytes(weights5), _package_fixture_parts()[1])
        self.assertEqual(bytes(epilogue5), _package_fixture_parts()[2])
        bindings5 = unpack_package_io_bindings(valid5, hdr5)
        self.assertEqual([b.name for b in bindings5], ["input", "output"])
        self.assertTrue(all(b.prepack_kind == IO_PREPACK_NONE for b in bindings5))

        # Historical Phase 2 baseline: current-v5 parser still accepts v4..v5 until the Phase 4
        # v6-only switch; v6 clean-reject negative tests live in the Phase 3A plan/package tests.
        valid4 = _build_deterministic_package(LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED)
        self.assertEqual(LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED, 4)
        hdr4, layers4, weights4, epilogue4 = parse_package(valid4)
        self.assertEqual(hdr4.abi_version, 4)
        self.assertEqual(len(layers4), 1)
        self.assertEqual(bytes(weights4), _package_fixture_parts()[1])
        self.assertEqual(bytes(epilogue4), _package_fixture_parts()[2])
        bindings4 = unpack_package_io_bindings(valid4, hdr4)
        self.assertEqual([b.name for b in bindings4], ["input", "output"])
        self.assertTrue(all(b.prepack_kind == IO_PREPACK_NONE for b in bindings4))

        # Bad magic.
        bad_magic = bytearray(valid5)
        bad_magic[0:4] = (0xDEADBEEF).to_bytes(4, "little")
        with self.assertRaises(ValueError) as cm:
            parse_package(bytes(bad_magic))
        self.assertIn("magic", str(cm.exception).lower())
        with self.assertRaises(ValueError):
            PackageHeader.unpack(bytes(bad_magic[:64]))

        # Bad CRC (payload byte flip and header CRC mismatch).
        bad_crc_payload = bytearray(valid5)
        bad_crc_payload[64 + 17] ^= 0x5A
        with self.assertRaises(ValueError) as cm:
            parse_package(bytes(bad_crc_payload))
        self.assertIn("crc", str(cm.exception).lower())
        bad_crc_header = bytearray(valid5)
        bad_crc_header[60:64] = ((hdr5.payload_crc32 ^ 0xFFFFFFFF) & 0xFFFFFFFF).to_bytes(4, "little")
        with self.assertRaises(ValueError) as cm:
            parse_package(bytes(bad_crc_header))
        self.assertIn("crc", str(cm.exception).lower())

        # Truncated buffers at header/table/payload/trailer boundaries.
        for label, blob in (
            ("short_header", valid5[:63]),
            ("header_only", valid5[:64]),
            ("short_layers", valid5[:96]),
            ("no_trailer", valid5[:-64]),
            ("one_byte_short", valid5[:-1]),
        ):
            with self.subTest(truncated=label):
                with self.assertRaises(ValueError):
                    parse_package(blob)
        with self.assertRaises(ValueError):
            PackageHeader.unpack(valid5[:63])

        # Unsupported package ABI versions (legacy v3 and far-future v99).
        for bad_ver in (3, 99):
            with self.subTest(abi_version=bad_ver):
                raw = bytearray(valid5)
                raw[4:8] = bad_ver.to_bytes(4, "little")
                with self.assertRaises(ValueError) as cm:
                    parse_package(bytes(raw))
                self.assertIn("abi", str(cm.exception).lower())
                with self.assertRaises(ValueError):
                    PackageHeader.unpack(bytes(raw[:64]))

        # Write deterministic fixture files for C helper/driver end-to-end checks.
        pkg_dir = self.work / "pkg_fixtures"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        fixtures = {
            "valid_v5.bin": valid5,
            "valid_v4.bin": valid4,
            "bad_magic.bin": bytes(bad_magic),
            "bad_crc.bin": bytes(bad_crc_payload),
            "truncated_short.bin": valid5[:63],
            "truncated_payload.bin": valid5[:-64],
            "bad_ver_3.bin": valid5[:4] + (3).to_bytes(4, "little") + valid5[8:],
            "bad_ver_99.bin": valid5[:4] + (99).to_bytes(4, "little") + valid5[8:],
        }
        for name, blob in fixtures.items():
            (pkg_dir / name).write_bytes(blob)

        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable for C package helper/driver checks")
        self.assertIsNotNone(cc)

        helper_src = (
            "#include <stdio.h>\n"
            "#include <string.h>\n"
            '#include "litenpu_package.h"\n'
            '#include "litenpu_abi.h"\n'
            "int main(void)\n"
            "{\n"
            "    litenpu_pkg_header_t h;\n"
            "    litenpu_pkg_io_binding_t b;\n"
            "    uint64_t trailer = 0u, total = 0u;\n"
            "    uint32_t io_cnt = 0u, storage = 0u, rows = 0u;\n"
            "    if (litenpu_pkg_abi_supported(3u) != 0) return 1;\n"
            "    if (litenpu_pkg_abi_supported(4u) != 1) return 2;\n"
            "    if (litenpu_pkg_abi_supported(5u) != 1) return 3;\n"
            "    if (litenpu_pkg_abi_supported(99u) != 0) return 4;\n"
            "    memset(&h, 0, sizeof(h));\n"
            "    h.num_layers = 1u; h.reserved_u8 = 2u;\n"
            "    h.weights_offset = 128u; h.weights_bytes = 256u;\n"
            "    h.epilogue_offset = 384u; h.epilogue_bytes = 192u;\n"
            "    if (litenpu_pkg_layout64(&h, &trailer, &io_cnt, &total) != LITENPU_PKG_LAYOUT_OK ||\n"
            "        trailer != 576u || io_cnt != 2u || total != 704u) return 5;\n"
            "    h.reserved_u8 = 128u;\n"
            "    if (litenpu_pkg_layout64(&h, &trailer, &io_cnt, &total) != LITENPU_PKG_LAYOUT_TRUNCATED) return 6;\n"
            "    h.reserved_u8 = 2u; h.weights_offset = 64u; h.weights_bytes = 16u;\n"
            "    if (litenpu_pkg_layout64(&h, &trailer, &io_cnt, &total) != LITENPU_PKG_LAYOUT_BOUNDS) return 7;\n"
            "    memset(&b, 0, sizeof(b));\n"
            "    b.direction = 0u; b.dtype = 1u; b.ndim = 4u;\n"
            "    b.byte_size = 16u; b.row_stride_bytes = 4u;\n"
            "    b.shape[0] = 1u; b.shape[1] = 4u; b.shape[2] = 2u; b.shape[3] = 2u;\n"
            "    b.reserved[0] = 1u; b.reserved[1] = 1u; b.reserved[2] = 252u;\n"
            "    if (litenpu_io_binding_prepack_kind(&b) != LITENPU_IO_PREPACK_CH_PAD_NHWC) return 8;\n"
            "    if (litenpu_io_binding_prepack_pad(&b) != 252u) return 9;\n"
            "    if (litenpu_io_binding_logical_channels(&b) != 4u) return 10;\n"
            "    if (litenpu_io_binding_logical_rows(&b, &rows) != 0 || rows != 4u) return 11;\n"
            "    if (litenpu_io_binding_storage_bytes(&b, &storage) != 0 || storage != 16u) return 12;\n"
            '    printf("PASS C_PACKAGE_HELPERS\\n");\n'
            "    return 0;\n"
            "}\n"
        )
        run = self._compile_and_run_c(
            cc, "c99", "c_package_helpers_probe", helper_src,
            [
                f"-I{get_driver_include_dir()}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{_REPO_ROOT / 'software' / 'include'}",
            ],
        )
        self.assertEqual(run.returncode, 0, f"C package helper probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS C_PACKAGE_HELPERS", run.stdout)

        # C driver model loader end-to-end accept/reject via public-only static library.
        make_bin = shutil.which("make")
        if make_bin is None:
            self.skipTest("make unavailable for C driver package fixture check")
        out_dir = self._ensure_driver_build("mock")
        self.assertIsNotNone(out_dir)
        assert out_dir is not None
        driver_probe_src = self.work / "c_driver_pkg_fixture_probe.c"
        driver_probe_bin = self.work / "c_driver_pkg_fixture_probe"
        driver_probe_src.write_text(
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            '#include "litenpu.h"\n\n'
            "static int expect_load(litenpu_device_t *dev, const char *path, int expected)\n"
            "{\n"
            "    FILE *fp = fopen(path, \"rb\");\n"
            "    unsigned char buf[4096];\n"
            "    size_t n;\n"
            "    litenpu_model_t *model = NULL;\n"
            "    int rc;\n"
            "    if (fp == NULL) { fprintf(stderr, \"FAIL open %s\\n\", path); return 1; }\n"
            "    n = fread(buf, 1u, sizeof(buf), fp);\n"
            "    fclose(fp);\n"
            "    rc = litenpu_model_load_buffer(dev, buf, n, NULL, &model);\n"
            "    if (rc != expected) {\n"
            "        fprintf(stderr, \"FAIL %s expected=%d got=%d\\n\", path, expected, rc);\n"
            "        if (model != NULL) litenpu_model_destroy(model);\n"
            "        return 2;\n"
            "    }\n"
            "    if (expected == LITENPU_OK) {\n"
            "        litenpu_model_info_t info;\n"
            "        if (model == NULL) return 3;\n"
            "        if (litenpu_model_get_info(model, &info) != LITENPU_OK || info.num_layers != 1u) {\n"
            "            litenpu_model_destroy(model);\n"
            "            return 4;\n"
            "        }\n"
            "        litenpu_model_destroy(model);\n"
            "    } else if (model != NULL) {\n"
            "        litenpu_model_destroy(model);\n"
            "        return 5;\n"
            "    }\n"
            "    return 0;\n"
            "}\n\n"
            "int main(int argc, char **argv)\n"
            "{\n"
            "    litenpu_device_t *dev = NULL;\n"
            "    int rc = 0;\n"
            "    if (argc != 9) return 64;\n"
            "    if (litenpu_open(\"mock://\", NULL, &dev) != LITENPU_OK || dev == NULL) return 65;\n"
            "    rc |= expect_load(dev, argv[1], LITENPU_OK);\n"
            "    rc |= expect_load(dev, argv[2], LITENPU_OK);\n"
            "    rc |= expect_load(dev, argv[3], LITENPU_ERR_BAD_MAGIC);\n"
            "    rc |= expect_load(dev, argv[4], LITENPU_ERR_CRC_MISMATCH);\n"
            "    rc |= expect_load(dev, argv[5], LITENPU_ERR_PKG_TRUNCATED);\n"
            "    rc |= expect_load(dev, argv[6], LITENPU_ERR_PKG_TRUNCATED);\n"
            "    rc |= expect_load(dev, argv[7], LITENPU_ERR_BAD_ABI);\n"
            "    rc |= expect_load(dev, argv[8], LITENPU_ERR_BAD_ABI);\n"
            "    litenpu_close(dev);\n"
            "    if (rc == 0) printf(\"PASS C_DRIVER_PKG_FIXTURES\\n\");\n"
            "    return (rc == 0) ? 0 : 1;\n"
            "}\n",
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
        order = [
            "valid_v5.bin", "valid_v4.bin", "bad_magic.bin", "bad_crc.bin",
            "truncated_short.bin", "truncated_payload.bin", "bad_ver_3.bin", "bad_ver_99.bin",
        ]
        run = subprocess.run(
            [str(driver_probe_bin), *[str(pkg_dir / n) for n in order]],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"C driver fixture probe failed:\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("PASS C_DRIVER_PKG_FIXTURES", run.stdout)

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

        base = get_build_dir("refactor", "P3B", "test_t4", "test_abi_compat", "contract_tamper")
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
        self.assertEqual(_contract_gen.PKG_ABI_VERSION_MIN, spec["abi"]["pkg_abi_version_min"])
        self.assertEqual(_contract_gen.PKG_ABI_VERSION, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(_contract_gen.PKG_MAGIC, LITENPU_PKG_MAGIC)
        cap_text = (_REPO_ROOT / "driver/include/internal/litenpu_capability_gen.h").read_text(
            encoding="utf-8"
        )
        uapi_text = (_REPO_ROOT / "driver/kernel/include/uapi/litenpu_contract_gen.h").read_text(
            encoding="utf-8"
        )
        public_text = (_REPO_ROOT / "driver/include/litenpu.h").read_text(encoding="utf-8")
        self.assertRegex(cap_text, rf"#define\s+LITENPU_PKG_ABI_VERSION\s+{int(spec['abi']['pkg_abi_version'])}u\b")
        self.assertRegex(cap_text, rf"#define\s+LITENPU_PKG_MAGIC\s+0x{int(spec['abi']['pkg_magic']):08X}u\b")
        self.assertRegex(uapi_text, rf"#define\s+NPU_CONTRACT_HW_ABI_VERSION\s+{int(spec['abi']['hw_abi_version'])}u\b")
        self.assertRegex(public_text, rf"#define\s+LITENPU_MAX_CORES\s+{int(spec['abi']['max_cores'])}u\b")
        for name, val in spec["features"]["bits"].items():
            self.assertIn(f"LITENPU_FEAT_{name}", cap_text)
            self.assertIn(f"NPU_CONTRACT_FEAT_{name}", uapi_text)
            self.assertIn(f"LITENPU_FEAT_{name}", public_text)
            self.assertEqual(int(_contract_gen.FEATURE_BITS[name]), int(val))


if __name__ == "__main__":
    unittest.main()
