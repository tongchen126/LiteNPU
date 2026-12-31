#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1/3B guardrails: removed legacy backends/stack, shared source manifest, and production assets only."""

from __future__ import annotations

import ast
import fnmatch
import importlib
import importlib.util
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

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from tools import check_layers as cl  # noqa: E402


def _make_var(text: str, name: str) -> str:
    """Return the right-hand side of a simple (possibly backslash-continued) Make variable."""
    out: list[str] = []
    in_var = False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0]
        if not in_var:
            match = re.match(
                rf"^\s*{re.escape(name)}\s*(?::=|\+=|\?=|=)\s*(.*)$",
                line,
            )
            if match is None:
                continue
            in_var = True
            rhs = match.group(1).strip()
        else:
            rhs = line.strip()
        continued = rhs.endswith("\\")
        if continued:
            rhs = rhs[:-1].strip()
        if rhs:
            out.append(rhs)
        if not continued:
            break
    return " ".join(out)


class TestPhase1Guardrails(unittest.TestCase):
    def test_01_deleted_backends_absent_and_no_production_references(self) -> None:
        self.assertFalse(
            (_REPO_ROOT / "driver" / "backends" / "backend_linux_uio.c").exists(),
            "deleted legacy Linux UIO backend file must remain absent",
        )
        self.assertFalse(
            (_REPO_ROOT / "driver" / "backends" / "backend_pcie.c").exists(),
            "deleted legacy PCIe backend file must remain absent",
        )

        roots = "compiler,core,soc,software,driver,frontend,adapters,targets,deploy,bench".split(",")
        root_files = "setup.py,common.py,__init__.py".split(",")
        source_suffixes = {
            ".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".sh", ".mk", ".ld", ".toml",
        }
        skip_dirs = {".git", "build", "__pycache__", ".Xil", "litenpu.egg-info"}
        forbidden = (
            "backend_linux_uio,backend_pcie,"
            "litenpu_backend_linux_uio_ops,litenpu_backend_pcie_ops,"
            "pcie_find_xilinx_sysfs_resource0,"
            "uio://,linux_uio://,devmem://,pcie://,pcie_linux://,"
            "npu_dev://,soc://,litex://,"
            "legacy_lxsl,build_scheduler_firmware,get_firmware_dir,"
            "get_src_dir,get_host_sources,get_litex_sources,"
            "litenpu_scheduler_fw,scheduler_fw,"
            "software/src,software/include/litenpu_runtime.h,"
            "software/include/litenpu_scheduler.h,"
            "LXSLClient,encode_lxsl_frame,parse_scheduler_serial_log,wait_scheduler_ready,"
            "c_sw,migen_sim,HostCSW,LITENPU_SERIAL_,LITENPU_JOB_ABI_VERSION,"
            "LITENPU_JOB_MAGIC,JobTableHeader,JobDesc,JobState,JobFlags,SerialCmd,"
            "SchedDebugLevel,LITENPU_SCHED_DEBUG_,litenpu_hal_sw_,litenpu_hal_litex,"
            "LITENPU_JOB_FLAG_,litenpu_job_table_t,litenpu_job_desc_t,"
            "litenpu_job_state_t,litenpu_hal_sched_,LITENPU_BAKED_,"
            "pack_job_table,unpack_job_table,LITENPU_SOURCE_SERIAL_UART"
        ).split(",")
        # Removed harness `xsim` tier token, while existing RTL docs may name the
        # Vivado `xsim` simulator tool in backticked tool-discipline prose.
        xsim_tier_re = re.compile(r"(?<!Vivado `)(?<!in `)\bxsim\b")

        scan_files: list[Path] = []
        for rel in root_files:
            path = _REPO_ROOT / rel
            if path.is_file():
                scan_files.append(path)
        for top in roots:
            base = _REPO_ROOT / top
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                if not path.is_file():
                    continue
                if any(part in skip_dirs for part in path.relative_to(_REPO_ROOT).parts):
                    continue
                if path.suffix in source_suffixes or path.name == "Makefile":
                    scan_files.append(path)

        hits: list[str] = []
        for path in scan_files:
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rel = path.relative_to(_REPO_ROOT).as_posix()
            # P8.S6 generated operator metadata (compiler/_op_registry_gen.py)
            # carries the schema field name `cs_build_desc_switch_case`, whose
            # letters contain `c_sw`; sanitize that exact schema key before the
            # legacy token substring scan so `c_sw` is still rejected everywhere
            # else (standalone or embedded in other identifiers).
            legacy_text = text.replace(
                "cs_build_desc_switch_case", "<frozen_switch_schema_key>"
            )
            for token in forbidden:
                if token in legacy_text:
                    hits.append(f"{rel}: {token}")
            if xsim_tier_re.search(text):
                hits.append(f"{rel}: xsim")
        self.assertEqual(
            hits,
            [],
            f"production references to removed legacy backends/URIs/stack: {hits}",
        )

    def test_02_shared_source_manifest_and_makefile_consumers(self) -> None:
        manifest_path = _REPO_ROOT / "driver" / "sources.mk"
        self.assertTrue(manifest_path.is_file(), "driver/sources.mk manifest is required")
        manifest = manifest_path.read_text(encoding="utf-8")

        for var in "LITENPU_DRIVER_COMMON_SRCS,LITENPU_DRIVER_COMMON_HDRS".split(","):
            rhs = _make_var(manifest, var)
            self.assertIn("wildcard", rhs, f"{var} must expand a wildcard over driver/common")
            self.assertIn("common/*.", rhs, f"{var} must target driver/common")
        self.assertTrue(list((_REPO_ROOT / "driver" / "common").glob("*.c")))

        groups = (
            (
                "LITENPU_DRIVER_BACKEND_PROD_SRCS",
                "backends",
                "linux_platform.c,linux_backends_init.c,linux_file_io.c,backend_npu_dev.c",
            ),
            (
                "LITENPU_DRIVER_BACKEND_MOCK_SRCS",
                "backends",
                "backend_mock.c,mock_tile_exec.c",
            ),
            (
                "LITENPU_DRIVER_BACKEND_BAREMETAL_SRCS",
                "backends",
                "backend_baremetal.c",
            ),
            (
                "LITENPU_DRIVER_KERNEL_SHARED_SRCS",
                "common",
                "litenpu_bo.c,litenpu_reloc_binding.c,litenpu_scheduler.c,"
                "litenpu_scheduler_wait.c",
            ),
            (
                "LITENPU_DRIVER_KERNEL_SHARED_HDRS",
                "common",
                "litenpu_internal.h",
            ),
        )
        for var, subdir, expected_csv in groups:
            rhs = _make_var(manifest, var)
            self.assertTrue(rhs, f"{var} missing from driver/sources.mk")
            names = re.findall(r"(?:common|backends)/([A-Za-z0-9_]+\.[ch])\b", rhs)
            expected = [n for n in expected_csv.split(",") if n]
            self.assertEqual(sorted(names), sorted(expected), f"{var} mismatch: {rhs}")
            for name in names:
                self.assertTrue(
                    (_REPO_ROOT / "driver" / subdir / name).is_file(),
                    f"{var} references missing file driver/{subdir}/{name}",
                )

        internal_rhs = _make_var(
            manifest, "LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS"
        )
        self.assertTrue(
            internal_rhs,
            "LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS missing from driver/sources.mk",
        )
        self.assertNotIn("wildcard", internal_rhs)
        internal_names = re.findall(
            r"include/internal/([A-Za-z0-9_]+\.h)\b", internal_rhs
        )
        self.assertEqual(
            sorted(internal_names),
            sorted(cl.KERNEL_SHARED_ALLOWED_INTERNAL_HEADERS),
        )
        for name in internal_names:
            self.assertTrue(
                (_REPO_ROOT / "driver" / "include" / "internal" / name).is_file(),
                f"kernel shared internal header missing: driver/include/internal/{name}",
            )

        prod_rhs = _make_var(manifest, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        self.assertNotIn("mock", prod_rhs)
        for deleted in "backend_linux_uio.c,backend_pcie.c".split(","):
            self.assertNotIn(deleted, manifest)

        makefile_vars = {
            "driver/Makefile": (
                "LITENPU_DRIVER_COMMON_SRCS",
                "LITENPU_DRIVER_BACKEND_PROD_SRCS",
                "LITENPU_DRIVER_BACKEND_MOCK_SRCS",
                "LITENPU_ENABLE_MOCK_BACKEND",
            ),
            "deploy/baremetal/Makefile": (
                "LITENPU_DRIVER_COMMON_SRCS",
                "LITENPU_DRIVER_BACKEND_BAREMETAL_SRCS",
            ),
            "driver/kernel/Makefile": (
                "LITENPU_DRIVER_KERNEL_SHARED_SRCS",
                "LITENPU_DRIVER_KERNEL_SHARED_HDRS",
                "LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS",
            ),
        }
        for rel, required_vars in makefile_vars.items():
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertRegex(
                text,
                r"(?m)^\s*include\s+\S*sources\.mk\s*$",
                f"{rel} must include driver/sources.mk",
            )
            for var in required_vars:
                self.assertIn(var, text, f"{rel} must consume {var} from the shared manifest")
            for deleted in "backend_linux_uio.c,backend_pcie.c".split(","):
                self.assertNotIn(deleted, text, f"{rel} must not reference deleted {deleted}")

        driver_mk = (_REPO_ROOT / "driver" / "Makefile").read_text(encoding="utf-8")
        self.assertIn("BACKEND_SRCS := $(LITENPU_DRIVER_BACKEND_PROD_SRCS)", driver_mk)
        self.assertIn("ifeq ($(LITENPU_ENABLE_MOCK_BACKEND),1)", driver_mk)
        self.assertIn("BACKEND_SRCS += $(LITENPU_DRIVER_BACKEND_MOCK_SRCS)", driver_mk)
        self.assertNotIn("backend_mock.c", driver_mk)
        self.assertNotIn("mock_tile_exec.c", driver_mk)

        demo_bm_mk = (_REPO_ROOT / "deploy" / "baremetal" / "Makefile").read_text(encoding="utf-8")
        self.assertNotIn("driver/common/litenpu_bo.c", demo_bm_mk)
        self.assertNotIn("backend_baremetal.c", demo_bm_mk)

        kernel_mk = (_REPO_ROOT / "driver" / "kernel" / "Makefile").read_text(encoding="utf-8")
        self.assertNotIn("driver/common/litenpu_bo.c", kernel_mk)
        self.assertNotIn("driver/common/litenpu_scheduler.c", kernel_mk)

    def test_03_default_production_build_excludes_mock_and_rejects_removed_uris(self) -> None:
        cc = os.environ.get("CC", "").strip() or shutil.which("gcc")
        make_bin = shutil.which("make")
        if not cc or make_bin is None:
            self.skipTest("host C compiler / make unavailable")

        out_dir = get_build_dir(
            "refactor", "P3B", "guard_tests", "test_phase1_guardrails", "driver_default"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_rel = os.path.relpath(out_dir, _REPO_ROOT)
        env = get_tool_env(include_vivado=False)

        build_proc = subprocess.run(
            [
                make_bin,
                "-C",
                str(_REPO_ROOT / "driver"),
                "clean",
                "all",
                f"OUT_DIR={out_rel}",
                f"CC={cc}",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            build_proc.returncode,
            0,
            f"default driver build failed:\n{build_proc.stdout}\n{build_proc.stderr}",
        )
        lib_a = out_dir / "liblitenpu.a"
        lib_so = out_dir / "liblitenpu.so"
        self.assertTrue(lib_a.is_file())
        self.assertTrue(lib_so.is_file())

        nm_bin = shutil.which("nm")
        if nm_bin is not None:
            nm_proc = subprocess.run(
                [nm_bin, "-g", "--defined-only", str(lib_a)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(nm_proc.returncode, 0, nm_proc.stderr)
            self.assertIn("litenpu_backend_npu_dev_ops", nm_proc.stdout)
            for symbol in "litenpu_backend_mock_ops,litenpu_backend_linux_uio_ops,litenpu_backend_pcie_ops".split(","):
                self.assertNotIn(symbol, nm_proc.stdout)

        probe_c = out_dir / "uri_policy_probe.c"
        probe_bin = out_dir / "uri_policy_probe"
        probe_c.write_text(
            r"""
#include <stdio.h>
#include "litenpu.h"

int main(void)
{
    litenpu_device_t *dev = NULL;

    /* Public header exposes no platform init call; production backend auto-registers on open. */
    if (litenpu_open_uri("npu://99", NULL, &dev) != LITENPU_ERR_INVALID_ARG || dev != NULL) return 1;
    if (litenpu_open_uri("npu://not-a-bdf", NULL, &dev) != LITENPU_ERR_INVALID_ARG || dev != NULL) return 9;
    if (litenpu_open_uri("uio://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 2;
    if (litenpu_open_uri("linux_uio://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 3;
    if (litenpu_open_uri("devmem://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 4;
    if (litenpu_open_uri("pcie://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 5;
    if (litenpu_open_uri("pcie_linux://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 6;
    if (litenpu_open_uri("mock://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 7;
    if (litenpu_open_uri("UIO://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 8;
    if (litenpu_open_uri("npu_dev://0", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 10;
    if (litenpu_open_uri("soc://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 11;
    if (litenpu_open_uri("litex://", NULL, &dev) != LITENPU_ERR_NOT_FOUND || dev != NULL) return 12;

    printf("PASS PHASE1_URI_POLICY\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        compile_proc = subprocess.run(
            [
                cc,
                "-std=c11",
                f"-I{_REPO_ROOT / 'driver' / 'include'}",
                str(probe_c),
                str(lib_a),
                "-pthread",
                "-lm",
                "-o",
                str(probe_bin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"URI policy probe compile failed:\n{compile_proc.stdout}\n{compile_proc.stderr}",
        )
        run_proc = subprocess.run(
            [str(probe_bin)],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            run_proc.returncode,
            0,
            f"URI policy probe failed:\n{run_proc.stdout}\n{run_proc.stderr}",
        )
        self.assertIn("PASS PHASE1_URI_POLICY", run_proc.stdout)

    def test_04_legacy_stack_removed_and_production_assets_only(self) -> None:
        removed_paths = (
            "firmware/legacy_lxsl",
            "firmware/legacy_lxsl/firmware",
            "deploy/legacy_lxsl.py",
            "software/src",
            "software/include/litenpu_runtime.h",
            "software/include/litenpu_scheduler.h",
            "test/baremetal_lxsl",
            "test/c_fixtures/embedded_model_smoke.c",
            "test/profiling/c_sw.py",
            "test/profiling/driver_probe.c",
            "test/profiling/driver_probe.py",
            "test/profiling/families",
            "test/profiling/findings.py",
            "test/profiling/pipeline.py",
            "test/profiling/profile_model.py",
            "test/profiling/report.py",
            "test/test_v4_phase1c_causal_softmax.py",
            "test/test_v4_phase1d1_zynq_axi_xsim.py",
        )
        for rel in removed_paths:
            with self.subTest(removed=rel):
                self.assertFalse(
                    (_REPO_ROOT / rel).exists(),
                    f"removed legacy path must stay deleted: {rel}",
                )

        production_assets = (
            "software/pcie_boot_rom/main.c",
            "software/pcie_boot_rom/Makefile",
            "software/include/litenpu_abi.h",
            "software/include/litenpu_hal.h",
        )
        for rel in production_assets:
            with self.subTest(production_asset=rel):
                self.assertTrue(
                    (_REPO_ROOT / rel).is_file(),
                    f"missing retained production software asset: {rel}",
                )

        import litenpu.deploy as deploy
        import litenpu.software as software

        removed_software_helpers = (
            "build_scheduler_firmware",
            "get_firmware_dir",
            "get_src_dir",
            "get_host_sources",
            "get_litex_sources",
        )
        self.assertEqual(
            sorted(software.__all__),
            ["get_boot_rom_dir", "get_include_dir"],
        )
        for name in removed_software_helpers:
            with self.subTest(software_helper=name):
                self.assertFalse(
                    hasattr(software, name),
                    f"removed legacy software helper still exposed: {name}",
                )
                self.assertNotIn(name, software.__all__)
        self.assertEqual(
            Path(software.get_include_dir()).resolve(),
            (_REPO_ROOT / "software" / "include").resolve(),
        )
        self.assertTrue(Path(software.get_include_dir()).is_dir())
        self.assertEqual(
            Path(software.get_boot_rom_dir()).resolve(),
            (_REPO_ROOT / "software" / "pcie_boot_rom").resolve(),
        )
        self.assertTrue(Path(software.get_boot_rom_dir()).is_dir())

        software_src = (_REPO_ROOT / "software" / "__init__.py").read_text(
            encoding="utf-8"
        )
        software_tree = ast.parse(software_src, filename="software/__init__.py")
        top_level_defs = {
            node.name
            for node in software_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        self.assertEqual(top_level_defs, {"get_include_dir", "get_boot_rom_dir"})

        self.assertIsNone(importlib.util.find_spec("litenpu.deploy.legacy_lxsl"))
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("litenpu.deploy.legacy_lxsl")
        self.assertFalse(hasattr(deploy, "legacy_lxsl"))
        removed_deploy_exports = (
            "build_scheduler_firmware",
            "get_firmware_dir",
            "LXSLClient",
            "encode_lxsl_frame",
            "parse_scheduler_serial_log",
            "wait_scheduler_ready",
        )
        for name in removed_deploy_exports:
            with self.subTest(deploy_export=name):
                self.assertFalse(
                    hasattr(deploy, name),
                    f"removed legacy deploy helper still exposed: {name}",
                )
                self.assertNotIn(name, getattr(deploy, "__all__", []))

        setup_text = (_REPO_ROOT / "setup.py").read_text(encoding="utf-8")
        setup_tree = ast.parse(setup_text, filename="setup.py")
        packages = None
        package_data = None
        for node in ast.walk(setup_tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Name) and func.id == "setup"):
                continue
            for kw in node.keywords:
                if kw.arg == "packages":
                    packages = ast.literal_eval(kw.value)
                elif kw.arg == "package_data":
                    package_data = ast.literal_eval(kw.value)
        self.assertIsInstance(packages, list)
        self.assertIn("litenpu.software", packages)
        self.assertIsInstance(package_data, dict)
        software_patterns = package_data.get("litenpu.software")
        self.assertIsInstance(software_patterns, list)
        self.assertEqual(
            sorted(software_patterns),
            sorted([
                "include/litenpu_abi.h",
                "include/litenpu_hal.h",
                "pcie_boot_rom/*",
                "*.c",
                "*.h",
                "demo_linux/*.c",
                "post_linux/*.c",
                "post_host/*.c",
                "monitor/*.c",
                "monitor/README.md",
                "inference/README.md",
                "inference/et/*.cpp",
                "llm/README.md",
            ]),
        )
        software_dir = _REPO_ROOT / "software"
        matched_software_files: set[str] = set()
        for pattern in software_patterns:
            with self.subTest(software_package_data=pattern):
                self.assertNotIn("src/", pattern)
                self.assertNotIn("litenpu_runtime.h", pattern)
                self.assertNotIn("litenpu_scheduler.h", pattern)
                matches = [p for p in software_dir.glob(pattern) if p.is_file()]
                self.assertTrue(
                    matches,
                    f"litenpu.software package_data pattern {pattern!r} matches no files",
                )
                for match in matches:
                    matched_software_files.add(
                        match.relative_to(software_dir).as_posix()
                    )
        self.assertTrue(
            {
                "include/litenpu_abi.h",
                "include/litenpu_hal.h",
                "pcie_boot_rom/main.c",
                "pcie_boot_rom/Makefile",
            }.issubset(matched_software_files),
            matched_software_files,
        )
        allowed_software_files = {
            "include/litenpu_abi.h",
            "include/litenpu_hal.h",
            "litenpu_demo_suite.c",
            "litenpu_demo_suite.h",
        }
        allowed_software_prefixes = (
            "pcie_boot_rom/",
            "demo_linux/",
            "post_linux/",
            "post_host/",
            "monitor/",
            "inference/",
            "llm/",
        )
        for rel in matched_software_files:
            self.assertTrue(
                rel in allowed_software_files or rel.startswith(allowed_software_prefixes),
                f"unexpected legacy file packaged under litenpu.software: {rel}",
            )

    def test_05_backend_mode_switch_without_clean_rebuilds_libraries(self) -> None:
        cc = os.environ.get("CC", "").strip() or shutil.which("gcc")
        make_bin = shutil.which("make")
        nm_bin = shutil.which("nm")
        if not cc or make_bin is None or nm_bin is None:
            self.skipTest("host C compiler / make / nm unavailable")

        out_dir = get_build_dir(
            "refactor", "P3B", "guard_tests", "test_phase1_guardrails", "driver_switch"
        )
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_rel = os.path.relpath(out_dir, _REPO_ROOT)
        env = get_tool_env(include_vivado=False)
        lib_a = out_dir / "liblitenpu.a"
        lib_so = out_dir / "liblitenpu.so"
        mode_stamp = out_dir / ".backend_mode"
        prod_obj = out_dir / "obj" / "backend_linux_backends_init.o"
        mock_obj = out_dir / "obj_mock" / "backend_linux_backends_init.o"

        def build(mock: bool) -> None:
            cmd = [
                make_bin,
                "-C",
                str(_REPO_ROOT / "driver"),
                "all",
                f"OUT_DIR={out_rel}",
                f"CC={cc}",
            ]
            if mock:
                cmd.append("LITENPU_ENABLE_MOCK_BACKEND=1")
            proc = subprocess.run(
                cmd, env=env, capture_output=True, text=True, timeout=180, check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"driver make (mock={mock}) failed:\n{proc.stdout}\n{proc.stderr}",
            )

        def defined_symbols(args: list[str]) -> set[str]:
            proc = subprocess.run(
                [nm_bin, *args], capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            syms: set[str] = set()
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[1] not in ("U", "w", "v"):
                    syms.add(parts[-1].split("@", 1)[0])
            return syms

        def assert_library_mode(mock: bool) -> None:
            self.assertTrue(lib_a.is_file(), "static library missing")
            self.assertTrue(lib_so.is_file(), "shared library missing")
            self.assertEqual(
                mode_stamp.read_text(encoding="utf-8").strip(),
                "mock" if mock else "prod",
            )
            for args, label in (
                (["-g", "--defined-only", str(lib_a)], "liblitenpu.a"),
                (["--defined-only", str(lib_so)], "liblitenpu.so"),
            ):
                syms = defined_symbols(args)
                self.assertIn("litenpu_backend_npu_dev_ops", syms, label)
                if mock:
                    self.assertIn("litenpu_backend_mock_ops", syms, label)
                else:
                    self.assertNotIn("litenpu_backend_mock_ops", syms, label)
                for legacy in (
                    "litenpu_backend_linux_uio_ops",
                    "litenpu_backend_pcie_ops",
                    "litenpu_backend_baremetal_ops",
                ):
                    self.assertNotIn(legacy, syms, label)

            current_obj = mock_obj if mock else prod_obj
            self.assertTrue(current_obj.is_file(), f"linux_backends_init.o missing for mode {current_obj.parent.name}")
            if prod_obj.is_file() and mock_obj.is_file():
                self.assertNotEqual(
                    prod_obj.read_bytes(),
                    mock_obj.read_bytes(),
                    "prod/mock linux_backends_init.o must be compiled with mode-specific defines",
                )
                prod_undef = subprocess.run(
                    [nm_bin, "-u", str(prod_obj)],
                    capture_output=True, text=True, check=False,
                )
                mock_undef = subprocess.run(
                    [nm_bin, "-u", str(mock_obj)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(prod_undef.returncode, 0, prod_undef.stderr)
                self.assertEqual(mock_undef.returncode, 0, mock_undef.stderr)
                self.assertIn("litenpu_backend_npu_dev_ops", prod_undef.stdout)
                self.assertNotIn("litenpu_backend_mock_ops", prod_undef.stdout)
                self.assertIn("litenpu_backend_npu_dev_ops", mock_undef.stdout)
                self.assertIn("litenpu_backend_mock_ops", mock_undef.stdout)

        # Fresh prod build, then switch prod -> mock and mock -> prod in the same OUT_DIR
        # without running `clean`; both `liblitenpu.a` and `liblitenpu.so` must match.
        build(mock=False)
        assert_library_mode(mock=False)
        build(mock=True)
        assert_library_mode(mock=True)
        build(mock=False)
        assert_library_mode(mock=False)

    def test_06_setup_py_packages_driver_makefile_resources(self) -> None:
        setup_text = (_REPO_ROOT / "setup.py").read_text(encoding="utf-8")
        tree = ast.parse(setup_text, filename="setup.py")
        package_data = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Name) and func.id == "setup"):
                continue
            for kw in node.keywords:
                if kw.arg == "package_data":
                    package_data = ast.literal_eval(kw.value)
        self.assertIsInstance(package_data, dict)
        driver_patterns = package_data.get("litenpu.driver")
        self.assertIsInstance(driver_patterns, list)
        self.assertIn("sources.mk", driver_patterns)

        driver_dir = _REPO_ROOT / "driver"
        for pattern in driver_patterns:
            matches = [p for p in driver_dir.glob(pattern) if p.is_file()]
            self.assertTrue(
                matches,
                f"litenpu.driver package_data pattern {pattern!r} matches no files",
            )

        driver_mk = (driver_dir / "Makefile").read_text(encoding="utf-8")
        local_includes = re.findall(r"(?m)^\s*include\s+\$\(HERE\)/([^\s#]+)", driver_mk)
        self.assertIn("sources.mk", local_includes)
        for rel in local_includes:
            self.assertTrue((driver_dir / rel).is_file(), f"missing Makefile include {rel}")
            self.assertTrue(
                any(fnmatch.fnmatch(rel, pat) for pat in driver_patterns),
                f"driver/Makefile include {rel!r} is not covered by litenpu.driver package_data",
            )

        adapter_patterns = package_data.get("litenpu.adapters")
        self.assertIsInstance(adapter_patterns, list)
        self.assertIn("common/*.h", adapter_patterns)
        adapters_dir = _REPO_ROOT / "adapters"
        for pattern in adapter_patterns:
            matches = [p for p in adapters_dir.glob(pattern) if p.is_file()]
            self.assertTrue(
                matches,
                f"litenpu.adapters package_data pattern {pattern!r} matches no files",
            )


if __name__ == "__main__":
    unittest.main()
