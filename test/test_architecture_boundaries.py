#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Architecture boundary guard tests backed by `tools/check_layers.py`."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import check_layers as cl


class TestArchitectureBoundaries(unittest.TestCase):
    def test_00_repo_has_no_unbaselined_violations(self):
        baseline_file = cl.REPO_ROOT / cl.BASELINE_REL
        self.assertTrue(baseline_file.is_file(), f"Missing baseline file: {cl.BASELINE_REL.as_posix()}")
        baseline = cl.load_baseline(cl.REPO_ROOT)
        result = cl.run_check(cl.REPO_ROOT, baseline=baseline, use_git=None)
        details = "\n".join(
            f"{v.path}:{v.line}: [{v.rule}] {v.message}"
            for v in result.non_baselined[:30]
        )
        self.assertEqual(
            result.non_baselined,
            [],
            f"Found {len(result.non_baselined)} non-baselined architecture violation(s):\n{details}",
        )
        self.assertTrue(result.ok)

    def test_01_python_import_boundaries_detected(self):
        clean = cl.scan_python_source(
            "compiler/ok.py",
            "from litenpu.common import DType\nfrom litenpu.compiler.ir import GraphIR\n",
        )
        self.assertEqual(clean, [])

        bad_compiler = cl.scan_python_source(
            "compiler/bad.py",
            "from litenpu.driver import get_driver_dir\n"
            "from ..adapters.onnxruntime import ep_partitioner\n"
            "import test.harness\n",
        )
        rules = {(v.rule, v.symbol) for v in bad_compiler}
        self.assertIn(("compiler_runtime_import", "litenpu.driver"), rules)
        self.assertIn(("compiler_runtime_import", "litenpu.adapters.onnxruntime"), rules)
        self.assertIn(("production_test_import", "litenpu.test.harness"), rules)

        for rel_path, source in (
            ("deploy/bad.py", "from litenpu.targets import xc7k70t_litenpu_baremetal\n"),
            ("bench/bad.py", "import targets.zynq_litenpu_axi\n"),
            ("test/bad.py", "from litenpu.targets.x import y\n"),
            ("test/dyn_bad.py", "import importlib\nimportlib.import_module('litenpu.targets.x')\n"),
        ):
            with self.subTest(rel_path=rel_path):
                hits = cl.scan_python_source(rel_path, source)
                self.assertTrue(
                    any(v.rule == "targets_import_boundary" for v in hits),
                    f"expected targets_import_boundary for {rel_path}: {hits}",
                )

        for rel_path, source in (
            ("driver/bad.py", "import test.harness\n"),
            ("software/bad.py", "from litenpu.test import harness\n"),
            ("adapters/bad.py", "from test.harness import OnnxQDQGraphBuilder\n"),
        ):
            with self.subTest(rel_path=rel_path):
                hits = cl.scan_python_source(rel_path, source)
                self.assertTrue(
                    any(v.rule == "production_test_import" for v in hits),
                    f"expected production_test_import for {rel_path}: {hits}",
                )

        for source in (
            "from litenpu.compiler import x\n",
            "import litenpu.driver\n",
            "from litenpu.deploy import x\n",
            "from litenpu.bench import x\n",
            "from litenpu.test import harness\n",
            "import adapters.onnxruntime.ep_partitioner\n",
        ):
            with self.subTest(targets_source=source.strip()):
                hits = cl.scan_python_source("targets/bad_target.py", source)
                self.assertTrue(
                    any(v.rule == "targets_dependency" for v in hits),
                    f"expected targets_dependency for {source!r}: {hits}",
                )
        clean_target = cl.scan_python_source(
            "targets/ok_target.py",
            "from litenpu.soc import add_litenpu\nfrom litenpu.targets import sibling\n",
        )
        self.assertEqual(clean_target, [])

    def test_02_c_include_and_api_boundaries_detected(self):
        adapter_text = (
            '#include "litenpu.h"\n'
            '#include "litenpu_hw_regs.h"\n'
            '#include <uapi/litenpu.h>\n'
        )
        hits = cl.scan_adapter_c_source("adapters/onnxruntime/bad.c", adapter_text)
        symbols = {v.symbol for v in hits if v.rule == "adapter_internal_include"}
        self.assertEqual(symbols, {"litenpu_hw_regs.h", "uapi/litenpu.h"})

        adapter_probes = (
            '#include "npu_drv.h"\n'
            '#include "driver/kernel/core/npu_drv.h"\n'
            '#include "driver/backend/linux_bdf.h"\n'
            '#include "../common/litenpu_internal.h"\n'
        )
        hits = cl.scan_adapter_c_source("adapters/onnxruntime/probe.c", adapter_probes)
        self.assertEqual(
            {v.symbol for v in hits if v.rule == "adapter_internal_include"},
            {
                "npu_drv.h",
                "driver/kernel/core/npu_drv.h",
                "driver/backend/linux_bdf.h",
                "../common/litenpu_internal.h",
            },
        )
        clean_adapter_probes = cl.scan_adapter_c_source(
            "adapters/executorch/probe.cpp",
            '#include "litenpu.h"\n'
            '#include "litenpu_et_backend.h"\n'
            "#include <executorch/runtime/backend/interface.h>\n"
            "#include <vector>\n",
        )
        self.assertEqual(clean_adapter_probes, [])

        common_text = (
            "#include <stdint.h>\n"
            "#include <unistd.h>\n"
            "#include <linux/types.h>\n"
            "void f(void) { void *p = malloc(4); char *v = getenv(\"X\"); (void)p; (void)v; }\n"
        )
        hits = cl.scan_driver_common_source("driver/common/bad.c", common_text)
        include_symbols = {v.symbol for v in hits if v.rule == "driver_common_posix_include"}
        self.assertEqual(include_symbols, {"unistd.h", "linux/types.h"})
        api_symbols = {v.symbol for v in hits if v.rule == "driver_common_forbidden_api"}
        self.assertEqual(api_symbols, {"malloc", "getenv"})

        boundary_common = (
            '#include "../adapters/onnxruntime/litenpu_ort_custom_op.h"\n'
            '#include "../../kernel/include/uapi/litenpu.h"\n'
            '#include "../backends/linux_bdf.h"\n'
            '#include "../../compiler/foo.h"\n'
        )
        hits = cl.scan_driver_common_source("driver/common/boundary.c", boundary_common)
        self.assertEqual(
            {v.symbol for v in hits if v.rule == "driver_common_boundary_include"},
            {
                "../adapters/onnxruntime/litenpu_ort_custom_op.h",
                "../../kernel/include/uapi/litenpu.h",
                "../backends/linux_bdf.h",
                "../../compiler/foo.h",
            },
        )

        macro_common = (
            "#include <stdint.h>\n"
            "#if defined(LITENPU_LINK_LINUX_BACKENDS)\n"
            "#endif\n"
            "#if defined(LITENPU_PROFILE_BAREMETAL)\n"
            "#endif\n"
            "#if defined(__linux__)\n"
            "#endif\n"
            "__attribute__((weak)) int weak_entry(void);\n"
            "__weak int weak_alias(void);\n"
        )
        hits = cl.scan_driver_common_source("driver/common/macros.c", macro_common)
        self.assertEqual(
            {v.symbol for v in hits if v.rule == "driver_common_weak_symbol"},
            {"weak_entry", "weak_alias"},
        )
        platform_symbols = {v.symbol for v in hits if v.rule == "driver_common_platform_macro"}
        self.assertTrue(
            {"LITENPU_LINK_LINUX_BACKENDS", "LITENPU_PROFILE_BAREMETAL", "__linux__"}
            .issubset(platform_symbols),
            platform_symbols,
        )

        clean_common = cl.scan_driver_common_source(
            "driver/common/ok.c",
            '#include "litenpu_types.h"\nint f(void) { return 0; }\n',
        )
        self.assertEqual(clean_common, [])

        bus_text = (
            "#include <linux/io.h>\n"
            '#include "npu_drv.h"\n'
            '#include "litenpu_backend.h"\n'
            '#include "../backends/backend_mock.c"\n'
        )
        hits = cl.scan_kernel_bus_source("driver/kernel/bus/bad.c", bus_text)
        bus_symbols = {v.symbol for v in hits if v.rule == "kernel_bus_userspace_include"}
        self.assertEqual(bus_symbols, {"litenpu_backend.h", "../backends/backend_mock.c"})

        bus_common_probes = (
            '#include "../../common/litenpu_runner.c"\n'
            '#include "../../common/litenpu_session.c"\n'
            '#include "../common/litenpu_cpu_fallback.c"\n'
            '#include "../../common/litenpu_internal.h"\n'
            '#include "../../common/litenpu_bo.c"\n'
            '#include "../../common/litenpu_scheduler.c"\n'
        )
        hits = cl.scan_kernel_bus_source("driver/kernel/bus/common_bad.c", bus_common_probes)
        expected_bus_bad = (
            "../../common/litenpu_runner.c,../../common/litenpu_session.c,"
            "../common/litenpu_cpu_fallback.c,../../common/litenpu_internal.h"
        ).split(",")
        self.assertEqual(
            {v.symbol for v in hits if v.rule == "kernel_bus_userspace_include"},
            set(expected_bus_bad),
        )

        core_probe = (
            '#include "npu_drv.h"\n'
            '#include "uapi/litenpu.h"\n'
            '#include "../backends/backend_mock.c"\n'
            '#include "../../common/litenpu_runner.c"\n'
            '#include "litenpu_session.h"\n'
            '#include "litenpu_internal.h"\n'
            '#include "adapters/onnxruntime/litenpu_ort_custom_op.h"\n'
            '#include "compiler/foo.h"\n'
        )
        hits = cl.scan_c_source("driver/kernel/core/npu_probe.c", core_probe)
        expected_core_bad = (
            "../backends/backend_mock.c,../../common/litenpu_runner.c,"
            "litenpu_session.h,litenpu_internal.h,"
            "adapters/onnxruntime/litenpu_ort_custom_op.h,compiler/foo.h"
        ).split(",")
        self.assertEqual(
            {v.symbol for v in hits if v.rule == "kernel_core_userspace_include"},
            set(expected_core_bad),
        )
        clean_core_probe = cl.scan_c_source(
            "driver/kernel/core/npu_ok.c",
            '#include <linux/kernel.h>\n'
            '#include "npu_drv.h"\n'
            '#include "uapi/litenpu.h"\n'
            '#include "litenpu_driver.h"\n'
            '#include "litenpu_hw_regs.h"\n'
            '#include "litenpu_scheduler.h"\n',
        )
        self.assertEqual(clean_core_probe, [])

        core_hits = cl.scan_core_rtl_source("core/bad.py", 'MODEL = "net.onnx"\n')
        self.assertTrue(any(v.rule == "core_rtl_onnx_reference" for v in core_hits))
        clean_core = cl.scan_core_rtl_source("core/ok.py", "from migen import Module\n")
        self.assertEqual(clean_core, [])

    def test_02b_legacy_lxsl_transitional_allowance_and_strict_detection(self):
        for rel_path, source in (
            (
                "deploy/build_hw.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
            ),
            (
                "deploy/bundle.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
            ),
            (
                "bench/analyze_bottlenecks.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
            ),
            ("deploy/fake.py", "from litenpu.deploy import legacy_lxsl\n"),
            (
                "software/__init__.py",
                "Helper: `litenpu.deploy.legacy_lxsl` (`firmware/legacy_lxsl/firmware/`).\n",
            ),
            (
                "deploy/fake.py",
                '"""Transitional helper files: deploy/legacy_lxsl.py and firmware/legacy_lxsl/."""\n',
            ),
        ):
            with self.subTest(rel_path=rel_path, source=source):
                self.assertEqual(cl.scan_legacy_lxsl_references(rel_path, source), [])

        negative_cases = (
            ("deploy/fake.py", "from litenpu.deploy.transport import LXSLClient\n", "LXSLClient"),
            (
                "deploy/fake.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware  # LXSLClient\n",
                "LXSLClient",
            ),
            ("deploy/fake.py", "LEGACY_LXSL = True\n", "LEGACY_LXSL"),
            (
                "software/fake.py",
                'path = "software/src/litenpu_runtime.c"\n',
                "software/src",
            ),
            (
                "deploy/fake.py",
                'path = "firmware/new_lxsl_scheduler"\n',
                "new_lxsl_scheduler",
            ),
        )
        for rel_path, source, expected_symbol in negative_cases:
            with self.subTest(rel_path=rel_path, source=source):
                hits = cl.scan_legacy_lxsl_references(rel_path, source)
                self.assertIn(expected_symbol, {v.symbol for v in hits})
                self.assertTrue(
                    all(v.rule == "production_legacy_lxsl_reference" for v in hits),
                    hits,
                )

    def test_03_source_list_duplication_detected(self):
        names = cl._discover_source_basenames(cl.REPO_ROOT)
        all_names = names[0] | names[1]

        makefile_text = (
            "BACKEND_SRCS := \\\n"
            "\tlitenpu_bo.c \\\n"
            "\tlitenpu_scheduler.c\n"
        )
        hits = cl.scan_source_lists_in_source("driver/Makefile", makefile_text, all_names)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].rule, "source_list_duplicate")
        self.assertIn("litenpu_bo.c", hits[0].symbol)
        self.assertIn("litenpu_scheduler.c", hits[0].symbol)

        setup_text = (
            "package_data = {\n"
            "    'litenpu.driver': ['common/*.c', 'backends/*.c'],\n"
            "}\n"
        )
        hits = cl.scan_source_lists_in_source("setup.py", setup_text, all_names)
        self.assertEqual(len(hits), 1)
        self.assertIn("common/*.c", hits[0].symbol)
        self.assertIn("backends/*.c", hits[0].symbol)

        wildcard_makefile = "COMMON_SRCS := $(wildcard $(HERE)/common/*.c)\n"
        hits = cl.scan_source_lists_in_source("driver/Makefile", wildcard_makefile, all_names)
        self.assertEqual(hits, [])

        # `driver/sources.mk` is the canonical shared manifest and is not a duplicate list.
        manifest_text = (
            "LITENPU_DRIVER_BACKEND_PROD_SRCS := \\\n"
            "\t$(LITENPU_DRIVER_DIR)/backends/linux_platform.c \\\n"
            "\t$(LITENPU_DRIVER_DIR)/backends/backend_npu_dev.c\n"
        )
        hits = cl.scan_source_lists_in_source("driver/sources.mk", manifest_text, all_names)
        self.assertEqual(hits, [])
        self.assertIn("driver/sources.mk", cl.CANONICAL_SOURCE_MANIFEST_RELS)

    def test_04_absolute_path_scanner_and_baseline_filter(self):
        abs_dev = "/" + "dev" + "/" + "ttyUSB0"
        hits = cl.find_absolute_paths_in_text(f'port = "{abs_dev}"\n', "deploy/fake.py")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].rule, "absolute_path")
        self.assertEqual(hits[0].symbol, "dev/ttyUSB0")

        baselined, non_baselined = cl.classify_findings(
            hits,
            {
                "exceptions": [{
                    "rule": "absolute_path",
                    "path": "deploy/fake.py",
                    "matches": ["dev/ttyUSB0"],
                }]
            },
        )
        self.assertEqual(len(baselined), 1)
        self.assertEqual(non_baselined, [])

        abs_new = "/" + "tmp" + "/" + "new_device"
        new_hits = cl.find_absolute_paths_in_text(f'port = "{abs_new}"\n', "deploy/fake.py")
        _, still_new = cl.classify_findings(
            new_hits,
            {
                "exceptions": [{
                    "rule": "absolute_path",
                    "path": "deploy/fake.py",
                    "matches": ["dev/ttyUSB0"],
                }]
            },
        )
        self.assertEqual(len(still_new), 1)

        missed_tokens = (
            "/" + "workspace" + "/foo",
            "/" + "data" + "/foo",
            "/" + "bin" + "/sh",
            "/" + "proj" + "/" + "a" + "/b",
        )
        for token in missed_tokens:
            with self.subTest(token=token):
                hits = cl.find_absolute_paths_in_text(f'config = "{token}"\n', "deploy/fake.py")
                self.assertEqual(len(hits), 1, hits)
                self.assertEqual(hits[0].symbol, token[1:])

        safe_text = (
            'url = "https://example.com' + "/" + 'workspace/foo"\n'
            'relative = "workspace/foo/bar"\n'
            "expanded = $(HERE)/driver/include\n"
            '#include <linux/types.h>\n'
            'regex = re.compile(r"(?<![A-Za-z0-9_}${])/root/")\n'
        )
        self.assertEqual(cl.find_absolute_paths_in_text(safe_text, "deploy/fake.py"), [])

        shebang = "#!" + "usr" + "/" + "bin" + "/" + "env python3\n"
        shell_shebang = "#!" + "bin" + "/" + "sh\n"
        null_sink = "open(" + '"' + "/" + "dev" + "/" + "null" + '", "w")\n'
        self.assertEqual(
            cl.find_absolute_paths_in_text(shebang + shell_shebang + null_sink, "tools/x.py"),
            [],
        )

    def test_05_synthetic_temp_tree_reports_all_rule_families(self):
        build_dir = cl.REPO_ROOT / "build" / "refactor" / "test_arch_synthetic"
        build_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(build_dir)) as tmp:
            root = Path(tmp)
            files = {
                "compiler/bad.py": "from litenpu.driver import get_driver_dir\n",
                "targets/bad.py": "from litenpu.compiler import x\n",
                "driver/common/bad.c": (
                    "#include <unistd.h>\n"
                    "void f(void) { void *p = malloc(1); (void)p; }\n"
                ),
                "driver/common/macros.c": (
                    "#if defined(LITENPU_LINK_LINUX_BACKENDS)\n"
                    "#endif\n"
                    "#if defined(__linux__)\n"
                    "#endif\n"
                    "__attribute__((weak)) int weak_entry(void);\n"
                ),
                "driver/common/legacy.c": '#include "litenpu_types.h"\n'
                                          'const char *LEGACY = "test/baremetal_lxsl";\n',
                "driver/kernel/core/bad.c": '#include "../../common/litenpu_runner.c"\n',
                "adapters/onnxruntime/bad.c": '#include "litenpu_hw_regs.h"\n',
                "core/bad.py": 'MODEL = "model.onnx"\n',
                "bench/bad.py": "from litenpu.targets import x\n",
                "driver/Makefile": "SRCS := litenpu_bo.c litenpu_scheduler.c\n",
                "deploy/bad.py": 'P = "' + "/" + "workspace" + "/" + "x" + '"\n',
            }
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")

            result = cl.check_repo(root, baseline={"exceptions": []}, use_git=False)
            rules = {v.rule for v in result.non_baselined}
            expected = {
                "compiler_runtime_import",
                "targets_dependency",
                "driver_common_posix_include",
                "driver_common_forbidden_api",
                "driver_common_weak_symbol",
                "driver_common_platform_macro",
                "production_legacy_lxsl_reference",
                "kernel_core_userspace_include",
                "adapter_internal_include",
                "core_rtl_onnx_reference",
                "targets_import_boundary",
                "source_list_duplicate",
                "absolute_path",
            }
            self.assertTrue(
                expected.issubset(rules),
                f"missing synthetic detections: {sorted(expected - rules)}; got={sorted(rules)}",
            )

    def test_07_baseline_contains_no_unused_entries(self):
        baseline = cl.load_baseline(cl.REPO_ROOT)
        result = cl.run_check(cl.REPO_ROOT, baseline=baseline, use_git=None)
        findings = result.findings
        unused: list[str] = []
        for entry in baseline.get("exceptions", []):
            if not isinstance(entry, dict):
                continue
            rule = entry.get("rule")
            path = entry.get("path")
            symbols: list[str] = []
            if "match" in entry:
                symbols.append(str(entry["match"]))
            matches = entry.get("matches")
            if isinstance(matches, list):
                symbols.extend(str(m) for m in matches)
            live_symbols = {
                v.symbol for v in findings
                if v.rule == rule and v.path == path
            }
            stale = [s for s in symbols if s not in live_symbols]
            if not symbols or stale:
                unused.append(f"{rule} {path}: {stale or '<no match tokens>'}")
        self.assertEqual(
            unused,
            [],
            f"Found {len(unused)} unused architecture baseline entry token(s):\n"
            + "\n".join(unused),
        )

    def test_06_new_tool_files_contain_no_absolute_paths(self):
        for rel in (
            "tools/check_layers.py",
            "tools/capture_baseline.py",
            "tools/capture_structural_baseline.py",
            "tools/architecture_baseline.json",
        ):
            path = cl.REPO_ROOT / rel
            hits = cl.find_absolute_paths_in_text(path.read_text(encoding="utf-8"), rel)
            self.assertEqual(hits, [], f"{rel} contains hardcoded absolute path(s): {hits}")


if __name__ == "__main__":
    unittest.main()
