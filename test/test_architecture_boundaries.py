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
        self.assertEqual(
            len(result.findings),
            len(result.baselined) + len(result.non_baselined),
            "every finding must be classified as baselined or non-baselined",
        )
        self.assertEqual(
            result.findings,
            sorted(set(result.findings), key=lambda v: v.sort_key()),
            "findings must be deterministic, sorted, and deduplicated",
        )
        roundtripped, unclassified = cl.classify_findings(result.findings, baseline)
        self.assertEqual(len(roundtripped) + len(unclassified), len(result.findings))
        self.assertEqual(unclassified, [])
        self.assertFalse(
            [
                v for v in result.findings
                if v.rule in (
                    cl.RULE_PRODUCTION_LEGACY_LXSL_REFERENCE,
                    cl.RULE_PRODUCTION_LEGACY_URI_ALIAS,
                    cl.RULE_LEGACY_PATH_REINTRODUCED,
                    cl.RULE_LOADER_LAYOUT_DERIVATION,
                    cl.RULE_ORACLE_INDEPENDENCE_IMPORT,
                    cl.RULE_ORACLE_SHARED_MATH_SYMBOL,
                    cl.RULE_LEGACY_PKG_ABI_VERSION_MIN,
                    cl.RULE_LEGACY_V5_PACKAGE_SURFACE,
                    cl.RULE_CPU_FALLBACK_OP_CASE_SET,
                    cl.RULE_CPU_FALLBACK_OP_BRANCH_SET,
                    cl.RULE_CPU_FALLBACK_FILE_SET,
                    cl.RULE_CPU_FALLBACK_SYMBOL_SET,
                    cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                    cl.RULE_OWNERSHIP_INCLUDE_DIRECTION,
                    cl.RULE_SESSION_SHELL_OWNERSHIP,
                    cl.RULE_SINGLE_ERROR_DIAG_OWNER,
                    cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE,
                    cl.RULE_KERNEL_BUS_USERSPACE_INCLUDE,
                )
            ],
            "clean repository must not contain removed legacy/v5 reference or ownership/boundary findings",
        )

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
        self.assertIn((cl.RULE_COMPILER_RUNTIME_IMPORT, "litenpu.driver"), rules)
        self.assertIn((cl.RULE_COMPILER_RUNTIME_IMPORT, "litenpu.adapters.onnxruntime"), rules)
        self.assertIn((cl.RULE_PRODUCTION_TEST_IMPORT, "litenpu.test.harness"), rules)

        for rel_path, source in (
            ("deploy/bad.py", "from litenpu.targets import xc7k70t_litenpu_baremetal\n"),
            ("bench/bad.py", "import targets.zynq_litenpu_axi\n"),
            ("test/bad.py", "from litenpu.targets.x import y\n"),
            ("test/dyn_bad.py", "import importlib\nimportlib.import_module('litenpu.targets.x')\n"),
        ):
            with self.subTest(rel_path=rel_path):
                hits = cl.scan_python_source(rel_path, source)
                self.assertTrue(
                    any(v.rule == cl.RULE_TARGETS_IMPORT_BOUNDARY for v in hits),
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
                    any(v.rule == cl.RULE_PRODUCTION_TEST_IMPORT for v in hits),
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
                    any(v.rule == cl.RULE_TARGETS_DEPENDENCY for v in hits),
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
        symbols = {v.symbol for v in hits if v.rule == cl.RULE_ADAPTER_INTERNAL_INCLUDE}
        self.assertEqual(symbols, {"litenpu_hw_regs.h", "uapi/litenpu.h"})

        adapter_probes = (
            '#include "npu_drv.h"\n'
            '#include "driver/kernel/core/npu_drv.h"\n'
            '#include "driver/backend/linux_bdf.h"\n'
            '#include "../common/litenpu_internal.h"\n'
        )
        hits = cl.scan_adapter_c_source("adapters/onnxruntime/probe.c", adapter_probes)
        self.assertEqual(
            {v.symbol for v in hits if v.rule == cl.RULE_ADAPTER_INTERNAL_INCLUDE},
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

        common_adapter_header = (
            '#include <stdbool.h>\n'
            '#include <stdint.h>\n'
            '#include "litenpu.h"\n'
        )
        self.assertEqual(
            cl.scan_adapter_c_source("adapters/common/probe.h", common_adapter_header),
            [],
        )
        self.assertTrue(cl._is_adapter_source("adapters/common/litenpu_adapter_io.h"))
        common_adapter_hits = cl.scan_c_source(
            "adapters/common/bad.h",
            '#include "litenpu_internal.h"\n',
        )
        self.assertEqual(
            {
                (v.rule, v.symbol)
                for v in common_adapter_hits
                if v.rule == cl.RULE_ADAPTER_INTERNAL_INCLUDE
            },
            {(cl.RULE_ADAPTER_INTERNAL_INCLUDE, "litenpu_internal.h")},
        )
        common_adapter_actual = cl.scan_c_source(
            "adapters/common/litenpu_adapter_io.h",
            (_REPO_ROOT / "adapters" / "common" / "litenpu_adapter_io.h").read_text(
                encoding="utf-8"
            ),
        )
        self.assertEqual(
            [v for v in common_adapter_actual if v.rule == cl.RULE_ADAPTER_INTERNAL_INCLUDE],
            [],
        )

        common_text = (
            "#include <stdint.h>\n"
            "#include <unistd.h>\n"
            "#include <linux/types.h>\n"
            "void f(void) { void *p = malloc(4); char *v = getenv(\"X\"); (void)p; (void)v; }\n"
        )
        hits = cl.scan_driver_common_source("driver/common/bad.c", common_text)
        include_symbols = {v.symbol for v in hits if v.rule == cl.RULE_DRIVER_COMMON_POSIX_INCLUDE}
        self.assertEqual(include_symbols, {"unistd.h", "linux/types.h"})
        api_symbols = {v.symbol for v in hits if v.rule == cl.RULE_DRIVER_COMMON_FORBIDDEN_API}
        self.assertEqual(api_symbols, {"malloc", "getenv"})

        boundary_common = (
            '#include "../adapters/onnxruntime/litenpu_ort_custom_op.h"\n'
            '#include "../../kernel/include/uapi/litenpu.h"\n'
            '#include "../backends/linux_bdf.h"\n'
            '#include "../../compiler/foo.h"\n'
        )
        hits = cl.scan_driver_common_source("driver/common/boundary.c", boundary_common)
        self.assertEqual(
            {v.symbol for v in hits if v.rule == cl.RULE_DRIVER_COMMON_BOUNDARY_INCLUDE},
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
            {v.symbol for v in hits if v.rule == cl.RULE_DRIVER_COMMON_WEAK_SYMBOL},
            {"weak_entry", "weak_alias"},
        )
        platform_symbols = {v.symbol for v in hits if v.rule == cl.RULE_DRIVER_COMMON_PLATFORM_MACRO}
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
        bus_symbols = {v.symbol for v in hits if v.rule == cl.RULE_KERNEL_BUS_USERSPACE_INCLUDE}
        self.assertEqual(bus_symbols, {"litenpu_backend.h", "../backends/backend_mock.c"})

        bus_common_probes = (
            '#include "../../common/litenpu_runner.c"\n'
            '#include "../../common/litenpu_runner_io.c"\n'
            '#include "../../common/litenpu_runner_templates.c"\n'
            '#include "../../common/litenpu_runner_kg.c"\n'
            '#include "../../common/litenpu_runner_async.c"\n'
            '#include "../../common/litenpu_runner_rows.c"\n'
            '#include "litenpu_runner_internal.h"\n'
            '#include "litenpu_runner_private.h"\n'
            '#include "../../common/litenpu_session.c"\n'
            '#include "../common/litenpu_cpu_fallback.c"\n'
            '#include "../../common/litenpu_internal.h"\n'
            '#include "../../common/litenpu_bo.c"\n'
            '#include "../../common/litenpu_scheduler.c"\n'
            '#include "../../common/litenpu_exec_core.c"\n'
            '#include "../../common/litenpu_exec_io.c"\n'
            '#include "../../common/litenpu_exec_shape_cache.c"\n'
            '#include "../../common/litenpu_exec_async.c"\n'
            '#include "../../common/litenpu_exec_error.c"\n'
            '#include "../../common/litenpu_model.c"\n'
            '#include "litenpu_model_internal.h"\n'
            '#include "litenpu_exec_core_internal.h"\n'
            '#include "litenpu_exec_core_private.h"\n'
            '#include "litenpu_exec_io_internal.h"\n'
            '#include "litenpu_exec_shape_cache_internal.h"\n'
            '#include "litenpu_exec_async_internal.h"\n'
            '#include "litenpu_exec_error_internal.h"\n'
            '#include "litenpu_exec_extra.h"\n'
            '#include "litenpu_model_v2.h"\n'
        )
        hits = cl.scan_kernel_bus_source("driver/kernel/bus/common_bad.c", bus_common_probes)
        expected_bus_bad = (
            "../../common/litenpu_runner.c,../../common/litenpu_runner_io.c,"
            "../../common/litenpu_runner_templates.c,../../common/litenpu_runner_kg.c,"
            "../../common/litenpu_runner_async.c,../../common/litenpu_runner_rows.c,"
            "litenpu_runner_internal.h,litenpu_runner_private.h,"
            "../../common/litenpu_session.c,"
            "../common/litenpu_cpu_fallback.c,../../common/litenpu_internal.h,"
            "../../common/litenpu_exec_core.c,../../common/litenpu_exec_io.c,"
            "../../common/litenpu_exec_shape_cache.c,../../common/litenpu_exec_async.c,"
            "../../common/litenpu_exec_error.c,../../common/litenpu_model.c,"
            "litenpu_model_internal.h,litenpu_exec_core_internal.h,"
            "litenpu_exec_core_private.h,litenpu_exec_io_internal.h,"
            "litenpu_exec_shape_cache_internal.h,litenpu_exec_async_internal.h,"
            "litenpu_exec_error_internal.h,litenpu_exec_extra.h,litenpu_model_v2.h"
        ).split(",")
        self.assertEqual(
            {v.symbol for v in hits if v.rule == cl.RULE_KERNEL_BUS_USERSPACE_INCLUDE},
            set(expected_bus_bad),
        )

        core_probe = (
            '#include "npu_drv.h"\n'
            '#include "uapi/litenpu.h"\n'
            '#include "../backends/backend_mock.c"\n'
            '#include "../../common/litenpu_runner.c"\n'
            '#include "../../common/litenpu_runner_io.c"\n'
            '#include "../../common/litenpu_runner_templates.c"\n'
            '#include "../../common/litenpu_runner_kg.c"\n'
            '#include "../../common/litenpu_runner_async.c"\n'
            '#include "../../common/litenpu_runner_rows.c"\n'
            '#include "litenpu_runner_internal.h"\n'
            '#include "litenpu_runner_private.h"\n'
            '#include "litenpu_session.h"\n'
            '#include "litenpu_internal.h"\n'
            '#include "../../common/litenpu_exec_core.c"\n'
            '#include "../../common/litenpu_exec_io.c"\n'
            '#include "../../common/litenpu_exec_shape_cache.c"\n'
            '#include "../../common/litenpu_exec_async.c"\n'
            '#include "../../common/litenpu_exec_error.c"\n'
            '#include "../../common/litenpu_model.c"\n'
            '#include "litenpu_model_internal.h"\n'
            '#include "litenpu_exec_core_internal.h"\n'
            '#include "litenpu_exec_core_private.h"\n'
            '#include "litenpu_exec_io_internal.h"\n'
            '#include "litenpu_exec_shape_cache_internal.h"\n'
            '#include "litenpu_exec_async_internal.h"\n'
            '#include "litenpu_exec_error_internal.h"\n'
            '#include "litenpu_exec_extra.h"\n'
            '#include "litenpu_model_v2.h"\n'
            '#include "adapters/onnxruntime/litenpu_ort_custom_op.h"\n'
            '#include "compiler/foo.h"\n'
        )
        hits = cl.scan_c_source("driver/kernel/core/npu_probe.c", core_probe)
        expected_core_bad = (
            "../backends/backend_mock.c,../../common/litenpu_runner.c,"
            "../../common/litenpu_runner_io.c,"
            "../../common/litenpu_runner_templates.c,../../common/litenpu_runner_kg.c,"
            "../../common/litenpu_runner_async.c,../../common/litenpu_runner_rows.c,"
            "litenpu_runner_internal.h,litenpu_runner_private.h,"
            "litenpu_session.h,litenpu_internal.h,"
            "../../common/litenpu_exec_core.c,../../common/litenpu_exec_io.c,"
            "../../common/litenpu_exec_shape_cache.c,../../common/litenpu_exec_async.c,"
            "../../common/litenpu_exec_error.c,../../common/litenpu_model.c,"
            "litenpu_model_internal.h,litenpu_exec_core_internal.h,"
            "litenpu_exec_core_private.h,litenpu_exec_io_internal.h,"
            "litenpu_exec_shape_cache_internal.h,litenpu_exec_async_internal.h,"
            "litenpu_exec_error_internal.h,litenpu_exec_extra.h,litenpu_model_v2.h,"
            "adapters/onnxruntime/litenpu_ort_custom_op.h,compiler/foo.h"
        ).split(",")
        self.assertEqual(
            {v.symbol for v in hits if v.rule == cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE},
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
        self.assertTrue(any(v.rule == cl.RULE_CORE_RTL_ONNX_REFERENCE for v in core_hits))
        clean_core = cl.scan_core_rtl_source("core/ok.py", "from migen import Module\n")
        self.assertEqual(clean_core, [])

    def test_02b_legacy_lxsl_strict_detection_without_transitional_allowance(self):
        # Every former Phase 1 transitional surface is now strictly flagged too.
        strict_cases = (
            (
                "deploy/build_hw.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
                "legacy_lxsl",
            ),
            (
                "deploy/bundle.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
                "legacy_lxsl",
            ),
            (
                "bench/analyze_bottlenecks.py",
                "from litenpu.deploy.legacy_lxsl import build_scheduler_firmware\n",
                "legacy_lxsl",
            ),
            ("deploy/fake.py", "from litenpu.deploy import legacy_lxsl\n", "legacy_lxsl"),
            (
                "software/__init__.py",
                "Helper: `litenpu.deploy.legacy_lxsl` (`firmware/legacy_lxsl/firmware/`).\n",
                "legacy_lxsl",
            ),
            (
                "deploy/fake.py",
                '"""Transitional helper files: deploy/legacy_lxsl.py and firmware/legacy_lxsl/."""\n',
                "legacy_lxsl",
            ),
            (
                "deploy/fake.py",
                "from litenpu.deploy.transport import LXSLClient\n",
                "LXSLClient",
            ),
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
            (
                "deploy/fake.py",
                'FW = "litenpu_scheduler_fw.bin"\n',
                "litenpu_scheduler_fw",
            ),
            ("deploy/fake.py", 'FW = "scheduler_fw.bin"\n', "scheduler_fw"),
            (
                "software/fake.py",
                '#include "software/include/litenpu_runtime.h"\n',
                "software/include/litenpu_runtime.h",
            ),
            (
                "software/fake.py",
                '#include "software/include/litenpu_scheduler.h"\n',
                "software/include/litenpu_scheduler.h",
            ),
            ("tools/fake.py", 'TIER = "c_sw"\n', "c_sw"),
            ("tools/fake.py", 'TIER = "migen_sim"\n', "migen_sim"),
            ("tools/fake.py", 'TIER = "xsim"\n', "xsim"),
            ("tools/fake.py", "runner = HostCSW()\n", "HostCSW"),
            ("driver/fake.c", "#define LITENPU_SERIAL_SYNC 0x4C58534Cu\n", "LITENPU_SERIAL_SYNC"),
            ("driver/fake.c", "#define LITENPU_JOB_ABI_VERSION 2u\n", "LITENPU_JOB_ABI_VERSION"),
            ("tools/fake.py", "parse_scheduler_serial_log(buf)\n", "parse_scheduler_serial_log"),
            ("tools/fake.py", "hdr = JobTableHeader()\n", "JobTableHeader"),
            ("tools/fake.py", "job = JobDesc()\n", "JobDesc"),
            ("tools/fake.py", "state = JobState.DONE\n", "JobState"),
            ("tools/fake.py", "flags = JobFlags.MULTI_IO\n", "JobFlags"),
            ("tools/fake.py", "cmd = SerialCmd.PING\n", "SerialCmd"),
            ("tools/fake.py", "level = SchedDebugLevel.INFO\n", "SchedDebugLevel"),
            ("driver/fake.c", "#define LITENPU_SCHED_DEBUG_PROFILE 2\n", "LITENPU_SCHED_DEBUG_PROFILE"),
            ("driver/fake.c", "/* litenpu_hal_sw_set_caps / litenpu_hal_sw.c */\n", "litenpu_hal_sw_set_caps"),
            ("docs/guide.md", "Removed c_sw and xsim tiers.\n", "c_sw"),
        )
        for rel_path, source, expected_symbol in strict_cases:
            with self.subTest(rel_path=rel_path, source=source):
                hits = cl.scan_legacy_lxsl_references(rel_path, source)
                self.assertTrue(hits, f"expected strict legacy detection for {source!r}")
                self.assertIn(expected_symbol, {v.symbol for v in hits})
                self.assertTrue(
                    all(v.rule == cl.RULE_PRODUCTION_LEGACY_LXSL_REFERENCE for v in hits),
                    hits,
                )
                self.assertEqual(hits, sorted(set(hits), key=lambda v: v.sort_key()))

        for source in (
            '"""Canonical driver scheduler header: driver/include/internal/litenpu_scheduler.h."""\n',
            'URI = "npu://0"\nURI_BM = "baremetal://0"\nURI_MOCK = "mock://"\n',
            "from litenpu.deploy import transport\n",
            "c_switches = 1\ncs_sw = 1\nmigen_simulator = 1\n",
            "LITENPU_JOB_SLOT_QUEUED = 2u\nlitenpu_job_slot_set_next(slot, 1);\n",
            "Timing & Vivado `xsim` Discipline:\n",
            "delta-cycle re-triggering in `xsim`.\n",
        ):
            with self.subTest(clean_source=source):
                self.assertEqual(cl.scan_legacy_lxsl_references("deploy/clean.py", source), [])

        for rel in (
            "common.py",
            "setup.py",
            "__init__.py",
            "tools/probe.py",
            "tools/Makefile",
            "compiler/probe.py",
            "soc/probe.py",
            "core/probe.py",
            "frontend/probe.py",
            "adapters/probe.py",
            "software/probe.py",
            "driver/probe.c",
            "targets/probe.py",
            "deploy/probe.py",
            "bench/probe.py",
            "demo/probe.py",
            "firmware/probe.c",
            "AGENTS.md",
            "README.md",
            "docs/api_software.md",
            "driver/README.md",
            "demo/README.md",
            "bench/README.md",
            "test/README.md",
        ):
            with self.subTest(scan_target=rel):
                self.assertTrue(cl.is_legacy_source_scan_target(rel))
        for rel in (
            "doc/ARCHITECTURE.md",
            "doc/adr/0012-hard-legacy-removal-and-single-package-abi.md",
            "docs/current.py",
            "test/test_abi_compat.py",
            "test/harness/backends.py",
            "test/test_history.md",
            "test/stage/negative.md",
            "build/generated.py",
            "build/docs.md",
            "tools/check_layers.py",
            "tools/architecture_baseline.json",
        ):
            with self.subTest(non_scan_target=rel):
                self.assertFalse(cl.is_legacy_source_scan_target(rel))
        for rel in ("tools/probe.py", "docs/api_software.md", "test/README.md"):
            with self.subTest(compat_alias=rel):
                self.assertEqual(
                    cl._is_legacy_lxsl_scan_target(rel),
                    cl.is_legacy_source_scan_target(rel),
                )

    def test_02c_legacy_uri_alias_and_removed_path_rules(self):
        for alias in ("npu_dev://", "soc://", "litex://"):
            with self.subTest(alias=alias):
                hits = cl.scan_legacy_uri_alias_references(
                    "driver/fake.c",
                    f'static const char *uri = "{alias}";\n',
                )
                self.assertEqual(len(hits), 1, hits)
                self.assertEqual(hits[0].rule, cl.RULE_PRODUCTION_LEGACY_URI_ALIAS)
                self.assertEqual(hits[0].symbol, alias)

        help_hits = cl.scan_legacy_uri_alias_references(
            "deploy/fake.py",
            'HELP = "Use npu_dev://0 or soc:// or litex://"\n',
        )
        self.assertEqual(
            {v.symbol for v in help_hits},
            {"npu_dev://", "soc://", "litex://"},
        )
        self.assertTrue(
            all(v.rule == cl.RULE_PRODUCTION_LEGACY_URI_ALIAS for v in help_hits),
            help_hits,
        )
        for canonical in (
            'URI = "npu://0"\n',
            'URI = "baremetal://0"\n',
            'URI = "mock://"\n',
            "npu_dev_parse_uri();\n",
        ):
            with self.subTest(canonical=canonical):
                self.assertEqual(
                    cl.scan_legacy_uri_alias_references("driver/ok.c", canonical),
                    [],
                )

        removed_paths = (
            "firmware/legacy_lxsl/firmware/main.c,"
            "deploy/legacy_lxsl.py,"
            "software/src/litenpu_runtime.c,"
            "software/include/litenpu_runtime.h,"
            "software/include/litenpu_scheduler.h,"
            "test/baremetal_lxsl/firmware/main.c,"
            "driver/backends/backend_linux_uio.c,"
            "driver/backends/backend_pcie.c,"
            "test/c_fixtures/embedded_model_smoke.c,"
            "test/c_fixtures/pkg_header_check.c,"
            "test/pkg_compiler/__init__.py,"
            "test/test_runtime_u6.py,"
            "test/profiling/c_sw.py,"
            "test/profiling/driver_probe.c,"
            "test/profiling/driver_probe.py,"
            "test/profiling/families/dense.py,"
            "test/profiling/findings.py,"
            "test/profiling/pipeline.py,"
            "test/profiling/profile_model.py,"
            "test/profiling/report.py,"
            "test/test_v4_phase1c_causal_softmax.py,"
            "test/test_v4_phase1d1_zynq_axi_xsim.py"
        ).split(",")
        for rel in removed_paths:
            with self.subTest(removed=rel):
                matched = cl.removed_legacy_path_match(rel)
                self.assertTrue(matched, f"expected removed path match for {rel}")
                hits = cl.scan_removed_legacy_path(rel)
                self.assertEqual(len(hits), 1, hits)
                self.assertEqual(hits[0].rule, cl.RULE_LEGACY_PATH_REINTRODUCED)
                self.assertEqual(hits[0].path, rel)
                self.assertEqual(hits[0].symbol, matched)

        for rel in (
            "software/__init__.py",
            "software/pcie_boot_rom/main.c",
            "software/include/litenpu_abi.h",
            "software/include/litenpu_hal.h",
            "driver/common/litenpu_scheduler.c",
            "driver/include/internal/litenpu_scheduler.h",
            "test/c_fixtures/abi_check.c",
            "test/profiling/adapter_analysis.py",
            "test/profiling/baremetal_analysis.py",
            "test/test_v4_phase1c_gather_rows.py",
            "test/test_v4_phase1d1_targets_wb.py",
        ):
            with self.subTest(allowed=rel):
                self.assertIsNone(cl.removed_legacy_path_match(rel))
                self.assertEqual(cl.scan_removed_legacy_path(rel), [])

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
        self.assertEqual(hits[0].rule, cl.RULE_SOURCE_LIST_DUPLICATE)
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
        self.assertEqual(hits[0].rule, cl.RULE_ABSOLUTE_PATH)
        self.assertEqual(hits[0].symbol, "dev/ttyUSB0")

        baselined, non_baselined = cl.classify_findings(
            hits,
            {
                "exceptions": [{
                    "rule": cl.RULE_ABSOLUTE_PATH,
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
                    "rule": cl.RULE_ABSOLUTE_PATH,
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
        build_dir = (
            cl.REPO_ROOT / "build" / "refactor" / "P3B" / "guard_tests" / "test_arch_synthetic"
        )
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
                "driver/common/litenpu_exec_core.c": (
                    '#include "litenpu_exec_io_internal.h"\n'
                    'int probe(litenpu_exec_io_state_t *io) { return io->ctx_io != 0; }\n'
                ),
                "driver/include/internal/litenpu_session.h": (
                    "#define SHELL_FWD(x) litenpu_session_run(x)\n"
                ),
                "driver/common/litenpu_probe_diag.c": (
                    "static char last_error[64];\n"
                    "struct litenpu_probe_diag { litenpu_load_diag_t diag; };\n"
                ),
                "driver/kernel/core/bad.c": '#include "../../common/litenpu_runner.c"\n',
                "adapters/onnxruntime/bad.c": '#include "litenpu_hw_regs.h"\n',
                "core/bad.py": 'MODEL = "model.onnx"\n',
                "bench/bad.py": "from litenpu.targets import x\n",
                "driver/Makefile": "SRCS := litenpu_bo.c litenpu_scheduler.c\n",
                "deploy/bad.py": (
                    'LEGACY_URI = "soc://dev0"\n'
                    'P = "' + "/" + "workspace" + "/" + "x" + '"\n'
                ),
                "docs/legacy.md": "Removed c_sw tier; old soc:// alias.\n",
                "software/src/legacy_removed.c": "int placeholder;\n",
                "deploy/legacy_lxsl.py": "PLACEHOLDER = 1\n",
                "test/c_fixtures/embedded_model_smoke.c": "int placeholder;\n",
                "test/test_runtime_probe_negative.py": (
                    "PROBE = "
                    + repr(
                        "int probe(litenpu_rt_model_t *rt) { return rt->"
                        + "initialized; }\n"
                    )
                    + "\n"
                ),
                "driver/common/litenpu_plan_validator.c": (
                    "int probe(void) { return compute_stride(2, 4); }\n"
                ),
                "compiler/capabilities.py": (
                    '_MIRROR_OP_NAMES = frozenset({"Conv"})\n'
                ),
            }
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")

            result = cl.check_repo(root, baseline={"exceptions": []}, use_git=False)
            rules = {v.rule for v in result.non_baselined}
            expected = {
                cl.RULE_COMPILER_RUNTIME_IMPORT,
                cl.RULE_TARGETS_DEPENDENCY,
                cl.RULE_DRIVER_COMMON_POSIX_INCLUDE,
                cl.RULE_DRIVER_COMMON_FORBIDDEN_API,
                cl.RULE_DRIVER_COMMON_WEAK_SYMBOL,
                cl.RULE_DRIVER_COMMON_PLATFORM_MACRO,
                cl.RULE_PRODUCTION_LEGACY_LXSL_REFERENCE,
                cl.RULE_PRODUCTION_LEGACY_URI_ALIAS,
                cl.RULE_LEGACY_PATH_REINTRODUCED,
                cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE,
                cl.RULE_ADAPTER_INTERNAL_INCLUDE,
                cl.RULE_CORE_RTL_ONNX_REFERENCE,
                cl.RULE_TARGETS_IMPORT_BOUNDARY,
                cl.RULE_SOURCE_LIST_DUPLICATE,
                cl.RULE_ABSOLUTE_PATH,
                cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
                cl.RULE_OWNERSHIP_INCLUDE_DIRECTION,
                cl.RULE_SESSION_SHELL_OWNERSHIP,
                cl.RULE_SINGLE_ERROR_DIAG_OWNER,
                cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS,
                cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
                cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,
            }
            self.assertTrue(
                expected.issubset(rules),
                f"missing synthetic detections: {sorted(expected - rules)}; got={sorted(rules)}",
            )

    def test_07_baseline_contains_no_unused_entries(self):
        baseline = cl.load_baseline(cl.REPO_ROOT)
        result = cl.run_check(cl.REPO_ROOT, baseline=baseline, use_git=None)
        findings = result.findings
        exceptions = baseline.get("exceptions", [])
        self.assertIsInstance(exceptions, list)
        self.assertTrue(
            exceptions,
            "architecture baseline unexpectedly empty; verify check_layers is scanning files",
        )
        # P7.S2 removed the legacy kernel_core_userspace_include npu_queue.c
        # litenpu_internal.h exception (no baseline replacement).
        self.assertNotIn("kernel_core_userspace_include", baseline.get("rule_notes", {}))
        self.assertFalse([
            entry for entry in exceptions
            if isinstance(entry, dict)
            and entry.get("rule") == cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE
        ])
        # P9.S1 removed both production_test_import adapter/demo exceptions by moving
        # shared model/MNIST/CSR helpers to non-test modules (no baseline replacement).
        self.assertNotIn("production_test_import", baseline.get("rule_notes", {}))
        self.assertFalse([
            entry for entry in exceptions
            if isinstance(entry, dict)
            and entry.get("rule") == cl.RULE_PRODUCTION_TEST_IMPORT
        ])
        self.assertEqual(
            len(result.findings),
            len(result.baselined) + len(result.non_baselined),
        )
        self.assertEqual(result.non_baselined, [])
        unused: list[str] = []
        seen_keys: set[tuple[object, object, str]] = set()
        duplicates: list[str] = []
        for entry in exceptions:
            if not isinstance(entry, dict):
                unused.append(f"<non-dict baseline entry>: {entry!r}")
                continue
            rule = entry.get("rule")
            path = entry.get("path")
            symbols: list[str] = []
            if "match" in entry:
                symbols.append(str(entry["match"]))
            matches = entry.get("matches")
            if isinstance(matches, list):
                symbols.extend(str(m) for m in matches)
            if not rule or not path or not symbols:
                unused.append(f"{rule} {path}: <missing rule/path/match tokens>")
                continue
            live_symbols = {
                v.symbol for v in findings
                if v.rule == rule and v.path == path
            }
            stale = [s for s in symbols if s not in live_symbols]
            if stale:
                unused.append(f"{rule} {path}: {stale}")
            for symbol in symbols:
                key = (rule, path, symbol)
                if key in seen_keys:
                    duplicates.append(f"{rule} {path}: {symbol}")
                seen_keys.add(key)
        self.assertEqual(
            unused,
            [],
            f"Found {len(unused)} unused architecture baseline entry token(s):\n"
            + "\n".join(unused),
        )
        self.assertEqual(
            duplicates,
            [],
            f"Found {len(duplicates)} duplicate architecture baseline entry token(s):\n"
            + "\n".join(duplicates),
        )

    def test_06_new_tool_files_contain_no_absolute_paths(self):
        for rel in (
            "tools/check_layers.py",
            "tools/ownership_metrics.py",
            "tools/capture_baseline.py",
            "tools/capture_structural_baseline.py",
            "tools/architecture_baseline.json",
        ):
            path = cl.REPO_ROOT / rel
            hits = cl.find_absolute_paths_in_text(path.read_text(encoding="utf-8"), rel)
            self.assertEqual(hits, [], f"{rel} contains hardcoded absolute path(s): {hits}")

    def test_08_rule_constants_exported_for_guard_tests(self):
        expected_rules = {
            cl.RULE_COMPILER_RUNTIME_IMPORT,
            cl.RULE_TARGETS_DEPENDENCY,
            cl.RULE_TARGETS_IMPORT_BOUNDARY,
            cl.RULE_PRODUCTION_TEST_IMPORT,
            cl.RULE_ORACLE_INDEPENDENCE_IMPORT,
            cl.RULE_ORACLE_SHARED_MATH_SYMBOL,
            cl.RULE_PYTHON_SYNTAX_ERROR,
            cl.RULE_ADAPTER_INTERNAL_INCLUDE,
            cl.RULE_DRIVER_COMMON_POSIX_INCLUDE,
            cl.RULE_DRIVER_COMMON_BOUNDARY_INCLUDE,
            cl.RULE_DRIVER_COMMON_WEAK_SYMBOL,
            cl.RULE_DRIVER_COMMON_PLATFORM_MACRO,
            cl.RULE_DRIVER_COMMON_FORBIDDEN_API,
            cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE,
            cl.RULE_KERNEL_BUS_USERSPACE_INCLUDE,
            cl.RULE_PRODUCTION_LEGACY_LXSL_REFERENCE,
            cl.RULE_PRODUCTION_LEGACY_URI_ALIAS,
            cl.RULE_LEGACY_PATH_REINTRODUCED,
            cl.RULE_CORE_RTL_ONNX_REFERENCE,
            cl.RULE_LEGACY_HARDWARE_TEMPLATE_MARKER,
            cl.RULE_PHASE3A_DYNAMIC_HOOK_DISPATCH,
            cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP,
            cl.RULE_VALIDATOR_LAYOUT_DERIVATION,
            cl.RULE_LOADER_LAYOUT_DERIVATION,
            cl.RULE_MOCK_HARDWARE_OVERLAP_CLAIM,
            cl.RULE_LEGACY_PKG_ABI_VERSION_MIN,
            cl.RULE_LEGACY_V5_PACKAGE_SURFACE,
            cl.RULE_SOURCE_LIST_DUPLICATE,
            cl.RULE_ABSOLUTE_PATH,
            cl.RULE_DESCRIPTOR_EMITTER_REINTRODUCTION,
            cl.RULE_DESCRIPTOR_BITFIELD_MIRROR,
            cl.RULE_KERNEL_HANDWRITTEN_OP_BRANCH,
            cl.RULE_CPU_FALLBACK_OP_CASE_SET,
            cl.RULE_CPU_FALLBACK_OP_BRANCH_SET,
            cl.RULE_CPU_FALLBACK_FILE_SET,
            cl.RULE_CPU_FALLBACK_SYMBOL_SET,
            cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS,
            cl.RULE_OWNERSHIP_INCLUDE_DIRECTION,
            cl.RULE_SESSION_SHELL_OWNERSHIP,
            cl.RULE_SINGLE_ERROR_DIAG_OWNER,
            cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS,
            cl.RULE_PREPARED_GRAPH_CROSS_LAYER_PTR,
            cl.RULE_SESSION_EXECUTOR_DIRECT_KOPS,
            cl.RULE_GRAPH_HANDLE_OWNER_VIOLATION,
            cl.RULE_VALIDATOR_SUBMODULE_OWNERSHIP,
            cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,
        }
        self.assertEqual(set(cl.RULE_NAMES), expected_rules)
        self.assertEqual(
            cl.OPERATOR_METADATA_RULES,
            (cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,),
        )
        for rules in (
            cl.PHASE3A_RULES,
            cl.PHASE3B_RULES,
            cl.PHASE4_RULES,
            cl.PHASE6_RULES,
            cl.CPU_FALLBACK_FREEZE_RULES,
            cl.OWNERSHIP_RULES,
            cl.OPERATOR_METADATA_RULES,
            cl.LEGACY_BAN_RULES,
        ):
            self.assertTrue(set(rules).issubset(cl.RULE_NAMES), rules)
        self.assertEqual(cl.DESC_EMITTER_RULE, cl.RULE_DESCRIPTOR_EMITTER_REINTRODUCTION)
        self.assertEqual(cl.DESC_MIRROR_RULE, cl.RULE_DESCRIPTOR_BITFIELD_MIRROR)
        self.assertEqual(cl.KERNEL_OP_BRANCH_RULE, cl.RULE_KERNEL_HANDWRITTEN_OP_BRANCH)


if __name__ == "__main__":
    unittest.main()
