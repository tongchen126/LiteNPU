#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Fast structural performance/architecture baseline invariants (no migen.sim)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu import common
from tools import capture_baseline
from tools import capture_structural_baseline
from tools import check_layers as cl


class TestPerfStructures(unittest.TestCase):
    def test_01_package_and_hw_abi_constants_present(self):
        self.assertEqual(int(common.LITENPU_PKG_MAGIC), 0x4E4E584C)
        self.assertEqual(int(common.LITENPU_PKG_ABI_VERSION), 6)
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED"))
        self.assertFalse(hasattr(common, "PackageHeader"))
        self.assertEqual(int(common.LITENPU_HW_ABI_VERSION), 3)
        self.assertEqual(int(common.LITENPU_ABI_VERSION), 3)
        self.assertEqual(int(common.LITENPU_ALIGN_BYTES), 64)
        self.assertEqual(int(common.LITENPU_PHYS_ADDR_BITS), 48)
        self.assertEqual(int(common.HWFeature.CNN), 0x03)
        self.assertEqual(int(common.HWFeature.SEQ_TF), 0x05)
        self.assertEqual(int(common.HWFeature.VIT), 0x07)
        self.assertEqual(int(common.HWFeature.FULL), 0x0F)

    def test_02_public_header_exposes_runtime_api(self):
        header = cl.REPO_ROOT / "driver" / "include" / "litenpu.h"
        text = header.read_text(encoding="utf-8")
        self.assertIn("LITENPU_API", text)
        for symbol in ("litenpu_open", "litenpu_model_load_buffer", "litenpu_session_run"):
            self.assertRegex(text, rf"\b{symbol}\s*\(")
        public_symbols = set(capture_baseline._public_header_symbols(header))
        self.assertTrue(
            {"litenpu_open", "litenpu_model_load_buffer", "litenpu_session_run"}.issubset(public_symbols),
            sorted(public_symbols),
        )
        constants = capture_baseline._c_public_header_constants(header)
        self.assertEqual(int(constants.get("LITENPU_FEAT_FULL", -1)), int(common.HWFeature.FULL))
        self.assertEqual(int(constants.get("LITENPU_FEAT_CNN", -1)), int(common.HWFeature.CNN))

    def test_03_architecture_boundaries_pass(self):
        result = cl.run_check(
            cl.REPO_ROOT,
            baseline=cl.load_baseline(cl.REPO_ROOT),
            use_git=None,
        )
        self.assertTrue(result.ok, f"non-baselined violations: {result.non_baselined[:5]}")
        summary = result.summary()
        self.assertEqual(summary["by_rule_non_baselined"], {}, summary)
        # Guardrails must be live (not an allow-all baseline): synthetic violations fail.
        synthetic_cases = (
            (
                "driver/layer_probe.py",
                "from litenpu.test import harness\n",
                cl.RULE_PRODUCTION_TEST_IMPORT,
                cl.scan_python_source,
            ),
            (
                "targets/layer_probe.py",
                "from litenpu.compiler import x\n",
                cl.RULE_TARGETS_DEPENDENCY,
                cl.scan_python_source,
            ),
            (
                "driver/common/probe.c",
                "__attribute__((weak)) int hook(void);\n#if defined(__linux__)\n#endif\n",
                cl.RULE_DRIVER_COMMON_WEAK_SYMBOL,
                cl.scan_driver_common_source,
            ),
            (
                "driver/kernel/core/probe.c",
                '#include "../../common/litenpu_runner.c"\n',
                cl.RULE_KERNEL_CORE_USERSPACE_INCLUDE,
                lambda rel, text: cl.scan_c_source(rel, text),
            ),
        )
        for rel, text, rule, scanner in synthetic_cases:
            with self.subTest(rule=rule):
                hits = scanner(rel, text)
                self.assertTrue(any(v.rule == rule for v in hits), hits)
                _, non_baselined = cl.classify_findings(hits, cl.load_baseline(cl.REPO_ROOT))
                self.assertTrue(non_baselined, f"{rule} probe was unexpectedly baselined")
        abs_probe = "/" + "workspace" + "/foo"
        abs_hits = cl.find_absolute_paths_in_text(f'p = "{abs_probe}"\n', "deploy/probe.py")
        self.assertEqual([v.rule for v in abs_hits], [cl.RULE_ABSOLUTE_PATH])

    def test_04_baseline_contains_no_absolute_paths(self):
        path = cl.REPO_ROOT / cl.BASELINE_REL
        hits = cl.find_absolute_paths_in_text(path.read_text(encoding="utf-8"), cl.BASELINE_REL_POSIX)
        self.assertEqual(hits, [])
        structural_path = (
            cl.REPO_ROOT / "build" / "refactor" / "baseline" / "structural_baseline.json"
        )
        if structural_path.is_file():
            rel = structural_path.relative_to(cl.REPO_ROOT).as_posix()
            self.assertEqual(
                cl.find_absolute_paths_in_text(
                    structural_path.read_text(encoding="utf-8"),
                    rel,
                ),
                [],
            )

    def test_05_structural_baseline_metrics_and_invariants(self):
        baseline = capture_structural_baseline.build_structural_baseline(cl.REPO_ROOT)
        self.assertEqual(baseline["schema_version"], 1)
        self.assertEqual(baseline["configurations"], ["baseline", "sensitivity"])
        models = baseline["models"]
        self.assertEqual(set(models), set(capture_structural_baseline.REPRESENTATIVE_MODELS))
        self.assertIn("families", baseline)
        self.assertIn("baseline", baseline["families"])
        self.assertIn("sensitivity", baseline["families"])
        for family in ("mlp", "recommender", "classification", "detection", "nlp", "llm"):
            self.assertIn(family, baseline["families"]["baseline"], sorted(baseline["families"]["baseline"]))

        dlinear = models["dlinear_mlp"]["baseline"]
        self.assertEqual(dlinear["status"], "ok")
        self.assertTrue(dlinear["pure_hw_single_seg"])
        self.assertEqual(dlinear["num_steps"], 1)
        self.assertEqual(dlinear["hw_submission_estimate"], 1)
        self.assertEqual(dlinear["cpu_fallback_layers"], 0)
        self.assertEqual(dlinear["copy_passes"], 4)
        self.assertEqual(dlinear["bo_bytes"], 11584)
        self.assertEqual(dlinear["bo_alloc_calls"], 4)
        self.assertEqual(dlinear["bo_bytes_by_partition"]["weights"], 6144)
        self.assertEqual(dlinear["bo_bytes_by_partition"]["epilogue"], 1344)
        self.assertEqual(dlinear["bo_bytes_by_partition"]["arena"], 4096)

        yol_b = models["yolov8n"]["baseline"]
        yol_s = models["yolov8n"]["sensitivity"]
        self.assertEqual(yol_b["status"], "ok")
        self.assertTrue(yol_b["pure_hw_single_seg"])
        self.assertEqual(yol_b["cpu_fallback_layers"], 0)
        self.assertEqual(yol_b["num_steps"], 1)
        if yol_s["status"] == "ok":
            self.assertGreater(yol_s["cpu_fallback_layers"], 0)
            self.assertFalse(yol_s["pure_hw_single_seg"])
            self.assertGreater(yol_s["num_steps"], yol_b["num_steps"])
        else:
            # Sensitivity geometry errors are captured deterministically (no crash/skip).
            self.assertEqual(yol_s["status"], "error")
            self.assertTrue(str(yol_s["error_type"]))
            self.assertTrue(str(yol_s["error"]))

        bert_b = models["bert_base"]["baseline"]
        bert_s = models["bert_base"]["sensitivity"]
        self.assertTrue(bert_b["pure_hw_single_seg"])
        self.assertEqual(bert_b["num_steps"], 1)
        self.assertEqual(bert_b["hw_submission_estimate"], 1)
        self.assertEqual(bert_b["cpu_fallback_layers"], 0)
        self.assertFalse(bert_s["pure_hw_single_seg"])
        self.assertEqual(bert_s["cpu_fallback_layers"], 8)
        self.assertEqual(bert_s["num_steps"], 13)
        self.assertEqual(bert_s["hw_submission_estimate"], 5)

        resnet_b = models["resnet18"]["baseline"]
        self.assertEqual(resnet_b["status"], "ok")
        self.assertGreaterEqual(resnet_b["copy_passes"], 3)
        if resnet_b["pure_hw_single_seg"]:
            self.assertEqual(resnet_b["num_steps"], 1)
            self.assertEqual(resnet_b["hybrid_layers"], 0)
            self.assertEqual(resnet_b["cpu_fallback_layers"], 0)
        else:
            self.assertGreaterEqual(resnet_b["hybrid_layers"], 1)
            self.assertGreaterEqual(resnet_b["num_steps"], 2)

        # Unsupported geometry is captured deterministically instead of crashing the baseline.
        resnet_w4_s = models["resnet18_w4"]["sensitivity"]
        self.assertEqual(resnet_w4_s["status"], "error")
        self.assertIn(resnet_w4_s["error_type"], ("CapabilityError", "ValueError"))
        self.assertIn("group_size=16", resnet_w4_s["error"])

        family_mlp = baseline["families"]["baseline"]["mlp"]
        self.assertEqual(family_mlp["models"], ["dlinear_mlp"])
        self.assertEqual(family_mlp["total_copy_passes"], 4)
        self.assertEqual(family_mlp["total_bo_bytes"], 11584)
        self.assertEqual(family_mlp["pure_hw_single_seg_models"], ["dlinear_mlp"])

        # Snapshot determinism for a fast representative subset.
        subset_a = capture_structural_baseline.build_structural_baseline(
            cl.REPO_ROOT, model_names=("dlinear_mlp", "yolov8n")
        )
        subset_b = capture_structural_baseline.build_structural_baseline(
            cl.REPO_ROOT, model_names=("dlinear_mlp", "yolov8n")
        )
        self.assertEqual(subset_a, subset_b)
        self.assertEqual(set(subset_a["models"]), {"dlinear_mlp", "yolov8n"})

    def test_06_capture_baseline_includes_root_loc_and_structural_summary(self):
        payload = capture_baseline.build_baseline(cl.REPO_ROOT)
        for root_file in ("common.py", "setup.py", "__init__.py"):
            self.assertIn(root_file, payload["source_loc"])
            self.assertEqual(payload["source_loc"][root_file]["files"], 1)
            self.assertGreater(payload["source_loc"][root_file]["lines"], 0)
        structural = payload["structural_baseline"]
        self.assertEqual(structural["artifact"], "structural_baseline.json")
        self.assertEqual(structural["schema_version"], 1)
        dlinear = structural["baseline_models"]["dlinear_mlp"]
        self.assertTrue(dlinear["pure_hw_single_seg"])
        self.assertEqual(dlinear["hw_submission_estimate"], 1)
        self.assertEqual(dlinear["cpu_fallback_layers"], 0)
        self.assertEqual(dlinear["copy_passes"], 4)
        self.assertEqual(dlinear["bo_bytes"], 11584)
        hits = cl.find_absolute_paths_in_text(
            capture_baseline.json.dumps(payload, indent=2, sort_keys=True),
            "baseline.json",
        )
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
