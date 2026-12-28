#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
"""Unit tests for ``litenpu.bench.perf_evidence`` (Stage PF0 WP PF0.1)."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
import importlib.util

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_perf_evidence():
    try:
        from litenpu.bench import perf_evidence as mod
        return mod
    except ModuleNotFoundError:
        mod_path = _REPO_ROOT / "bench" / "perf_evidence.py"
        spec = importlib.util.spec_from_file_location("bench_perf_evidence", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


pe = _load_perf_evidence()


def _make_valid_evidence(**overrides) -> dict:
    base = {
        "stage": "pf0",
        "wp": "PF0.1",
        "base_commit": "2122e0f",
        "files_sha256": {"bench/perf_evidence.py": "0" * 64},
        "commands": [
            {
                "cmd": "python3 -m unittest test.test_perf_evidence -v",
                "rc": 0,
                "status": "fresh",
            }
        ],
        "tool_versions": {"python": "3.11.18"},
        "scope": "host",
        "evidence_status": "fresh",
        "baseline_target": {"baseline": "stage0", "target": "pf0"},
        "hardware_config": {"board": "RK-XCKU5P", "features": "FULL"},
        "package_sha256": "a" * 64,
        "model": "unit_fixture",
        "mode": "unit",
        "warmup": 5,
        "reps": 20,
        "counters": {"bo_map_calls": 0, "ulp_mismatch_bytes": 0, "leak_count": 0},
        "result": "PASS",
        "notes": "Synthetic host unit test record.",
    }
    base.update(overrides)
    return base


def _make_sample_ledger() -> dict:
    stage0 = pe.build_ledger_stage_record(
        stage="stage0",
        gate="G0",
        label="Stage 0 Baseline",
        commit_sha="2122e0f",
        scope="host",
        evidence_status="fresh",
        model="structural_baseline",
        mode="static",
        warmup=0,
        reps=1,
        baseline_target="B0",
        files_sha256={"driver/include/litenpu.h": "1" * 64},
        package_sha256="2" * 64,
        hardware_config={"board": "RK-XCKU5P", "num_cores": 2, "features": "FULL"},
        deterministic_counters={"pcie": {"scrub_batches_for_256mib": 4096}},
        counters={
            "scrub_batches_for_256mib": 4096,
            "bo_map_calls": 100,
            "ulp_mismatch_bytes": 0,
            "design_wns_ns": 0.012,
        },
        latency_throughput_metrics={
            "live_board": {
                "scope": "board",
                "evidence_status": "skipped",
                "result": "SKIPPED",
                "note": "Read-only Stage 0; deferred to PF0.4.",
            }
        },
        delta_vs_baseline={"note": "self-baseline"},
        result="PASS",
        verdict="PASS",
    )
    return {
        "schema_version": 1,
        "ledger_name": "Test LiteNPU Perf Ledger",
        "created_utc": "2026-12-28T00:00:00Z",
        "updated_utc": "2026-12-28T00:00:00Z",
        "baseline_stage": "stage0",
        "baseline_commit": "2122e0f",
        "planned_stage_sequence": [
            {"stage": "stage0", "gate": "G0", "label": "Stage 0", "status": "RECORDED"},
            {"stage": "stage1", "gate": "G1", "label": "Stage 1", "status": "PENDING"},
            {"stage": "pf1", "gate": "G-PF1", "label": "PF1", "status": "PENDING"},
        ],
        "stages": [stage0],
    }


class TestPerfEvidenceSchemaEnums(unittest.TestCase):
    def test_valid_enums_accepted(self):
        for scope in pe.ALLOWED_SCOPES:
            self.assertEqual(pe.validate_scope(scope), scope)
        for status in pe.ALLOWED_EVIDENCE_STATUS:
            self.assertEqual(pe.validate_evidence_status(status), status)
        for result in pe.ALLOWED_RESULTS:
            self.assertEqual(pe.validate_result(result), result)
        for verdict in pe.ALLOWED_VERDICTS:
            self.assertEqual(pe.validate_verdict(verdict), verdict)
        for stage in ("g0", "stage0", "pf0", "pf1_r", "rt1_build_a", "rt2_build_b_pf2", "final"):
            self.assertEqual(pe.validate_stage(stage), stage)

    def test_invalid_enums_rejected(self):
        with self.assertRaises(ValueError):
            pe.validate_scope("Board")
        with self.assertRaises(ValueError):
            pe.validate_scope("emulator")
        with self.assertRaises(ValueError):
            pe.validate_evidence_status("FRESH")
        with self.assertRaises(ValueError):
            pe.validate_evidence_status("cached")
        with self.assertRaises(ValueError):
            pe.validate_result("pass")
        with self.assertRaises(ValueError):
            pe.validate_result("OK")
        with self.assertRaises(ValueError):
            pe.validate_verdict("FAIL")
        with self.assertRaises(ValueError):
            pe.validate_stage("unknown_stage")

    def test_evidence_record_validation_and_honesty_guards(self):
        rec = _make_valid_evidence()
        self.assertEqual(pe.validate_evidence_record(rec, require_7_6=True), [])

        # Missing required §5.4 field must fail
        missing = dict(rec)
        del missing["counters"]
        issues = pe.validate_evidence_record(missing, require_7_6=False)
        self.assertTrue(any("counters" in m for m in issues), issues)

        # Blocked / skipped evidence cannot claim PASS
        blocked_pass = _make_valid_evidence(evidence_status="blocked", result="PASS")
        issues = pe.validate_evidence_record(blocked_pass)
        self.assertTrue(any("Honesty violation" in m for m in issues), issues)

        skipped_pass = _make_valid_evidence(evidence_status="skipped", result="PASS")
        issues = pe.validate_evidence_record(skipped_pass)
        self.assertTrue(any("Honesty violation" in m for m in issues), issues)

        # Valid blocked evidence must pass
        blocked_ok = _make_valid_evidence(evidence_status="blocked", result="BLOCKED")
        self.assertEqual(pe.validate_evidence_record(blocked_ok), [])

        # Host evidence cannot claim board PASS
        fake_board = _make_valid_evidence(scope="host", result="PASS", claims_board_pass=True)
        issues = pe.validate_evidence_record(fake_board)
        self.assertTrue(any("Board-PASS" in m for m in issues), issues)

        # reused-with-hash requires hash evidence
        reused_empty = _make_valid_evidence(
            evidence_status="reused-with-hash",
            files_sha256={},
            package_sha256=None,
        )
        issues = pe.validate_evidence_record(reused_empty)
        self.assertTrue(any("reused-with-hash" in m for m in issues), issues)

        # Invalid command status rejected
        bad_cmd = _make_valid_evidence(
            commands=[{"cmd": "python3 tools/check_layers.py", "rc": 0, "status": "BOGUS"}]
        )
        issues = pe.validate_evidence_record(bad_cmd)
        self.assertTrue(any("commands[0].status" in m for m in issues), issues)

    def test_timing_protocol_floors(self):
        self.assertEqual(pe.validate_timing_protocol(5, 20, workload_class="standard"), [])
        self.assertEqual(pe.validate_timing_protocol(5, 3, workload_class="llm"), [])
        self.assertTrue(pe.validate_timing_protocol(4, 20, workload_class="standard"))
        self.assertTrue(pe.validate_timing_protocol(5, 19, workload_class="standard"))
        self.assertTrue(pe.validate_timing_protocol(5, 2, workload_class="llm"))


class TestDeterministicCounters(unittest.TestCase):
    def test_catalog_covers_pf0_1_required_counters(self):
        required = {
            "bo_map_calls",
            "mmap_calls",
            "bo_sync_calls",
            "bo_sync_bytes",
            "bo_write_calls",
            "bo_read_calls",
            "ioctl_calls",
            "host_staging_bytes",
            "ring_rebuild_count",
            "reloc_count",
            "ring_h2c_bytes",
            "descriptor_reuse_count",
            "sync_flush_calls",
            "sync_range_count",
            "axi_ar_count",
            "onchip_bytes",
            "weight_header_bytes",
            "m_padding_tokens",
            "package_bytes",
            "vram_bytes",
            "ulp_mismatch_bytes",
            "leak_count",
        }
        self.assertTrue(required.issubset(set(pe.DETERMINISTIC_COUNTER_MAP)))
        tmpl = pe.empty_counter_template(fill=0)
        self.assertEqual(set(tmpl.keys()), set(pe.DETERMINISTIC_COUNTER_MAP.keys()))

    def test_aggregation_modes_and_exact_mismatch(self):
        samples = [
            {
                "bo_map_calls": 2,
                "vram_bytes": 1000,
                "warm_state_count": 1,
                "custom_exact_ok": 7,
                "custom_exact_bad": 10,
            },
            {
                "bo_map_calls": 3,
                "vram_bytes": 1500,
                "warm_state_count": 4,
                "custom_exact_ok": 7,
                "custom_exact_bad": 12,
            },
            {
                "bo_map_calls": 5,
                "vram_bytes": 1200,
                "warm_state_count": 2,
                "custom_exact_ok": 7,
                "custom_exact_bad": 10,
            },
        ]
        agg = pe.aggregate_deterministic_counters(
            samples,
            custom_modes={"custom_exact_ok": "exact", "custom_exact_bad": "exact"},
        )
        self.assertEqual(agg["sample_count"], 3)
        self.assertEqual(agg["summary"]["bo_map_calls"], 10)  # sum
        self.assertEqual(agg["summary"]["vram_bytes"], 1500)  # max
        self.assertEqual(agg["summary"]["warm_state_count"], 2)  # last
        self.assertEqual(agg["summary"]["custom_exact_ok"], 7)  # exact invariant
        self.assertTrue(agg["details"]["custom_exact_ok"]["invariant"])
        self.assertFalse(agg["details"]["custom_exact_bad"]["invariant"])
        self.assertEqual(agg["exact_mismatches"], ["custom_exact_bad"])

        with self.assertRaises(ValueError):
            pe.aggregate_deterministic_counters([{"bo_map_calls": True}])
        with self.assertRaises(ValueError):
            pe.aggregate_deterministic_counters([{"bo_map_calls": float("nan")}])

    def test_compare_counter_snapshots_regression_detection(self):
        base = {
            "bo_map_calls": 10,
            "descriptor_reuse_count": 20,
            "ulp_mismatch_bytes": 0,
            "leak_count": 0,
        }
        improved = {
            "bo_map_calls": 4,
            "descriptor_reuse_count": 25,
            "ulp_mismatch_bytes": 0,
            "leak_count": 0,
        }
        res_ok = pe.compare_counter_snapshots(base, improved)
        self.assertFalse(res_ok["has_regression"])
        self.assertEqual(res_ok["counters"]["bo_map_calls"]["delta"], -6)
        self.assertEqual(res_ok["counters"]["bo_map_calls"]["pct_change"], -60.0)

        regressed = {
            "bo_map_calls": 12,
            "descriptor_reuse_count": 15,
            "ulp_mismatch_bytes": 1,
            "leak_count": 0,
        }
        res_bad = pe.compare_counter_snapshots(base, regressed)
        self.assertTrue(res_bad["has_regression"])
        self.assertEqual(
            set(res_bad["regressions"]),
            {"bo_map_calls", "descriptor_reuse_count", "ulp_mismatch_bytes"},
        )

        # Tolerance allows +20% on bo_map_calls while still flagging zero_required
        res_tol = pe.compare_counter_snapshots(
            base,
            regressed,
            relative_tolerances={"bo_map_calls": 0.25},
        )
        self.assertNotIn("bo_map_calls", res_tol["regressions"])
        self.assertIn("ulp_mismatch_bytes", res_tol["regressions"])


class TestLatencyStatistics(unittest.TestCase):
    def test_percentile_linear_and_warmup_discard(self):
        # 2 warmup cold spikes (999.0, 888.0) + 20 clean measured samples 1.0..20.0
        samples = [999.0, 888.0] + [float(i) for i in range(1, 21)]
        stats = pe.compute_latency_stats(samples, warmup=2, unit="ms", include_samples=True)
        self.assertEqual(stats["total_samples"], 22)
        self.assertEqual(stats["warmup"], 2)
        self.assertEqual(stats["reps"], 20)
        self.assertAlmostEqual(stats["min"], 1.0, places=9)
        self.assertAlmostEqual(stats["max"], 20.0, places=9)
        self.assertAlmostEqual(stats["median"], 10.5, places=9)
        # Linear interpolation on 1..20: index = 19 * 0.95 = 18.05 -> 19 + 0.05 * 1 = 19.05
        self.assertAlmostEqual(stats["p95"], 19.05, places=9)
        self.assertAlmostEqual(stats["p99"], 19.81, places=9)
        self.assertAlmostEqual(stats["mean"], 10.5, places=9)
        self.assertAlmostEqual(stats["p25"], 5.75, places=9)
        self.assertAlmostEqual(stats["p75"], 15.25, places=9)
        self.assertAlmostEqual(stats["iqr"], 9.5, places=9)
        self.assertGreater(stats["stdev"], 0.0)
        self.assertEqual(len(stats["measured_samples"]), 20)

    def test_single_sample_and_error_cases(self):
        single = pe.compute_latency_stats([42.5], warmup=0)
        self.assertEqual(single["min"], 42.5)
        self.assertEqual(single["median"], 42.5)
        self.assertEqual(single["p95"], 42.5)
        self.assertEqual(single["max"], 42.5)
        self.assertEqual(single["stdev"], 0.0)

        with self.assertRaises(ValueError):
            pe.compute_latency_stats([1.0, 2.0], warmup=2)
        with self.assertRaises(ValueError):
            pe.compute_latency_stats([1.0, float("inf")], warmup=0)
        with self.assertRaises(ValueError):
            pe.percentile_linear([1.0, 2.0], 101.0)

    def test_measure_callable_with_synthetic_clock(self):
        # 2 warmup calls (100ms each) + 4 measured calls (10, 20, 30, 40 ms)
        durations_s = [0.100, 0.100, 0.010, 0.020, 0.030, 0.040]
        now = [0.0]
        idx = [0]

        def fake_clock() -> float:
            return now[0]

        def work() -> None:
            now[0] += durations_s[idx[0]]
            idx[0] += 1

        res = pe.measure_callable(work, warmup=2, reps=4, clock=fake_clock, unit="ms")
        self.assertEqual(res["warmup"], 2)
        self.assertEqual(res["reps"], 4)
        self.assertAlmostEqual(res["min"], 10.0, places=6)
        self.assertAlmostEqual(res["median"], 25.0, places=6)
        self.assertAlmostEqual(res["max"], 40.0, places=6)
        self.assertAlmostEqual(res["p95"], 38.5, places=6)


class TestABInterleavedRunner(unittest.TestCase):
    def test_schedule_patterns(self):
        abba = pe.build_ab_schedule(4, pattern="abba")
        self.assertEqual(
            abba,
            [
                (0, "A"), (0, "B"),
                (1, "B"), (1, "A"),
                (2, "A"), (2, "B"),
                (3, "B"), (3, "A"),
            ],
        )
        ab = pe.build_ab_schedule(3, pattern="ab")
        self.assertEqual(
            ab,
            [(0, "A"), (0, "B"), (1, "A"), (1, "B"), (2, "A"), (2, "B")],
        )
        with self.assertRaises(ValueError):
            pe.build_ab_schedule(0, pattern="abba")
        with self.assertRaises(ValueError):
            pe.build_ab_schedule(2, pattern="invalid")

    def test_run_ab_interleaved_order_and_drift_cancellation(self):
        # Add linear drift (+1 ms per call) so ABBA cancels drift between A and B.
        now = [0.0]
        step = [0]
        log: list[str] = []

        def fake_clock() -> float:
            return now[0]

        def run_a() -> None:
            log.append("A")
            # Base cost 20ms + 1ms * step
            now[0] += (20.0 + step[0]) / 1000.0
            step[0] += 1

        def run_b() -> None:
            log.append("B")
            # Base cost 10ms + 1ms * step (2x faster before drift)
            now[0] += (10.0 + step[0]) / 1000.0
            step[0] += 1

        res = pe.run_ab_interleaved(
            run_a,
            run_b,
            warmup=2,
            reps=4,
            pattern="abba",
            label_a="b0",
            label_b="pf1",
            clock=fake_clock,
            unit="ms",
            cpu_affinity=[2, 3],
            apply_affinity=False,
            irq_isolation_note="isolated test cpus",
        )
        self.assertEqual(res["warmup_order"], ["A", "B", "B", "A"])
        self.assertEqual(res["execution_order"], ["A", "B", "B", "A", "A", "B", "B", "A"])
        self.assertEqual(log, res["warmup_order"] + res["execution_order"])
        self.assertEqual(res["baseline"]["warmup"], 2)
        self.assertEqual(res["baseline"]["reps"], 4)
        self.assertEqual(res["target"]["reps"], 4)
        # Under symmetric ABBA drift, mean(B) - mean(A) is exactly -10.0 ms!
        self.assertAlmostEqual(
            res["target"]["mean"] - res["baseline"]["mean"],
            -10.0,
            places=6,
        )
        self.assertAlmostEqual(res["paired_deltas"]["delta_median"], -10.0, places=6)
        self.assertEqual(res["environment"]["cpu_affinity_requested"], [2, 3])
        self.assertFalse(res["environment"]["cpu_affinity_applied"])
        self.assertEqual(res["environment"]["irq_isolation_note"], "isolated test cpus")


class TestAbsolutePathGuard(unittest.TestCase):
    def test_detects_posix_windows_and_file_uri_paths(self):
        # Construct synthetic absolute paths dynamically so this test file contains zero literals.
        posix_abs = "/" + "opt" + "/" + "litenpu" + "/" + "model.onnx"
        win_abs = "C:" + chr(92) + "Users" + chr(92) + "dev" + chr(92) + "pkg.bin"
        file_uri = "file://" + "/" + "var" + "/" + "tmp" + "/" + "out.json"
        benign_null = "/" + "dev" + "/" + "null"

        hits_posix = pe.find_absolute_paths_in_text(f"cmd --in {posix_abs}")
        self.assertEqual(len(hits_posix), 1)
        self.assertEqual(hits_posix[0]["kind"], "posix_abs")

        hits_win = pe.find_absolute_paths_in_text(f"path={win_abs}")
        self.assertEqual(len(hits_win), 1)
        self.assertEqual(hits_win[0]["kind"], "windows_abs")

        hits_uri = pe.find_absolute_paths_in_text(f"ref={file_uri}")
        self.assertEqual(len(hits_uri), 1)
        self.assertEqual(hits_uri[0]["kind"], "file_uri")

        # Relative paths, env vars, URLs, ratios, and benign null device are allowed
        safe_text = "\n".join([
            "build/verify/pf0/baseline_matrix.json",
            "${LITENPU_BUILD_DIR:-build}/verify/perf_ledger.json",
            "npu://0000:1f:00.0 baremetal://0 https://example.com/docs/v1",
            "metric 3.1 tok/s and 320 ms/tok with 16/32 ratio",
            f"redirect > {benign_null}",
        ])
        self.assertEqual(pe.find_absolute_paths_in_text(safe_text), [])

    def test_recursive_object_rejection_and_sanitization(self):
        posix_abs = "/" + "home" + "/" + "tester" + "/" + "secret.bin"
        bad_record = _make_valid_evidence(
            files_sha256={posix_abs: "0" * 64},
            notes=f"loaded from {posix_abs}",
        )
        issues = pe.validate_evidence_record(bad_record, check_paths=True)
        self.assertGreaterEqual(len(issues), 2)
        with self.assertRaises(ValueError):
            pe.assert_no_absolute_paths(bad_record)

        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            fake_ext_build = Path(tmp) / "ext_build"
            fake_repo.mkdir()
            fake_ext_build.mkdir()

            in_repo = fake_repo / "bench" / "perf_evidence.py"
            in_build = fake_ext_build / "verify" / "pf0" / "out.json"
            self.assertEqual(
                pe.sanitize_path(in_repo, repo_root=fake_repo),
                "bench/perf_evidence.py",
            )
            self.assertEqual(
                pe.sanitize_path(in_build, repo_root=fake_repo, build_dir=fake_ext_build),
                "${LITENPU_BUILD_DIR:-build}/verify/pf0/out.json",
            )

            nested = {
                "files": {str(in_repo): "abc"},
                "cmd": f"python3 {in_repo} --out {in_build}",
            }
            cleaned = pe.sanitize_record_paths(
                nested,
                repo_root=fake_repo,
                build_dir=fake_ext_build,
            )
            self.assertEqual(cleaned["files"], {"bench/perf_evidence.py": "abc"})
            self.assertEqual(
                cleaned["cmd"],
                "python3 bench/perf_evidence.py --out ${LITENPU_BUILD_DIR:-build}/verify/pf0/out.json",
            )
            pe.assert_no_absolute_paths(cleaned)

            # External unmapped absolute path must be rejected
            with self.assertRaises(ValueError):
                pe.sanitize_path(posix_abs, repo_root=fake_repo, build_dir=fake_ext_build)

    def test_perf_evidence_module_has_no_targets_import_or_abs_paths(self):
        src_path = _REPO_ROOT / "bench" / "perf_evidence.py"
        src_text = src_path.read_text(encoding="utf-8")
        self.assertEqual(pe.find_absolute_paths_in_text(src_text), [])
        tree = ast.parse(src_text, filename="bench/perf_evidence.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("targets", alias.name.split("."))
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("targets", node.module.split("."))


class TestPerfLedgerComparison(unittest.TestCase):
    def test_upsert_and_markdown_table_rendering(self):
        ledger = _make_sample_ledger()
        self.assertEqual(pe.validate_perf_ledger(ledger), [])

        stage1 = pe.build_ledger_stage_record(
            stage="stage1",
            gate="G1",
            label="Stage 1 Resident BO & PCIe Quick Wins",
            commit_sha="abc1234",
            scope="host",
            evidence_status="fresh",
            model="structural_stage1",
            mode="unit",
            warmup=5,
            reps=20,
            baseline_target="stage0",
            files_sha256={"driver/include/litenpu.h": "3" * 64},
            package_sha256="2" * 64,
            hardware_config={"board": "RK-XCKU5P", "num_cores": 2, "features": "FULL"},
            deterministic_counters={"pcie": {"scrub_batches_for_256mib": 256}},
            counters={
                "scrub_batches_for_256mib": 256,
                "bo_map_calls": 0,
                "ulp_mismatch_bytes": 0,
                "design_wns_ns": 0.012,
            },
            latency_throughput_metrics={},
            delta_vs_baseline={"scrub_batches_for_256mib": -3840},
            result="PASS",
            verdict="PASS",
        )
        updated = pe.upsert_ledger_stage(ledger, stage1)
        # Original ledger must remain unmodified
        self.assertEqual(len(ledger["stages"]), 1)
        self.assertEqual(len(updated["stages"]), 2)
        planned_s1 = [p for p in updated["planned_stage_sequence"] if p["stage"] == "stage1"][0]
        self.assertEqual(planned_s1["status"], "RECORDED")

        md = pe.format_perf_ledger_comparison_markdown(updated, baseline_stage="stage0")
        self.assertIn("# Test LiteNPU Perf Ledger", md)
        self.assertIn("| `stage0` | `G0` | `2122e0f` | `host` | `fresh` | **PASS** | **PASS** |", md)
        self.assertIn("| `stage1` | `G1` | `abc1234` | `host` | `fresh` | **PASS** | **PASS** |", md)
        self.assertIn("| `pf1` | `G-PF1` | `—` | `—` | `pending` | PENDING | — |", md)
        self.assertIn("`scrub_batches_for_256mib`", md)
        self.assertIn("-3,840 (-93.8%)", md)
        self.assertIn("-100 (-100.0%)", md)
        self.assertIn("## 3. Measurement Provenance & Unmeasured / Blocked Notes", md)
        self.assertEqual(pe.find_absolute_paths_in_text(md), [])

    def test_cli_subcommands_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ev_path = tmp_dir / "evidence.json"
            ld_path = tmp_dir / "perf_ledger.json"
            md_path = tmp_dir / "comparison.md"
            ev_path.write_text(json.dumps(_make_valid_evidence(), indent=2), encoding="utf-8")
            ld_path.write_text(json.dumps(_make_sample_ledger(), indent=2), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(pe.main(["validate-evidence", str(ev_path)]), 0)
            self.assertIn("OK", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(pe.main(["validate-ledger", str(ld_path)]), 0)
            self.assertIn("OK", buf.getvalue())

            self.assertEqual(pe.main(["format-ledger", str(ld_path), "--out", str(md_path)]), 0)
            self.assertIn("Test LiteNPU Perf Ledger", md_path.read_text(encoding="utf-8"))

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(
                    pe.main(["stats", "--values", "99,10,20,30,40", "--warmup", "1", "--unit", "ms"]),
                    0,
                )
            parsed_stats = json.loads(buf.getvalue())
            self.assertEqual(parsed_stats["reps"], 4)
            self.assertAlmostEqual(parsed_stats["median"], 25.0, places=6)

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(pe.main(["check-paths", str(ev_path)]), 0)

            bad_path = tmp_dir / "bad.json"
            bad_path.write_text(
                json.dumps({"p": "/" + "opt" + "/" + "bad" + "/" + "file"}),
                encoding="utf-8",
            )
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                self.assertEqual(pe.main(["check-paths", str(bad_path)]), 1)
            self.assertIn("violations", err_buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(pe.main(["counter-template"]), 0)
            cat = json.loads(buf.getvalue())
            self.assertEqual(cat["schema_version"], 1)
            self.assertGreaterEqual(len(cat["counters"]), 30)


class TestPF0WorkspaceArtifacts(unittest.TestCase):
    def test_existing_perf_ledger_and_pf0_baseline_matrix(self):
        build_dir = Path(os.environ.get("LITENPU_BUILD_DIR", "build"))
        if not build_dir.is_absolute():
            build_dir = _REPO_ROOT / build_dir

        ledger_path = build_dir / "verify" / "perf_ledger.json"
        if ledger_path.is_file():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(pe.validate_perf_ledger(ledger, check_paths=True), [])
            md = pe.format_perf_ledger_comparison_markdown(ledger)
            self.assertIn("stage0", md)
            self.assertEqual(pe.find_absolute_paths_in_text(md), [])

        matrix_path = build_dir / "verify" / "pf0" / "baseline_matrix.json"
        if matrix_path.is_file():
            matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
            self.assertEqual(
                pe.validate_evidence_record(matrix, require_7_6=True, check_paths=True),
                [],
            )
            self.assertEqual(matrix["stage"], "pf0")
            self.assertEqual(matrix["wp"], "PF0.1")
            self.assertEqual(matrix["scope"], "host")
            # Ensure unmeasured live board entries are never mislabeled PASS
            for entry in matrix.get("model_matrix", []):
                if entry.get("live_board_baseline", {}).get("evidence_status") in ("blocked", "skipped"):
                    self.assertNotEqual(entry["live_board_baseline"].get("result"), "PASS")


if __name__ == "__main__":
    unittest.main()
