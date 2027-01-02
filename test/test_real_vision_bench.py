#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Fast offline unit tests for ``bench/real_vision_bench.py`` and ``litenpu_demo --threads``."""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
import subprocess
import unittest

from litenpu.bench.real_vision_bench import (
    LNSM_MAGIC,
    LNSM_VERSION,
    MODEL_CATALOG,
    MODEL_IDS,
    _aggregate_multistage_mode,
    build_vision_model_stages,
    parse_demo_output,
    prepare_model_artifacts,
)
from litenpu.common import HWFeature, HardwareConfig, get_build_dir


def _make_full_hw_cfg() -> HardwareConfig:
    return HardwareConfig(
        tile_m=32,
        tile_n=32,
        tile_k=32,
        simd_k=16,
        lanes_n=16,
        dma_bus_width=256,
        features=HWFeature.FULL,
        onchip_arena_bytes=131072,
        vram_bytes=2147483648,
    )


class TestRealVisionBench(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = get_build_dir() / "test_real_vision_bench"
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)

    def test_catalog_and_stage_partitioning(self) -> None:
        self.assertEqual(len(MODEL_IDS), 5)
        for mid in MODEL_IDS:
            self.assertIn(mid, MODEL_CATALOG)

        rn18_stages = build_vision_model_stages("resnet18_cifar32_int8", n_cal=1)
        self.assertEqual(len(rn18_stages), 1)
        self.assertEqual(rn18_stages[0].stage_id, "full")

        vit2_stages = build_vision_model_stages("vit_tiny_224_s197_d192_int8", vit_depth=2, n_cal=1)
        self.assertEqual(len(vit2_stages), 1)
        self.assertIn("POS", vit2_stages[0].extra_input_q)
        self.assertEqual(vit2_stages[0].extra_input_q["POS"].size, 197 * 192)

        vit6_stages = build_vision_model_stages("vit_tiny_224_s197_d192_int8", vit_depth=6, n_cal=1)
        self.assertEqual(len(vit6_stages), 2)

    def test_pure_hw_compile_and_lnsm_serialization(self) -> None:
        hw_cfg = _make_full_hw_cfg()
        rec_rn = prepare_model_artifacts(
            "resnet18_cifar32_int8",
            hw_cfg,
            self.work_dir,
            num_samples=1,
        )
        c_rn = rec_rn["compile"]
        self.assertEqual(c_rn["cpu_fallback_layers"], 0)
        self.assertGreater(c_rn["hw_layers"], 0)
        self.assertEqual(c_rn["hw_layers"], c_rn["total_layers"])
        self.assertGreater(c_rn["logical_ops"], 1_000_000_000)

        samples_path = Path(rec_rn["stages"][0]["samples_rel"])
        raw = samples_path.read_bytes()
        magic, ver, n_samp, n_in, n_out = struct.unpack_from("<5I", raw, 0)
        self.assertEqual(magic, LNSM_MAGIC)
        self.assertEqual(ver, LNSM_VERSION)
        self.assertEqual(n_samp, 1)
        self.assertEqual(n_in, 1)
        self.assertEqual(n_out, 1)
        self.assertGreater(rec_rn["samples"]["first_out_nonzero"], 0)
        self.assertGreaterEqual(rec_rn["samples"]["first_out_unique"], 2)

        rec_vit = prepare_model_artifacts(
            "vit_tiny_224_s197_d192_int8",
            hw_cfg,
            self.work_dir,
            vit_depth=2,
            num_samples=1,
        )
        c_vit = rec_vit["compile"]
        self.assertEqual(c_vit["cpu_fallback_layers"], 0)
        self.assertGreater(c_vit["hw_layers"], 0)
        self.assertEqual(c_vit["hw_layers"], c_vit["total_layers"])
        vit_samples_path = Path(rec_vit["stages"][0]["samples_rel"])
        raw_v = vit_samples_path.read_bytes()
        magic_v, ver_v, n_samp_v, n_in_v, n_out_v = struct.unpack_from("<5I", raw_v, 0)
        self.assertEqual(magic_v, LNSM_MAGIC)
        self.assertEqual(ver_v, LNSM_VERSION)
        self.assertEqual(n_samp_v, 1)
        self.assertEqual(n_in_v, 2)  # X + POS
        self.assertEqual(n_out_v, 1)

    def test_demo_output_parser_and_multistage_aggregator(self) -> None:
        sample_txt = (
            "[RISCV-LINUX-DEMO] SUMMARY model=foo.pkg.bin samples=32 checked_bytes=0 "
            "max_ulp=0 avg_lat_us=12000 measured=145.50 GOPS RESULT: PASS (PERF-ONLY)\n"
            "[NPU-PERF] dev=npu-pci cores=2 tile=32x32x32 pe=16x16 f=220.0MHz clk_src=hw-info "
            "feature=0x0000000F model_layers=30 req_feat=0x0003 mode=async threads=2 batch=4 "
            "iters=4 warmup=2 jobs=32 elapsed_us=250000 img_s=128.00 lat_us(p50=11800,min=11000,max=13000)\n"
            "[NPU-PERF] per_core_jobs=[16,16] hw_cyc=100000000 stall_cyc=5000000 "
            "T_core_us=454545.5 T_span_us=227272.7\n"
            "[NPU-PERF] GOPS_wall=145.50 GOPS_busy=80.03 GOPS_padded=160.00 mac_util=71.0% "
            "duty_avg=90.9% parallel=1.82x stall_pct=5.0% overhead_us_per_job=12.5 qdepth=8 "
            "balance=100.0% failed=0 wd=0 RESULT=PASS (PERF-ONLY) VERDICT=NOMINAL\n"
        )
        parsed = parse_demo_output(sample_txt)
        self.assertEqual(parsed["threads"], 2)
        self.assertEqual(parsed["batch"], 4)
        self.assertEqual(parsed["img_per_s"], 128.0)
        self.assertEqual(parsed["per_core_jobs"], [16, 16])
        self.assertAlmostEqual(parsed["GOPS_wall"], 145.5)
        self.assertAlmostEqual(parsed["parallel_x"], 1.82)
        self.assertEqual(parsed["failed_jobs"], 0)
        self.assertEqual(parsed["watchdog_resets"], 0)

        hw_cfg = _make_full_hw_cfg()
        st_recs = [
            {"compile": {"logical_ops": 1_000_000_000, "padded_ops": 1_100_000_000}},
            {"compile": {"logical_ops": 1_000_000_000, "padded_ops": 1_100_000_000}},
        ]
        st_runs = [
            {"rc": 0, "wall_s": 0.5, "parsed": dict(parsed, jobs=10, elapsed_us=100000, hw_cyc=39600000, stall_cyc=3960000)},
            {"rc": 0, "wall_s": 0.5, "parsed": dict(parsed, jobs=10, elapsed_us=100000, hw_cyc=39600000, stall_cyc=3960000)},
        ]
        agg = _aggregate_multistage_mode(st_recs, st_runs, hw_cfg)
        self.assertEqual(agg["rc"], 0)
        self.assertAlmostEqual(agg["parsed"]["img_per_s"], 50.0, places=1)
        self.assertAlmostEqual(agg["parsed"]["GOPS_wall"], 100.0, places=1)
        self.assertAlmostEqual(agg["parsed"]["parallel_x"], 1.8, places=2)
        self.assertAlmostEqual(agg["parsed"]["duty_avg_pct"], 90.0, places=1)
        self.assertAlmostEqual(agg["parsed"]["stall_pct"], 10.0, places=1)

    def test_litenpu_demo_help_and_threads_cli(self) -> None:
        demo_bin = get_build_dir() / "p2_mig_xcku5p_16_2_FULL_220M" / "litenpu_demo"
        if not demo_bin.is_file():
            self.skipTest("litenpu_demo binary not built in default hw dir")
        p_help = subprocess.run([str(demo_bin), "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(p_help.returncode, 0)
        self.assertIn("--threads <T>", p_help.stdout)

        for bad in ("0", "17", "abc"):
            p_bad = subprocess.run(
                [str(demo_bin), "--threads", bad],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertIn("--threads", p_bad.stderr)


if __name__ == "__main__":
    unittest.main()
