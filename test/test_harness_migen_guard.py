#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Fast unit tests for the harness `migen_sim` / `--tiers all` safety guard."""

from __future__ import annotations

from contextlib import redirect_stderr
import io
import os
import unittest
from unittest import mock

from test.harness.cli import build_arg_parser, main as harness_cli_main
from test.harness.pipeline import (
    MIGEN_SIM_OPT_IN_ENV,
    VerificationPipeline,
    guard_migen_sim_request,
    migen_sim_opt_in_enabled,
)


class TestHarnessMigenSimGuard(unittest.TestCase):
    def test_normalize_all_is_rejected_with_explicit_tier_message(self):
        with self.assertRaises(ValueError) as cm:
            VerificationPipeline.normalize_tiers("all")
        msg = str(cm.exception)
        self.assertIn("all", msg)
        self.assertIn("migen_sim", msg)
        self.assertIn("explicit", msg)

    def test_fast_sw_tiers_unchanged_and_default_cli_is_fast_sw(self):
        self.assertEqual(
            VerificationPipeline.normalize_tiers("ir,emulator,c_sw"),
            ["ir", "emulator", "c_sw"],
        )
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.tiers, "ir,emulator,c_sw")
        self.assertFalse(args.allow_migen_sim)

    def test_migen_sim_medium_large_or_multi_sample_rejected_by_default(self):
        with mock.patch.dict(os.environ, {MIGEN_SIM_OPT_IN_ENV: ""}, clear=False):
            for kwargs in (
                {"scales": ("medium",), "sample_count": 1, "model_count": 1},
                {"scales": ("large",), "sample_count": 1, "model_count": 1},
                {"scales": ("micro",), "sample_count": 2, "model_count": 1},
                {"scales": ("micro",), "sample_count": 1, "model_count": 2},
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError) as cm:
                        guard_migen_sim_request(("ir", "emulator", "migen_sim"), **kwargs)
                    msg = str(cm.exception)
                    self.assertIn("migen_sim", msg)
                    self.assertIn(MIGEN_SIM_OPT_IN_ENV, msg)

    def test_migen_sim_small_single_sample_allowed_and_explicit_opt_in(self):
        with mock.patch.dict(os.environ, {MIGEN_SIM_OPT_IN_ENV: ""}, clear=False):
            self.assertFalse(migen_sim_opt_in_enabled(False))
            guard_migen_sim_request(
                ("ir", "emulator", "migen_sim"),
                scales=("micro",),
                sample_count=1,
                model_count=1,
                allow_migen_sim=False,
            )
            guard_migen_sim_request(
                ("ir", "emulator", "migen_sim"),
                scales=("medium",),
                sample_count=4,
                model_count=2,
                allow_migen_sim=True,
            )
        with mock.patch.dict(os.environ, {MIGEN_SIM_OPT_IN_ENV: "1"}, clear=False):
            self.assertTrue(migen_sim_opt_in_enabled(False))
            guard_migen_sim_request(
                ("ir", "emulator", "migen_sim"),
                scales=("large",),
                sample_count=8,
                model_count=3,
                allow_migen_sim=False,
            )

    def test_cli_rejects_tiers_all_cleanly(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            rc = harness_cli_main(["--tiers", "all"])
        self.assertNotEqual(rc, 0)
        self.assertIn("migen_sim", stderr.getvalue())
        self.assertIn("explicit", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
