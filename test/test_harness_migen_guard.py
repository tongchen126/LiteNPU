#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Fast unit tests for the harness canonical-tier policy (`ir`, `emulator`, `mockplan`)."""

from __future__ import annotations

from contextlib import redirect_stderr
import io
import unittest

from test.harness import ALL_TIERS
from test.harness.cli import build_arg_parser, main as harness_cli_main
from test.harness.pipeline import VerificationPipeline


class TestHarnessCleanTiers(unittest.TestCase):
    def test_all_tiers_is_exactly_canonical_three(self):
        self.assertEqual(ALL_TIERS, ("ir", "emulator", "mockplan"))

    def test_normalize_accepts_canonical_tiers(self):
        self.assertEqual(
            VerificationPipeline.normalize_tiers("ir,emulator,mockplan"),
            ["ir", "emulator", "mockplan"],
        )
        self.assertEqual(
            VerificationPipeline.normalize_tiers([" ir ", "EMULATOR", "MockPlan"]),
            ["ir", "emulator", "mockplan"],
        )
        for tier in ALL_TIERS:
            other = next(t for t in ALL_TIERS if t != tier)
            with self.subTest(tier=tier):
                self.assertEqual(
                    VerificationPipeline.normalize_tiers((tier, other)),
                    [tier, other],
                )

    def test_normalize_rejects_all_removed_and_unknown_tiers(self):
        with self.assertRaises(ValueError) as cm:
            VerificationPipeline.normalize_tiers("all")
        msg = str(cm.exception)
        self.assertIn("all", msg)
        self.assertIn("canonical", msg)

        for bad in ("c_sw", "migen_sim", "xsim", "fpga", "bogus_tier"):
            for spec in (bad, f"ir,{bad}"):
                with self.subTest(bad=bad, spec=spec):
                    with self.assertRaises(ValueError) as exc_cm:
                        VerificationPipeline.normalize_tiers(spec)
                    exc_msg = str(exc_cm.exception)
                    self.assertIn(bad, exc_msg)
                    self.assertIn("canonical", exc_msg)
                    self.assertIn("mockplan", exc_msg)

    def test_cli_default_help_and_removed_options(self):
        parser = build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.tiers, "ir,emulator,mockplan")
        self.assertEqual(args.tiers, ",".join(ALL_TIERS))

        help_text = parser.format_help()
        self.assertIn("ir", help_text)
        self.assertIn("emulator", help_text)
        self.assertIn("mockplan", help_text)
        for forbidden in (
            "c_sw", "migen_sim", "xsim", "fpga",
            "--allow-migen-sim", "--load", "--port", "--baud", "--cable",
            "--rebuild-fw", "--no-rebuild-fw", "--idle-timeout",
            "/dev/",
        ):
            self.assertNotIn(forbidden, help_text)

        for opt in (
            "--allow-migen-sim", "--load", "--port", "--baud", "--cable",
            "--rebuild-fw", "--no-rebuild-fw", "--idle-timeout",
        ):
            with self.subTest(opt=opt), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    parser.parse_args([opt])
                self.assertEqual(cm.exception.code, 2)

    def test_cli_rejects_all_removed_and_unknown_tiers_cleanly(self):
        for bad in ("all", "c_sw", "migen_sim", "xsim", "fpga", "bogus_tier"):
            stderr = io.StringIO()
            with self.subTest(bad=bad), redirect_stderr(stderr):
                rc = harness_cli_main(["--tiers", bad])
            self.assertEqual(rc, 2)
            self.assertIn("[HARNESS ERROR]", stderr.getvalue())
            self.assertIn(bad, stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
