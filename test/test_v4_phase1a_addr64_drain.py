#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU v4 Phase 1A static residue guard for legacy OnChip DMA flag symbols."""

from __future__ import annotations

from pathlib import Path
import re
import unittest


_REPO_ROOT = Path(__file__).resolve().parent.parent


class TestV4Phase1AAddr64AndDrain(unittest.TestCase):
    """Static codebase verification for LiteNPU v4 Phase 1A."""

    def test_00_zero_legacy_onchip_flag_residue_in_codebase(self) -> None:
        """Verify zero `LITENPU_ONCHIP_DMA_FLAG` or `0x80000000` OnChip DMA bit residue in code."""
        offenders: list[str] = []
        flag_pat = re.compile(r"\b(LITE(?:NPU|XNN)_ONCHIP_DMA_FLAG|is_onchip_arena_offset)\b")
        hex_pat  = re.compile(r"0x8000_?0000", re.IGNORECASE)
        ctx_pat  = re.compile(r"onchip|on-chip|arena", re.IGNORECASE)

        for ext in ("*.py", "*.c", "*.h"):
            for path in sorted(_REPO_ROOT.rglob(ext)):
                if path.resolve() == Path(__file__).resolve():
                    continue
                rel = path.relative_to(_REPO_ROOT)
                if rel.parts and rel.parts[0] in ("build", ".git"):
                    continue
                for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                    stripped = line.strip()
                    if flag_pat.search(line):
                        offenders.append(f"{rel}:{lineno}: {stripped}")
                    elif hex_pat.search(line) and ctx_pat.search(line):
                        if stripped.startswith(("#", "/*", "*", "//")):
                            continue
                        offenders.append(f"{rel}:{lineno}: {stripped}")

        self.assertEqual(offenders, [], "Legacy OnChip DMA flag residue found:\n" + "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
