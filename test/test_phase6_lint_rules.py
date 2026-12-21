#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 6 P6-LINT-RULES tests for `tools/check_layers.py` descriptor guard rules.

Covers:
  * `descriptor_emitter_reintroduction`: legacy C `litenpu_` + `emit_*` definitions,
    declarations, and calls are rejected outside the sole compiler emitter
    `compiler/plan_emitter.py`;
  * `descriptor_bitfield_mirror`: hand-written mirrored `HWTileDesc` bitfield/field
    constants, manual field composition, opcode encoders, and duplicate packers are
    rejected outside generated contract artifacts/approved thin wrappers;
  * `kernel_handwritten_op_branch`: active Phase 7 guard rejects kernel mirrored
    constants, manual descriptor field bitops, duplicate packers, and hand-written
    per-op validation/span branches with an empty legacy exemption set (the
    `npu_graph.c` table-driven rewrite removed the former exemption);
  * synthetic positive/negative self-tests, allowed generated/exempt modules, and
    real-tree zero non-baselined / zero new baseline entries.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import check_layers as cl
from test.harness.validator_sources import _validator_sources


_NEW_PHASE6_RULES = cl.PHASE6_RULES

_LINT_TMP_ROOT = cl.REPO_ROOT / "build" / "refactor" / "P6" / "LINT_RULES" / "tmp"


def _emit(suffix: str = "") -> str:
    """Return the legacy C emitter identifier without embedding it as a raw token."""
    return "litenpu_" + "emit_" + suffix


def _read_repo(rel: str) -> str:
    return (cl.REPO_ROOT / rel).read_text(encoding="utf-8")


@contextlib.contextmanager
def _synthetic_tree(files: dict[str, str]):
    _LINT_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(_LINT_TMP_ROOT), prefix="case_") as tmp:
        root = Path(tmp)
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        yield root


class TestPhase6LintRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline = cl.load_baseline(cl.REPO_ROOT)
        cls.repo_result = cl.check_repo(
            cl.REPO_ROOT, baseline=cls.baseline, use_git=None
        )

    def _assert_deterministic(self, findings: list[cl.Violation]) -> None:
        self.assertEqual(
            findings,
            sorted(set(findings), key=lambda v: v.sort_key()),
            "findings must be deterministically sorted and deduplicated",
        )

    def test_00_real_repo_clean_no_new_rule_findings_or_baseline_entries(self):
        result = self.repo_result
        details = "\n".join(
            f"{v.path}:{v.line}: [{v.rule}] {v.message}"
            for v in result.non_baselined[:30]
        )
        self.assertEqual(
            result.non_baselined,
            [],
            f"Found {len(result.non_baselined)} non-baselined violation(s):\n{details}",
        )
        self.assertTrue(result.ok)
        self.assertEqual(len(result.findings), len(result.baselined))
        # P9.S1 baseline: 98 baselined findings (profiling probe source-list entry
        # migrated to driver/sources.mk at P6.S1; the kernel_core_userspace_include
        # npu_queue.c litenpu_internal.h exception removed at P7.S2; both
        # production_test_import adapter/demo exceptions removed at P9.S1), 0
        # non-baselined, no new entries.
        self.assertEqual(len(result.findings), 98)
        summary = result.summary()
        self.assertEqual(summary["baselined"], 98)
        self.assertEqual(summary["non_baselined"], 0)
        for rule in _NEW_PHASE6_RULES:
            self.assertEqual(summary["by_rule"].get(rule, 0), 0, rule)
        self.assertEqual(
            [
                v.to_dict()
                for v in result.findings
                if v.rule in _NEW_PHASE6_RULES
            ],
            [],
        )

        baseline_entries = [
            entry
            for entry in self.baseline.get("exceptions", [])
            if isinstance(entry, dict)
        ]
        self.assertLessEqual(len(baseline_entries), 50)
        baseline_rules = {entry.get("rule") for entry in baseline_entries}
        self.assertTrue(
            baseline_rules.isdisjoint(_NEW_PHASE6_RULES),
            "new Phase 6 lint rules must not have baseline exceptions: "
            f"{sorted(baseline_rules.intersection(_NEW_PHASE6_RULES))}",
        )

        # Every current working source file must be clean under the three new rules.
        emitted_findings: list[cl.Violation] = []
        for rel in cl.list_working_files(cl.REPO_ROOT):
            path = cl.REPO_ROOT / rel
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            emitted_findings.extend(
                cl.scan_descriptor_emitter_reintroduction(rel, text)
            )
            emitted_findings.extend(
                cl.scan_descriptor_bitfield_mirror(rel, text)
            )
            emitted_findings.extend(
                cl.scan_kernel_handwritten_op_branch(rel, text)
            )
        self.assertEqual(
            emitted_findings,
            [],
            "new Phase 6 rules must be clean on the current working tree",
        )

        # The sole compiler emitter no longer carries the stale legacy emitter token;
        # historical docs/build logs are intentionally outside the source scan.
        self.assertNotIn(_emit(), _read_repo("compiler/plan_emitter.py"))

        # Confirm actual production/test source directories have no emitter definitions
        # or call identifiers visible to the scanner.
        for prefix in ("driver/", "demo/", "test/", "compiler/"):
            for rel in cl.list_working_files(cl.REPO_ROOT):
                if not rel.startswith(prefix):
                    continue
                suffix = Path(rel).suffix.lower()
                if suffix not in cl._DESC_EMITTER_SOURCE_SUFFIXES:
                    continue
                text = _read_repo(rel)
                self.assertEqual(
                    cl.scan_descriptor_emitter_reintroduction(rel, text),
                    [],
                    rel,
                )

    def test_01_emitter_reintroduction_positive_negative_and_scope(self):
        gemm = _emit("gemm")
        conv = _emit("conv2d")
        c_probe = (
            f"/* {gemm} in comment is ignored */\n"
            f"const char *s = \"{gemm} string ignored\";\n"
            f"int {gemm}(litenpu_cmd_builder_t *b, const void *p);\n"
            f"static int {conv}(litenpu_cmd_builder_t *b) {{ return 0; }}\n"
            f"void f(litenpu_cmd_builder_t *b) {{ {gemm}(b, 0); }}\n"
        )
        hits = cl.scan_descriptor_emitter_reintroduction(
            "driver/common/probe.c", c_probe
        )
        self.assertTrue(hits)
        self.assertTrue(
            all(v.rule == cl.DESC_EMITTER_RULE for v in hits), hits
        )
        self.assertEqual({v.symbol for v in hits}, {gemm, conv})
        self._assert_deterministic(hits)

        for rel in (
            "driver/include/internal/probe.h",
            "demo/app_common/probe.c",
            "test/c_fixtures/probe.c",
            "compiler/probe.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(cl.is_descriptor_emitter_scan_target(rel))

        py_probe = (
            f"# {gemm} comment ignored\n"
            f"DOC = '{gemm} string ignored'\n"
            f"def {conv}(b):\n"
            f"    return {gemm}(b)\n"
        )
        py_hits = cl.scan_descriptor_emitter_reintroduction(
            "test/test_probe.py", py_probe
        )
        self.assertEqual({v.symbol for v in py_hits}, {conv, gemm})
        self.assertTrue(
            all(v.rule == cl.DESC_EMITTER_RULE for v in py_hits), py_hits
        )
        self._assert_deterministic(py_hits)

        clean_probes = (
            ("driver/common/clean.c", "static int emit_desc(void) { return 0; }\n"),
            (
                "driver/include/internal/clean.h",
                f"/* {gemm} historical comment only */\n",
            ),
            (
                "demo/app_common/clean.py",
                f'"""Historical {gemm} docstring only."""\n',
            ),
        )
        for rel, text in clean_probes:
            with self.subTest(clean_rel=rel):
                self.assertEqual(
                    cl.scan_descriptor_emitter_reintroduction(rel, text), []
                )

        # Sole compiler emitter, docs, and build artifacts are outside the ban.
        for rel in (
            "compiler/plan_emitter.py",
            "doc/history.md",
            "docs/verification_guide.md",
            "build/refactor/P6/history.c",
            "test/stage/negative.c",
        ):
            with self.subTest(exempt_rel=rel):
                self.assertFalse(cl.is_descriptor_emitter_scan_target(rel))
                self.assertEqual(
                    cl.scan_descriptor_emitter_reintroduction(
                        rel, f"int {gemm}(void);\n"
                    ),
                    [],
                )

        pool = _emit("pool2d")
        files = {
            "driver/common/probe.c": f"void f(void) {{ {gemm}(0); }}\n",
            "demo/app_common/probe.py": f"def g():\n    return {conv}(0)\n",
            "test/test_probe.py": f"{pool}(0)\n",
            "compiler/plan_emitter.py": f"# sole emitter mention {gemm}\n",
            "doc/history.md": f"Historical {gemm}\n",
            "build/generated.py": f"{gemm}(0)\n",
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        emit_findings = [
            v for v in result.non_baselined
            if v.rule == cl.DESC_EMITTER_RULE
        ]
        self.assertEqual(
            {v.path for v in emit_findings},
            {
                "driver/common/probe.c",
                "demo/app_common/probe.py",
                "test/test_probe.py",
            },
        )

    def test_02_descriptor_mirror_c_constants_field_bitops_and_packers(self):
        positives = {
            "#define ROGUE_WINDOW_CFG_KH_SHIFT 28u\n":
                "ROGUE_WINDOW_CFG_KH_SHIFT",
            "#define ROGUE_FLAG_OP_MODE_MASK 0x1Fu\n":
                "ROGUE_FLAG_OP_MODE_MASK",
            "#define ROGUE_W15_OPCODE_SHIFT 28u\n":
                "ROGUE_W15_OPCODE_SHIFT",
            "#define ROGUE_HWD_BYTES 64u\n":
                "ROGUE_HWD_BYTES",
            "#define ROGUE_DESC_OPCODE_TILE 0u\n":
                "ROGUE_DESC_OPCODE_TILE",
            "typedef enum { ROGUE_W15_OP_SPACE_ID_SHIFT = 25u } rogue_t;\n":
                "ROGUE_W15_OP_SPACE_ID_SHIFT",
        }
        for source, symbol in positives.items():
            with self.subTest(source=source.strip()):
                hits = cl.scan_descriptor_bitfield_mirror(
                    "driver/common/probe.c", source
                )
                self.assertTrue(hits, source)
                self.assertIn(symbol, {v.symbol for v in hits})
                self.assertTrue(
                    all(v.rule == cl.DESC_MIRROR_RULE for v in hits), hits
                )
                self._assert_deterministic(hits)

        field_probe = (
            "static void bad_pack(litenpu_hw_tile_desc_t *desc, uint32_t kh,\n"
            "                     uint32_t kw)\n"
            "{\n"
            "    desc->window_cfg = ((kh & 0xFu) << 28) | ((kw & 0xFu) << 24);\n"
            "}\n"
            "static void bad_flags(litenpu_hw_tile_desc_t *desc, uint32_t op_mode)\n"
            "{\n"
            "    desc->flags = (op_mode & 0x1Fu) << 3;\n"
            "}\n"
            "static void bad_w15(litenpu_hw_tile_desc_t *desc, uint32_t opcode)\n"
            "{\n"
            "    desc->addr_space_cfg = ((opcode & 0xFu) << 28);\n"
            "}\n"
        )
        field_hits = cl.scan_descriptor_bitfield_mirror(
            "driver/common/probe.c", field_probe
        )
        self.assertTrue(
            {"window_cfg", "flags", "addr_space_cfg"}
            .issubset({v.symbol for v in field_hits}),
            field_hits,
        )
        self.assertTrue(
            all(v.rule == cl.DESC_MIRROR_RULE for v in field_hits), field_hits
        )
        self._assert_deterministic(field_hits)

        packer_probe = (
            "static uint32_t bad_pack_quant_cfg(uint32_t zp, uint32_t cmin)\n"
            "{\n"
            "    return ((zp & 0xFFu) << 0) | ((cmin & 0xFFu) << 8);\n"
            "}\n"
        )
        packer_hits = cl.scan_descriptor_bitfield_mirror(
            "driver/common/probe.c", packer_probe
        )
        self.assertIn("bad_pack_quant_cfg", {v.symbol for v in packer_hits})
        self.assertTrue(
            all(v.rule == cl.DESC_MIRROR_RULE for v in packer_hits),
            packer_hits,
        )

        # Generated-backed alias wrapper and generated helpers stay clean.
        clean_c = (
            "#include \"litenpu_hw_desc_contract_gen.h\"\n"
            "#define LITENPU_FLAG_OP_MODE_SHIFT LP_HWD_FLAGS_OP_MODE_SHIFT\n"
            "#define LITENPU_W15_IRQ_FENCE "
            "(LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_MASK << "
            "LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_SHIFT)\n"
            "static inline uint32_t pack_flags_alias(uint32_t w, uint32_t op_mode)\n"
            "{\n"
            "    return lp_hwd_set_flags_op_mode(w, op_mode);\n"
            "}\n"
            "static inline uint32_t read_kh(const litenpu_hw_tile_desc_t *desc)\n"
            "{\n"
            "    return lp_hwd_get_window_cfg_kh_lo(desc->window_cfg);\n"
            "}\n"
            "/* desc->window_cfg = ((kh & 0xFu) << 28); historical comment */\n"
            "static const char *s = \"desc->flags = (op_mode & 0x1F) << 3;\";\n"
        )
        for rel in (
            "driver/common/clean.c",
            "driver/include/internal/litenpu_hw_regs.h",
        ):
            with self.subTest(clean_rel=rel):
                self.assertEqual(
                    cl.scan_descriptor_bitfield_mirror(rel, clean_c), []
                )

        # Even the alias wrapper cannot regress to literal descriptor constants.
        tampered_wrapper = "#define LITENPU_FLAG_OP_MODE_SHIFT 3u\n"
        wrapper_hits = cl.scan_descriptor_bitfield_mirror(
            "driver/include/internal/litenpu_hw_regs.h", tampered_wrapper
        )
        self.assertIn(
            "LITENPU_FLAG_OP_MODE_SHIFT", {v.symbol for v in wrapper_hits}
        )

        # Real migrated production files (including all five canonical validator
        # owner modules from the shared helper) remain clean.
        validator_rels = tuple(
            src.relative_to(_REPO_ROOT).as_posix()
            for src in _validator_sources()
        )
        for rel in (
            *validator_rels,
            "driver/common/" + "litenpu_plan_loader" + ".c",
            "driver/common/" + "litenpu_runtime" + ".c",
            "driver/common/" + "litenpu_diag_core" + ".c",
            "driver/common/" + "litenpu_scheduler" + ".c",
            "driver/backends/" + "backend_mock" + ".c",
            "driver/backends/" + "mock_tile_exec" + ".c",
            "driver/include/internal/litenpu_hw_regs.h",
        ):
            with self.subTest(real_rel=rel):
                self.assertEqual(
                    cl.scan_descriptor_bitfield_mirror(rel, _read_repo(rel)),
                    [],
                    rel,
                )

    def test_03_descriptor_mirror_python_packers_and_exemptions(self):
        py_probe = (
            "ROGUE_W15_OPCODE_SHIFT = 28\n"
            "ROGUE_WINDOW_CFG_KH_MASK = 0xF\n"
            "class Rogue:\n"
            "    ROGUE_FLAG_OP_MODE_SHIFT = 3\n"
            "def f(kh, kw, zp):\n"
            "    window_cfg = ((kh & 0xF) << 28) | ((kw & 0xF) << 24)\n"
            "    quant_cfg = ((zp & 0xFF) << 8)\n"
            "    d = {\"pad_zp_cfg\": (zp & 0xFF) << 24}\n"
            "    return make_desc(tile_coord=((kh & 0xFFFF) << 16)), window_cfg, quant_cfg, d\n"
            "def pack_window_cfg_bad(kh, kw):\n"
            "    return ((kh & 0xF) << 28) | ((kw & 0xF) << 24)\n"
            "def encode_w15(opcode, op_space_id):\n"
            "    return ((opcode & 0xF) << 28) | ((op_space_id & 0x7) << 25)\n"
        )
        hits = cl.scan_descriptor_bitfield_mirror(
            "compiler/probe.py", py_probe
        )
        symbols = {v.symbol for v in hits}
        self.assertTrue(
            {
                "ROGUE_W15_OPCODE_SHIFT",
                "ROGUE_WINDOW_CFG_KH_MASK",
                "ROGUE_FLAG_OP_MODE_SHIFT",
                "window_cfg",
                "quant_cfg",
                "pad_zp_cfg",
                "tile_coord",
                "pack_window_cfg_bad",
                "encode_w15",
            }.issubset(symbols),
            sorted(symbols),
        )
        self.assertTrue(
            all(v.rule == cl.DESC_MIRROR_RULE for v in hits), hits
        )
        self._assert_deterministic(hits)

        clean_py = (
            "from litenpu.compiler import _hw_desc_contract_gen as hwd\n"
            "W15_IN_SPACE_SHIFT = _HW_DESC_GEN.HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT\n"
            "ROGUE_FLAG_OP_MODE_SHIFT = hwd.HWD_FLAGS_OP_MODE_SHIFT\n"
            "def pack_window_cfg_alias(kh, kw):\n"
            "    return hwd.pack_field_word(\"window_cfg\", {\n"
            "        \"kh_lo\": int(kh) & hwd.HWD_WINDOW_CFG_KH_LO_MASK,\n"
            "        \"kw_lo\": int(kw) & hwd.HWD_WINDOW_CFG_KW_LO_MASK,\n"
            "    })\n"
            "def consume(desc):\n"
            "    return desc.window_cfg, desc.quant_cfg, desc.flags\n"
            "class Record:\n"
            "    quant_cfg: int = 0\n"
            "    window_cfg: int = 0\n"
            "    def pack(self):\n"
            "        return self.quant_cfg\n"
            "# window_cfg = ((kh & 0xF) << 28) historical comment\n"
            "DOC = 'window_cfg = ((kh & 0xF) << 28)'\n"
        )
        for rel in ("compiler/probe.py", "common.py", "compiler/plan_emitter.py"):
            with self.subTest(clean_rel=rel):
                text = clean_py if rel == "compiler/probe.py" else _read_repo(rel)
                self.assertEqual(
                    cl.scan_descriptor_bitfield_mirror(rel, text), [], rel
                )

        # Oracle, generated contracts, generator tool, frozen public ABI/bootrom,
        # and the legacy bare-metal demo fixture are explicitly exempt.
        exempt_rels = (
            "compiler/emulator.py",
            "compiler/_hw_desc_contract_gen.py",
            "compiler/_plan_contract_gen.py",
            "compiler/_op_registry_gen.py",
            "compiler/_contract_gen.py",
            "driver/include/internal/litenpu_hw_desc_contract_gen.h",
            "driver/include/internal/litenpu_plan_contract_gen.h",
            "driver/include/internal/litenpu_op_registry_gen.h",
            "driver/include/internal/litenpu_capability_gen.h",
            "driver/kernel/include/uapi/litenpu_contract_gen.h",
            "tools/gen_contracts.py",
            "software/include/litenpu_abi.h",
            "software/include/litenpu_hal.h",
            "software/pcie_boot_rom/main.c",
            "demo/baremetal/fpga_img_batch_feeder.py",
        )
        for rel in exempt_rels:
            with self.subTest(exempt_rel=rel):
                self.assertFalse(
                    cl.is_descriptor_bitfield_mirror_scan_target(rel)
                )
                self.assertEqual(
                    cl.scan_descriptor_bitfield_mirror(
                        rel,
                        "ROGUE_W15_OPCODE_SHIFT = 28\n"
                        "desc->window_cfg = ((kh & 0xF) << 28);\n",
                    ),
                    [],
                )
        self.assertEqual(
            cl.scan_descriptor_bitfield_mirror(
                "compiler/emulator.py", _read_repo("compiler/emulator.py")
            ),
            [],
        )
        self.assertEqual(
            cl.scan_descriptor_bitfield_mirror(
                "driver/backends/mock_tile_exec.c",
                _read_repo("driver/backends/mock_tile_exec.c"),
            ),
            [],
        )

    def test_04_kernel_op_branch_guard_and_empty_exemption_policy(self):
        self.assertEqual(cl._KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS, frozenset())
        real_graph_src = _read_repo("driver/kernel/core/npu_graph.c")
        self.assertEqual(
            cl.scan_kernel_handwritten_op_branch(
                "driver/kernel/core/npu_graph.c",
                real_graph_src,
            ),
            [],
        )
        # The real table-driven validator consumes the generated evaluator rather than
        # hand-written op/field logic.
        self.assertIn("lp_hwd_eval_desc_ex", real_graph_src)
        self.assertIn("LP_HWD_EVAL_FLAG_CHECK_CONFIG", real_graph_src)
        self.assertNotIn("npu_align_span", real_graph_src)
        self.assertNotIn("npu_account_ptr", real_graph_src)
        for rel in (
            "driver/kernel/core/npu_graph.c",
            "driver/kernel/core/npu_new_ops.c",
            "driver/kernel/bus/npu_pci.c",
        ):
            self.assertTrue(cl.is_kernel_handwritten_op_branch_scan_target(rel))
        self.assertFalse(
            cl.is_kernel_handwritten_op_branch_scan_target("driver/common/probe.c")
        )

        positive_cases = {
            "driver/kernel/core/npu_const.c": (
                "#define NPU_W15_OPCODE_SHIFT 28u\n",
                "NPU_W15_OPCODE_SHIFT",
            ),
            "driver/kernel/core/npu_enum.c": (
                "typedef enum { NPU_DESC_OPCODE_TILE = 0x0 } npu_ops_t;\n",
                "NPU_DESC_OPCODE_TILE",
            ),
            "driver/kernel/core/npu_op_if.c": (
                "static int npu_gemm_validate_desc(const litenpu_hw_tile_desc_t *d,\n"
                "                                  u32 op_mode)\n"
                "{\n"
                "    if (op_mode == LITENPU_HW_OP_GEMM)\n"
                "        return 0;\n"
                "    return -EINVAL;\n"
                "}\n",
                "npu_gemm_validate_desc",
            ),
            "driver/kernel/core/npu_op_switch.c": (
                "static int npu_check(const litenpu_hw_tile_desc_t *d, u32 op_mode)\n"
                "{\n"
                "    switch (op_mode) {\n"
                "    case LITENPU_HW_OP_GEMM:\n"
                "    case LITENPU_HW_OP_DMA_2D_OP:\n"
                "        return 0;\n"
                "    default:\n"
                "        return -EINVAL;\n"
                "    }\n"
                "}\n",
                "npu_check",
            ),
            "driver/kernel/core/npu_span.c": (
                "static u64 npu_gemm_span(u64 rows, u64 stride)\n"
                "{\n"
                "    return rows * stride;\n"
                "}\n",
                "npu_gemm_span",
            ),
            "driver/kernel/core/npu_field.c": (
                "static void npu_bad_pack(litenpu_hw_tile_desc_t *d, u32 kh)\n"
                "{\n"
                "    d->window_cfg = ((kh & 0xFu) << 28);\n"
                "}\n",
                "window_cfg",
            ),
            "driver/kernel/core/npu_packer.c": (
                "static uint32_t npu_pack_quant_cfg_bad(uint32_t zp)\n"
                "{\n"
                "    return ((zp & 0xFFu) << 8);\n"
                "}\n",
                "npu_pack_quant_cfg_bad",
            ),
        }
        for rel, (source, expected_symbol) in positive_cases.items():
            with self.subTest(rel=rel):
                hits = cl.scan_kernel_handwritten_op_branch(rel, source)
                self.assertTrue(hits, source)
                self.assertIn(expected_symbol, {v.symbol for v in hits})
                self.assertTrue(
                    all(v.rule == cl.KERNEL_OP_BRANCH_RULE for v in hits), hits
                )
                self._assert_deterministic(hits)

        # New handwritten field composition inside npu_graph.c is caught.
        new_fn_hits = cl.scan_kernel_handwritten_op_branch(
            "driver/kernel/core/npu_graph.c",
            "static void npu_new_bad_fn(litenpu_hw_tile_desc_t *d, u32 kh)\n"
            "{\n"
            "    d->window_cfg = ((kh & 0xFu) << 28);\n"
            "}\n",
        )
        self.assertIn("window_cfg", {v.symbol for v in new_fn_hits})

        # The former legacy validator shape is no longer exempt in npu_graph.c:
        # manual field bitops and the op-mode switch are both rejected.
        legacy_shape = (
            "static int npu_validate_and_account_desc(\n"
            "    const litenpu_hw_tile_desc_t *d, u32 op_mode)\n"
            "{\n"
            "    u32 kh = (d->window_cfg >> 28) & 0xFu;\n"
            "    switch (op_mode) {\n"
            "    case LITENPU_HW_OP_GEMM:\n"
            "        return (int)kh;\n"
            "    default:\n"
            "        return -EINVAL;\n"
            "    }\n"
            "}\n"
        )
        legacy_hits = cl.scan_kernel_handwritten_op_branch(
            "driver/kernel/core/npu_graph.c", legacy_shape
        )
        self.assertIn("window_cfg", {v.symbol for v in legacy_hits})
        self.assertIn(
            "npu_validate_and_account_desc", {v.symbol for v in legacy_hits}
        )
        self._assert_deterministic(legacy_hits)

        # A generic table-driven wrapper calling the generated evaluator stays clean
        # for the same npu_graph.c path/function name.
        clean_wrapper = (
            "static int npu_validate_and_account_desc(\n"
            "    const struct npu_dev *nd, const litenpu_hw_tile_desc_t *d,\n"
            "    u32 *feats_out)\n"
            "{\n"
            "    uint32_t words[LP_HWD_FIELD_COUNT];\n"
            "    lp_hwd_eval_inputs_t in;\n"
            "    lp_hwd_eval_result_t res;\n"
            "    int rc;\n"
            "    memcpy(words, d, sizeof(words));\n"
            "    if (lp_hwd_get_addr_space_cfg_opcode(words[LP_HWD_FIELD_ADDR_SPACE_CFG_WORD]) !=\n"
            "        (uint32_t)LP_HWD_DESC_OPCODE_TILE)\n"
            "        return -EINVAL;\n"
            "    memset(&in, 0, sizeof(in));\n"
            "    in.dma_bytes = nd->dma_bytes;\n"
            "    rc = lp_hwd_eval_desc_ex(words, &in, &res, LP_HWD_EVAL_FLAG_CHECK_CONFIG);\n"
            "    if (rc != LP_HWD_RULE_OK)\n"
            "        return -EINVAL;\n"
            "    *feats_out |= res.required_features;\n"
            "    return 0;\n"
            "}\n"
        )
        self.assertEqual(
            cl.scan_kernel_handwritten_op_branch(
                "driver/kernel/core/npu_graph.c", clean_wrapper
            ),
            [],
        )

        clean_kernel_probes = {
            "driver/kernel/core/npu_clean.c": (
                "static int npu_decode_ok(const litenpu_hw_tile_desc_t *d,\n"
                "                         u32 opcode)\n"
                "{\n"
                "    if (opcode != LP_HWD_DESC_OPCODE_TILE)\n"
                "        return -EINVAL;\n"
                "    return (int)lp_hwd_get_window_cfg_kh_lo(d->window_cfg);\n"
                "}\n"
                "#define NPU_BUFFER_FLAG_MASK (1u << 0)\n"
            ),
            "driver/kernel/bus/npu_pci.c": (
                "static u32 npu_pci_dma_align_bounds(u32 v, u32 beat)\n"
                "{\n"
                "    return (v + (beat - 1u)) & ~(beat - 1u);\n"
                "}\n"
            ),
        }
        for rel, source in clean_kernel_probes.items():
            with self.subTest(clean_rel=rel):
                self.assertEqual(
                    cl.scan_kernel_handwritten_op_branch(rel, source), [], rel
                )

    def test_05_synthetic_repo_new_rules_are_non_baselined(self):
        probe_emit_c = "driver/common/" + "probe_emit" + ".c"
        probe_mirror_c = "driver/common/" + "probe_mirror" + ".c"
        probe_kernel_c = "driver/kernel/core/" + "npu_new_probe" + ".c"
        gemm = _emit("gemm")
        conv = _emit("conv2d")
        pool = _emit("pool2d")
        files = {
            probe_emit_c: (
                f"void f(void) {{ {gemm}(0); }}\n"
            ),
            "demo/app_common/probe_emit.py": (
                f"def g():\n"
                f"    return {conv}(0)\n"
            ),
            "test/test_probe_emit.py": f"{pool}(0)\n",
            probe_mirror_c: (
                "#define ROGUE_WINDOW_CFG_KH_SHIFT 28u\n"
                "static void bad(litenpu_hw_tile_desc_t *desc, u32 kh)\n"
                "{\n"
                "    desc->window_cfg = ((kh & 0xFu) << 28);\n"
                "}\n"
            ),
            "compiler/probe_mirror.py": (
                "ROGUE_W15_OPCODE_SHIFT = 28\n"
                "def pack_window_cfg_bad(kh):\n"
                "    return ((kh & 0xF) << 28)\n"
            ),
            probe_kernel_c: (
                "static int npu_gemm_span_bad(u32 op_mode)\n"
                "{\n"
                "    switch (op_mode) {\n"
                "    case LITENPU_HW_OP_GEMM:\n"
                "        return 0;\n"
                "    default:\n"
                "        return -1;\n"
                "    }\n"
                "}\n"
            ),
            "driver/common/clean.c": (
                "static inline uint32_t ok(const litenpu_hw_tile_desc_t *d)\n"
                "{\n"
                "    return lp_hwd_get_window_cfg_kh_lo(d->window_cfg);\n"
                "}\n"
            ),
            "compiler/plan_emitter.py": f"# sole emitter; {gemm} historical\n",
            "doc/history.md": f"Historical {gemm}\n",
            "build/generated.c": f"void f(void) {{ {gemm}(0); }}\n",
        }
        with _synthetic_tree(files) as root:
            result = cl.check_repo(
                root, baseline=self.baseline, use_git=False
            )
        new_findings = [
            v for v in result.findings if v.rule in _NEW_PHASE6_RULES
        ]
        self.assertTrue(new_findings)
        self.assertEqual(
            {v.path for v in new_findings},
            {
                probe_emit_c,
                "demo/app_common/probe_emit.py",
                "test/test_probe_emit.py",
                probe_mirror_c,
                "compiler/probe_mirror.py",
                probe_kernel_c,
            },
        )
        self.assertEqual(
            {v.rule for v in new_findings}, set(_NEW_PHASE6_RULES)
        )
        self.assertFalse(
            [v for v in result.baselined if v.rule in _NEW_PHASE6_RULES]
        )
        for v in new_findings:
            self.assertIn(v, result.non_baselined)

    def test_06_malformed_inputs_duplicates_and_determinism(self):
        for rel, text in (
            ("driver/common/probe.c", ""),
            ("compiler/probe.py", ""),
            ("compiler/probe.py", "def broken(:\n"),
            ("driver/kernel/core/npu_probe.c", ""),
        ):
            with self.subTest(malformed=rel):
                self.assertEqual(
                    cl.scan_descriptor_emitter_reintroduction(rel, text), []
                )
                self.assertEqual(
                    cl.scan_descriptor_bitfield_mirror(rel, text), []
                )
                self.assertEqual(
                    cl.scan_kernel_handwritten_op_branch(rel, text), []
                )

        gemm = _emit("gemm")
        dup_emit = cl.scan_descriptor_emitter_reintroduction(
            "driver/common/probe.c",
            f"int {gemm}(void);\n"
            f"void f(void) {{ {gemm}(0); {gemm}(0); }}\n",
        )
        self.assertEqual(len([v for v in dup_emit if v.line == 2]), 1, dup_emit)
        self._assert_deterministic(dup_emit)

        dup_mirror = cl.scan_descriptor_bitfield_mirror(
            "driver/common/probe.c",
            "#define ROGUE_W15_OPCODE_SHIFT 28u\n"
            "#define ROGUE_W15_OPCODE_SHIFT 28u\n",
        )
        self.assertEqual(len(dup_mirror), 2, dup_mirror)
        self._assert_deterministic(dup_mirror)

        files = {
            "driver/common/probe.c": (
                "#define ROGUE_W15_OPCODE_SHIFT 28u\n"
                f"void f(void) {{ {gemm}(0); }}\n"
            ),
            "driver/kernel/core/npu_new.c": (
                "static int npu_gemm_span_bad(u32 op_mode)\n"
                "{\n"
                "    return op_mode == LITENPU_HW_OP_GEMM ? 0 : -1;\n"
                "}\n"
            ),
            "compiler/plan_schema.py": "def broken(:\n",
            "doc/empty.md": "",
        }
        with _synthetic_tree(files) as root:
            first = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
            second = cl.check_repo(
                root, baseline={"exceptions": []}, use_git=False
            )
        self.assertEqual(
            [v.to_dict() for v in first.findings],
            [v.to_dict() for v in second.findings],
        )
        self.assertEqual(
            first.findings,
            sorted(set(first.findings), key=lambda v: v.sort_key()),
        )
        self.assertTrue(
            set(_NEW_PHASE6_RULES).issubset({v.rule for v in first.findings}),
            first.findings,
        )
        self.assertIn(
            cl.RULE_PYTHON_SYNTAX_ERROR, {v.rule for v in first.findings}
        )


if __name__ == "__main__":
    unittest.main()
