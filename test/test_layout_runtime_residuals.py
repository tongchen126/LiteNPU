#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Static runtime layout-residual consolidation guards (Phase 5 B-05 residual).

Ensures all non-legacy runtime layout/stride/tail/weight/tile/group geometry
derivation lives in approved pure layout modules (`litenpu_layout*.c`) or is
delegated to those primitives; module headers stay declaration-only. Legacy
command-builder emitters (`litenpu_cmd_builder*.c`) are Phase 6 removal scope
and intentionally excluded.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import check_layers as cl  # noqa: E402


def _strip_c_source(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"//[^\n]*", " ", src)
    src = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)
    src = re.sub(r"'(?:\\.|[^'\\])*'", "''", src)
    return src


def _c_function_body(src: str, name: str) -> str:
    match = re.search(r"\b" + re.escape(name) + r"\s*\([^;{]*\)\s*\{", src)
    if match is None:
        raise AssertionError(f"function {name!r} definition not found")
    start = match.end() - 1
    depth = 0
    for idx in range(start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[match.start():idx + 1]
    raise AssertionError(f"unterminated function {name!r}")


_REQUIRED_HELPERS = {
        "driver/common/litenpu_runner.c": (
            "lp_layout_io_logical_channels",
            "lp_layout_io_logical_rows",
            "lp_layout_io_storage_bytes",
        ),
        "driver/common/litenpu_runner_rows.c": (
            "lp_layout_desc_row_view",
            "lp_layout_prepack_rows_u8",
            "lp_layout_rows_span_bytes",
            "lp_layout_copy_rows_pad",
            "lp_layout_copy_rows_compact",
        ),
        "driver/common/litenpu_liveness.c": (
            "lp_layout_row_geom_from_desc",
        ),
        "driver/common/litenpu_cpu_fallback.c": (
            "lp_layout_matrix_read_byte",
            "lp_layout_matrix_write_group_byte",
            "lp_layout_matrix_finish_row",
            "lp_layout_packed_weight_locate",
            "lp_layout_packed_weight_tile_ok",
            "lp_layout_packed_weight_group_ok",
            "lp_layout_w4_is_double_k",
            "lp_layout_weight_block_offset",
            "lp_layout_conv_group_k_step",
            "lp_layout_conv_group_weight_base",
            "lp_layout_conv_tap_k_index",
            "lp_layout_group_channels",
            "lp_layout_group_channel_index",
        ),
        "driver/common/litenpu_cpu_fallback_ops.c": (
            "lp_layout_matrix_read_byte",
            "lp_layout_matrix_write_group_byte",
            "lp_layout_matrix_finish_row",
            "lp_layout_group_channels",
            "lp_layout_conv_weight_k_total",
            "lp_layout_wrow_init",
            "lp_layout_wrow_locate",
            "lp_layout_group_channel_index",
            "lp_layout_conv_tap_k_index",
        ),
        "driver/common/litenpu_cpu_step.c": (
            "lp_layout_direct_prepare",
            "lp_layout_hw_geometry_extract",
            "lp_layout_group_layout",
            "lp_layout_group_channels",
            "lp_layout_epi_plan",
            "lp_layout_epi_bytes",
            "lp_layout_row_has_tail",
            "lp_layout_wrow_init",
            "lp_layout_wrow_total_bytes",
            "lp_layout_conv_weight_k_total",
            "lp_layout_packed_weight_group_ok",
            "lp_layout_rows_span_bytes",
            "lp_layout_where_row_span",
            "lp_layout_row_logical_bytes",
        ),
        "driver/common/litenpu_cpu_step_helpers.c": (
            "lp_layout_rows_span_elems",
            "lp_layout_row_stride_bytes",
            "lp_layout_align_up_u32",
            "lp_layout_slice_copy_bytes",
            "lp_layout_reshape_copy_2d",
            "lp_layout_convert_rows_2d",
        ),
    }

class TestLayoutRuntimeResiduals(unittest.TestCase):
    """Strict C source/header guards for the approved layout ownership boundary."""

    def _read(self, rel: str) -> str:
        return (_REPO_ROOT / rel).read_text(encoding="utf-8")

    def test_00_approved_layout_ownership_and_declaration_only_headers(self) -> None:
        self.assertIn(
            cl.PHASE3A_LAYOUT_RUNTIME_C_REL,
            cl.PHASE3A_LAYOUT_PRIMITIVE_C_RELS,
        )
        self.assertIn(
            cl.PHASE3A_LAYOUT_RUNTIME_C_REL,
            cl.PHASE3A_LAYOUT_C_MODULES,
        )
        layout_c = cl.PHASE3A_LAYOUT_C_REL
        layout_f32 = cl.PHASE3A_LAYOUT_F32_C_REL
        layout_runtime = cl.PHASE3A_LAYOUT_RUNTIME_C_REL
        helper_c = cl.PHASE3A_LAYOUT_HELPER_C_REL
        for rel in (layout_c, layout_f32, layout_runtime, helper_c):
            self.assertEqual(
                cl.scan_layout_primitive_ownership(rel, self._read(rel)),
                [],
                f"{rel} must satisfy strict layout primitive ownership",
            )
        for rel in sorted(cl.PHASE3A_LAYOUT_HEADER_RELS):
            self.assertEqual(
                cl.scan_layout_primitive_ownership(rel, self._read(rel)),
                [],
                f"{rel} must remain declaration-only",
            )
        # Unapproved layout-looking files are rejected even without lp_layout_* symbols.
        rogue_c = cl.scan_layout_primitive_ownership(
            "driver/common/litenpu_layout_rogue.c", "static int helper(void);\n"
        )
        self.assertTrue(rogue_c)
        self.assertEqual(
            rogue_c[0].rule, cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP
        )
        rogue_h = cl.scan_layout_primitive_ownership(
            "driver/include/internal/litenpu_layout_rogue.h",
            "int helper(void);\n",
        )
        self.assertTrue(rogue_h)
        self.assertTrue(
            all(v.rule == cl.RULE_LAYOUT_PRIMITIVE_OWNERSHIP for v in rogue_h)
        )
        # Runtime module headers carry declarations/types only, never function bodies.
        for rel in (
            "driver/include/internal/litenpu_layout.h",
            "driver/include/internal/litenpu_layout_view.h",
            "driver/include/internal/litenpu_runner.h",
            "driver/include/internal/litenpu_runner_internal.h",
            "driver/include/internal/litenpu_liveness.h",
            "driver/include/internal/litenpu_cpu_fallback_ops.h",
            "driver/include/internal/litenpu_cpu_step.h",
            "driver/include/internal/litenpu_cpu_step_helpers.h",
        ):
            stripped = _strip_c_source(self._read(rel))
            self.assertNotIn(
                "static inline", stripped,
                f"{rel} must not contain inline layout/logic bodies",
            )
            body = re.search(
                r"\b[A-Za-z_][A-Za-z0-9_]*\s*\([^;{}]*\)\s*\{", stripped
            )
            self.assertIsNone(body, f"{rel} must be declaration-only (found body {body and body.group(0)!r})")

    def test_01_no_removed_hand_layout_patterns_in_runtime_sources(self) -> None:
        targets = sorted(_REQUIRED_HELPERS)
        forbidden_idents = (
            "cs_direct_row_pitch",
            "cf_w4_is_double_k",
            "cf_read_packed_w4_elem",
            "cf_resolve_caps",
            "cf_gemm_ntile_bytes",
            "cf_align_up_u32",
            "cf_fill_strided_out_tail",
            "cf_strided_out_tail_byte",
            "cf_read_tile_blocked_elem",
            "cf_write_tile_blocked_elem",
            "cf_where_elem_offset",
            "ltr_desc_row_geometry",
            "ltr_info_row_geometry",
            "ltr_row_candidate_better",
            "ltr_row_layout_priority",
            "LITENPU_RUNNER_ROW_PRIO",
        )
        forbidden_patterns = (
            # Runner IO/prepack/view hand geometry and row-copy loops
            r"\bvoid\s+litenpu_drv_prepack_rows_u8\s*\([^;]*\)\s*\{[^}]*\bfor\s*\(",
            r"\(\s*view\.count\s*\+\s*1ULL\s*\)\s*>>\s*1",
            r"\bview\.row_stride_bytes\b",
            r"\bview\.byte_strides\b",
            r"\bview\.row_padding_logical_bytes\b",
            r"\blitenpu_io_logical_channels\s*\([^)]*\)\s*\{[^}]*shape\s*\[",
            r"\blitenpu_io_logical_rows\s*\([^)]*\)\s*\{[^}]*\b%\s*\(",
            # Liveness row-layout hand derivation
            r"\brow_bytes\s*=\s*val\s*>>",
            r"\brow_bytes\s*=\s*cols\s*\*",
            r"\blv_dtype_packed4\b",
            r"\blv_dtype_bytes\b",
            r"LITENPU_LIVENESS_PACKED4_",
            # CPU fallback/step packed-weight, tile/group, span arithmetic
            r"\bktile_b\b",
            r"\bkt_per_grp\b",
            r"\bgrp_stride\b",
            r"\bhdr_b\s*=",
            r"\boc_stride\s*=",
            r"\bnib_bytes\s*=",
            r"\bc_k_step\s*=",
            r"\bw_oc\s*\[",
            r"\bcf_read_packed_w4_elem\b",
            r"\(\s*\(\s*\(\s*\(\s*size_t\s*\)\s*ks\s*\*\s*tn\s*\)",
            r"\b(?:gpadded|n_padded|k_padded|m_padded)\s*=\s*"
            r"(?:lp_layout_align_up_u32|groups\s*\*)",
            r"\(total_hw\s*-\s*1u\)",
            r"\(vocab\s*-\s*1u\)",
            r"\btable_bytes\s*=\s*\(uint64_t\)",
            r"\bepi_idx_max\s*=",
            r"\bn_rec_cnt\s*=\s*\(rec->n_padded",
            r"\bepi_recs\s*=\s*per_ch",
            r"\bepi_rec_off\s*=",
            r"\bout_layout\.row_stride_bytes\s*>",
            r"op->caps->(?:tile_m|tile_n|tile_k|simd_k|lanes_n|dma_bytes)"
            r"\s*[*/%+\-]",
            r"\brow_stride\s*==\s*0",
        )
        for rel in targets:
            stripped = _strip_c_source(self._read(rel))
            for ident in forbidden_idents:
                self.assertNotIn(
                    ident, stripped,
                    f"{rel} must not reintroduce removed hand-layout helper {ident}",
                )
            for pat in forbidden_patterns:
                self.assertIsNone(
                    re.search(pat, stripped),
                    f"{rel} contains forbidden hand layout/stride/tile/group pattern {pat}",
                )

    def test_02_required_approved_layout_helper_calls(self) -> None:
        for rel, helpers in _REQUIRED_HELPERS.items():
            stripped = _strip_c_source(self._read(rel))
            for helper in helpers:
                self.assertIn(helper, stripped, f"{rel} must delegate to {helper}")
        runtime = _strip_c_source(self._read(cl.PHASE3A_LAYOUT_RUNTIME_C_REL))
        for prim in (
            "lp_layout_row_logical_bytes",
            "lp_layout_row_stride_bytes",
            "lp_layout_rows_span_elems",
            "lp_layout_row_has_tail",
            "lp_layout_packed4_row_bytes",
            "lp_layout_where_row_span",
            "lp_layout_row_geom_from_desc",
            "lp_layout_desc_row_view",
            "lp_layout_io_logical_channels",
            "lp_layout_io_logical_rows",
            "lp_layout_io_storage_bytes",
            "lp_layout_prepack_rows_u8",
            "lp_layout_compact_rows_inplace",
            "lp_layout_epi_plan",
            "lp_layout_epi_bytes",
            "lp_layout_weight_block_offset",
            "lp_layout_group_channels",
            "lp_layout_group_extent",
            "lp_layout_group_layout",
            "lp_layout_group_channel_index",
            "lp_layout_conv_weight_k_total",
            "lp_layout_conv_group_k_step",
            "lp_layout_conv_tap_k_index",
            "lp_layout_conv_group_weight_base",
            "lp_layout_packed_weight_tile_ok",
            "lp_layout_packed_weight_group_ok",
            "lp_layout_w4_is_double_k",
            "lp_layout_packed_weight_locate",
            "lp_layout_wrow_init",
            "lp_layout_wrow_locate",
            "lp_layout_wrow_total_bytes",
            "lp_layout_hw_geometry_extract",
            "lp_layout_direct_prepare",
        ):
            self.assertIn(f"{prim}(", runtime, f"layout runtime missing primitive {prim}")

    def test_03_legacy_direct_prepare_and_prepack_wrappers_delegate_only(self) -> None:
        step_src = self._read("driver/common/litenpu_cpu_step.c")
        body = _strip_c_source(
            _c_function_body(step_src, "litenpu_cpu_exec_prepare_layout")
        )
        self.assertIn("lp_layout_direct_prepare", body)
        for bad in (
            "lp_layout_matrix_init",
            "lp_layout_align_up_u32",
            "lp_layout_tile_count",
            "row_pitch",
            "%",
        ):
            self.assertNotIn(bad, body)
        self.assertIsNone(
            re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*/\s*[A-Za-z0-9_(]", body)
        )
        rows_src = self._read("driver/common/litenpu_runner_rows.c")
        prep = _strip_c_source(
            _c_function_body(rows_src, "litenpu_drv_prepack_rows_u8")
        )
        self.assertIn("lp_layout_prepack_rows_u8", prep)
        self.assertIsNone(re.search(r"\bfor\s*\(", prep))
        self.assertIsNone(re.search(r"\bdst\s*\[|\bsrc\s*\[", prep))
        self.assertNotIn("row_stride <", prep)
        liveness_src = self._read("driver/common/litenpu_liveness.c")
        lv_body = _strip_c_source(
            _c_function_body(liveness_src, "lv_validate_row_layout")
        )
        self.assertIn("lp_layout_row_geom_from_desc", lv_body)
        for bad in (">>", "%", "/", "lv_dtype_", "LITENPU_LIVENESS_PACKED4"):
            self.assertNotIn(bad, lv_body)
        liveness_h = _strip_c_source(
            self._read("driver/include/internal/litenpu_liveness.h")
        )
        self.assertNotIn("LITENPU_LIVENESS_PACKED4", liveness_h)


if __name__ == "__main__":
    unittest.main()
