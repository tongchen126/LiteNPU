#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P7-W0B runtime loader validation-context (Option A) tests.

Covers the explicit internal ``lp_plan_validation_context_t`` API:

  * production path ``lp_pkg_load_and_validate_ctx`` / ``lp_plan_validate_v6_package_ctx``
    validates every template descriptor with the generated full-config evaluator
    using device geometry, effective available features, dtype mask, and on-chip
    capacity;
  * deterministic error mapping: missing descriptor feature ->
    ``HW_CAPS_MISMATCH``, on-chip capacity -> ``ARENA_TOO_SMALL``, other
    descriptor/config/span/dtype failures -> ``BAD_PACKAGE``;
  * structured diagnostics report the offending template section/tile/owner step;
  * valid compiler packages pass both the structural-only context path
    (``LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`` clear) and the full context
    API (with/without ONCHIP layouts).
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    compute_crc32,
    get_build_dir,
)
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from test.harness.validator_sources import _validator_sources  # noqa: E402
from test.test_plan_loader import _build_qdq_gemm_onnx  # noqa: E402

_WORK = Path(get_build_dir("refactor", "P7", "W0_B", "test_loader_validation_context"))
_INCLUDE_DIR = _REPO_ROOT / "driver" / "include" / "internal"
_SOURCES = (
    ("litenpu_plan_loader", _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"),
    *((src.stem, src) for src in _validator_sources()),
    ("litenpu_reloc_binding", _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
)

_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_plan.h"
#include "litenpu_plan_loader.h"

typedef struct {
    uint32_t pkg_len;
    uint32_t mode;
    uint32_t geom_present;
    uint32_t available_features;
    uint32_t dtype_mask;
    uint32_t flags;
    uint64_t onchip_bytes;
    uint64_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
} probe_header_t;

static uint32_t probe_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t probe_rd64(const uint8_t *p)
{
    return (uint64_t)probe_rd32(p) |
           ((uint64_t)probe_rd32(p + 4) << 32);
}

static int probe_read_exact(void *dst, size_t len)
{
    if (len == 0u) {
        return 1;
    }
    return fread(dst, 1u, len, stdin) == len;
}

int main(void)
{
    uint8_t hdr[48];
    probe_header_t h;
    uint8_t *pkg;
    lp_hw_geometry_t geom;
    lp_plan_validation_context_t ctx;
    lp_loaded_package_t loaded;
    lp_load_diag_t diag;
    int rc;

    if (!probe_read_exact(hdr, sizeof(hdr))) {
        return 2;
    }
    h.pkg_len = probe_rd32(hdr + 0);
    h.mode = probe_rd32(hdr + 4);
    h.geom_present = probe_rd32(hdr + 8);
    h.available_features = probe_rd32(hdr + 12);
    h.dtype_mask = probe_rd32(hdr + 16);
    h.flags = probe_rd32(hdr + 20);
    h.onchip_bytes = probe_rd64(hdr + 24);
    h.reserved0 = probe_rd64(hdr + 32);
    h.reserved1 = probe_rd32(hdr + 40);
    h.reserved2 = probe_rd32(hdr + 44);
    (void)h.reserved0;
    (void)h.reserved1;
    (void)h.reserved2;
    if (h.pkg_len == 0u || h.pkg_len > (80u * 1024u * 1024u) ||
        h.mode > 2u || h.geom_present > 1u) {
        return 2;
    }
    pkg = (uint8_t *)malloc((size_t)h.pkg_len);
    if (pkg == NULL || !probe_read_exact(pkg, (size_t)h.pkg_len)) {
        return 2;
    }
    memset(&loaded, 0, sizeof(loaded));
    memset(&diag, 0, sizeof(diag));
    memset(&ctx, 0, sizeof(ctx));
    memset(&geom, 0, sizeof(geom));
    if (h.geom_present != 0u) {
        uint8_t gbuf[LP_HW_GEOMETRY_BYTES];
        if (!probe_read_exact(gbuf, sizeof(gbuf))) {
            return 2;
        }
        if (lp_load_unpack_geometry(gbuf, &geom) != LITENPU_OK) {
            return 2;
        }
    }
    ctx.hw_geometry = geom;
    ctx.available_features = h.available_features;
    ctx.dtype_mask = h.dtype_mask;
    ctx.onchip_bytes = h.onchip_bytes;
    ctx.flags = h.flags;
    if (h.mode == 0u) {
        /* Structural-only context path: CHECK_DESC_CONFIG clear. */
        if (h.geom_present == 0u) {
            ctx.flags |= LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH;
        }
        rc = lp_pkg_load_and_validate_ctx(
            pkg, h.pkg_len, &ctx, &loaded, &diag);
    } else if (h.mode == 1u) {
        rc = lp_pkg_load_and_validate_ctx(
            pkg, h.pkg_len, &ctx, &loaded, &diag);
    } else {
        rc = lp_plan_validate_v6_package_ctx(pkg, h.pkg_len, &ctx);
        diag.code = rc;
    }
    printf("rc=%d\n", rc);
    printf("diag_code=%d\n", diag.code);
    printf("diag_section=%u\n", (unsigned)diag.section_id);
    printf("diag_step=%u\n", (unsigned)diag.step_index);
    printf("diag_tile=%u\n", (unsigned)diag.tile_index);
    printf("diag_field=%u\n", (unsigned)diag.field_offset);
    printf("diag_expected=%llu\n", (unsigned long long)diag.expected);
    printf("diag_actual=%llu\n", (unsigned long long)diag.actual);
    printf("loaded_bytes=%u\n", loaded.pkg_bytes);
    printf("loaded_templates=%u\n", loaded.templates_bytes);
    free(pkg);
    return 0;
}
'''


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not gcc:
            raise AssertionError("host C compiler is required (no silent skip)")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found")
    return argv


def _compile_probe() -> Path:
    cc = _find_cc()
    _WORK.mkdir(parents=True, exist_ok=True)
    probe_src = _WORK / "loader_context_probe.c"
    probe_src.write_text(_PROBE_SRC, encoding="utf-8")
    objs: list[Path] = []
    compile_units = [*_SOURCES, ("loader_context_probe", probe_src)]
    for unit_name, src in compile_units:
        obj = _WORK / (unit_name + ".o")
        cmd = [
            *cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
            "-I", str(_INCLUDE_DIR),
            "-c", str(src), "-o", str(obj),
        ]
        proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True,
                              timeout=120, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"C99 compile failed for {src}:\n{proc.stdout}{proc.stderr}")
        objs.append(obj)
    probe_bin = _WORK / "loader_context_probe"
    proc = subprocess.run(
        [*cc, *(str(o) for o in objs), "-o", str(probe_bin)],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=120, check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"probe link failed:\n{proc.stdout}{proc.stderr}")
    return probe_bin


def _fnv1a64(data: bytes) -> int:
    h = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS)
    prime = int(ps.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME)
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _section_entry(raw: bytes | bytearray, section_id: int) -> tuple[int, int, int]:
    count = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT))[0]
    dir_off = int(ps.PKG_V6_DIRECTORY_OFFSET)
    for idx in range(int(count)):
        pos = dir_off + idx * int(ps.SECTION_ENTRY_BYTES)
        sid, _flags, offset, size, _align, _crc, _res, _h = struct.unpack_from(
            "<HHIIIIIQ", raw, pos
        )
        if int(sid) == int(section_id):
            return pos, int(offset), int(size)
    raise AssertionError(f"section {section_id} not found")


def _repair_payload_crc(raw: bytearray) -> None:
    hdr_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE))[0]
    total_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE))[0]
    body = bytes(raw[int(hdr_size):int(total_size)])
    struct.pack_into(
        "<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32), int(compute_crc32(body))
    )


def _mutate_section(raw: bytes, section_id: int, rel_off: int, new_bytes: bytes) -> bytes:
    out = bytearray(raw)
    entry_pos, offset, size = _section_entry(out, section_id)
    start = offset + int(rel_off)
    out[start:start + len(new_bytes)] = new_bytes
    payload = bytes(out[offset:offset + size])
    struct.pack_into("<I", out, entry_pos + int(ps.LP_SECTION_ENTRY_OFFSET_CRC32),
                     int(compute_crc32(payload)))
    struct.pack_into("<Q", out, entry_pos + int(ps.LP_SECTION_ENTRY_OFFSET_HASH),
                     _fnv1a64(payload))
    _repair_payload_crc(out)
    return bytes(out)


def _descriptor_words(pkg: bytes, index: int) -> list[int]:
    parsed = ps.parse_v6_package(pkg)
    off = index * int(ps.LP_HW_TILE_DESC_BYTES)
    return list(struct.unpack_from("<16I", parsed.templates, off))


def _mutate_descriptor_words(pkg: bytes, index: int, words: list[int]) -> bytes:
    return _mutate_section(
        pkg,
        int(ps.SECTION_ID_TEMPLATES),
        index * int(ps.LP_HW_TILE_DESC_BYTES),
        struct.pack("<16I", *words),
    )


class TestLoaderValidationContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = _compile_probe()
        cls.cfg_core = HardwareConfig(
            features=HWFeature.CORE_BASE,
            tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8, dma_bus_width=128,
        )
        cls.cfg_full_int8 = HardwareConfig(
            features=HWFeature.FULL,
            supported_dtypes=(DType.INT8,),
            tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8, dma_bus_width=128,
        )
        model = _build_qdq_gemm_onnx()
        cls.core_compiled = pb.compile_onnx_to_v6_package(model, hw_config=cls.cfg_core)
        cls.core_pkg = bytes(cls.core_compiled.pkg_bytes)
        cls.core_geom = ps.hw_geometry_from_hw_config(cls.cfg_core)

        cls.full_compiled = pb.compile_onnx_to_v6_package(model, hw_config=cls.cfg_full_int8)
        cls.full_pkg = bytes(cls.full_compiled.pkg_bytes)
        cls.full_geom = ps.hw_geometry_from_hw_config(cls.cfg_full_int8)

        cls.cfg_onchip = HardwareConfig(
            features=HWFeature.CORE_BASE,
            tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8, dma_bus_width=128,
            onchip_arena_bytes=4096,
        )
        cls.onchip_compiled = pb.compile_onnx_to_v6_package(model, hw_config=cls.cfg_onchip)
        cls.onchip_pkg = bytes(cls.onchip_compiled.pkg_bytes)
        cls.onchip_geom = ps.hw_geometry_from_hw_config(cls.cfg_onchip)
        cls.onchip_parsed = ps.parse_v6_package(cls.onchip_pkg)
        assert int(cls.onchip_parsed.plan_header.total_onchip_bytes) > 0

    def _run_probe(
        self,
        pkg: bytes,
        *,
        mode: int,
        geometry=None,
        available_features: int = 0,
        dtype_mask: int = 0,
        flags: int = 0,
        onchip_bytes: int = 0,
    ) -> dict[str, int]:
        header = struct.pack(
            "<6I2Q2I",
            len(pkg),
            int(mode),
            1 if geometry is not None else 0,
            int(available_features) & 0xFFFFFFFF,
            int(dtype_mask) & 0xFFFFFFFF,
            int(flags) & 0xFFFFFFFF,
            int(onchip_bytes) & 0xFFFFFFFFFFFFFFFF,
            0,
            0,
            0,
        )
        payload = header + pkg
        if geometry is not None:
            payload += geometry.pack()
        proc = subprocess.run(
            [str(self.probe)],
            input=payload,
            cwd=str(_REPO_ROOT),
            capture_output=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"probe failed rc={proc.returncode}:\n"
                f"{proc.stdout.decode('utf-8', 'replace')}\n"
                f"{proc.stderr.decode('utf-8', 'replace')}"
            )
        return dict(
            line.split("=", 1)
            for line in proc.stdout.decode("utf-8", "replace").splitlines()
            if "=" in line
        )

    def test_01_valid_compiler_packages_pass_context_and_structural(self) -> None:
        # Structural-only context loader (CORE_BASE feature mask 0).
        r0 = self._run_probe(
            self.core_pkg, mode=0,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
        )
        self.assertEqual(int(r0["rc"]), 0)
        self.assertEqual(int(r0["diag_code"]), 0)
        self.assertEqual(int(r0["loaded_bytes"]), len(self.core_pkg))

        # Production context loader with full-config descriptor validation.
        r1 = self._run_probe(
            self.core_pkg, mode=1,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=1,
            onchip_bytes=0,
        )
        self.assertEqual(int(r1["rc"]), 0, r1)
        self.assertEqual(int(r1["diag_code"]), 0)
        self.assertEqual(int(r1["loaded_bytes"]), len(self.core_pkg))
        self.assertEqual(int(r1["loaded_templates"]), len(self.core_compiled.parsed.templates))

        # Direct ctx validator entry point returns the same success.
        r2 = self._run_probe(
            self.core_pkg, mode=2,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(r2["rc"]), 0)

        # Full-feature INT8-only config package passes with its real dtype mask.
        rf = self._run_probe(
            self.full_pkg, mode=1,
            geometry=self.full_geom,
            available_features=int(self.cfg_full_int8.feature_mask),
            dtype_mask=int(self.cfg_full_int8.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(rf["rc"]), 0, rf)

        # ONCHIP compiler package passes with sufficient capacity.  Also point a
        # TILE operand at ONCHIP space (7) and verify capacity enforcement:
        # sufficient on-chip capacity passes, insufficient capacity rejects
        # deterministically as ARENA_TOO_SMALL.
        rc_ok = self._run_probe(
            self.onchip_pkg, mode=1,
            geometry=self.onchip_geom,
            available_features=int(self.cfg_onchip.feature_mask),
            dtype_mask=int(self.cfg_onchip.dtype_mask),
            flags=1,
            onchip_bytes=int(self.cfg_onchip.onchip_arena_bytes),
        )
        self.assertEqual(int(rc_ok["rc"]), 0, rc_ok)
        words = _descriptor_words(self.onchip_pkg, 0)
        out_shift = int(hwd.HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT)
        out_mask = int(hwd.HWD_ADDR_SPACE_CFG_OUT_SPACE_MASK)
        words[15] = (words[15] & ~(out_mask << out_shift)) | (
            int(hwd.HWD_SPACE_ONCHIP) << out_shift
        )
        onchip_desc_pkg = _mutate_descriptor_words(self.onchip_pkg, 0, words)
        rc_space_ok = self._run_probe(
            onchip_desc_pkg, mode=1,
            geometry=self.onchip_geom,
            available_features=int(self.cfg_onchip.feature_mask),
            dtype_mask=int(self.cfg_onchip.dtype_mask),
            flags=1,
            onchip_bytes=int(self.cfg_onchip.onchip_arena_bytes),
        )
        self.assertEqual(int(rc_space_ok["rc"]), 0, rc_space_ok)
        rc_small = self._run_probe(
            onchip_desc_pkg, mode=1,
            geometry=self.onchip_geom,
            available_features=int(self.cfg_onchip.feature_mask),
            dtype_mask=int(self.cfg_onchip.dtype_mask),
            flags=1,
            onchip_bytes=8,
        )
        self.assertEqual(int(rc_small["rc"]), int(ps.LP_ERR_ARENA_TOO_SMALL), rc_small)
        self.assertEqual(int(rc_small["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(rc_small["diag_tile"]), 0)
        self.assertEqual(int(rc_small["diag_step"]), 0)

    def test_02_zero_dtype_mask_and_unsupported_dtype_config_reject(self) -> None:
        # Zero device dtype mask rejects a valid GEMM descriptor at config check.
        r = self._run_probe(
            self.core_pkg, mode=1,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=0,
            flags=1,
        )
        self.assertEqual(int(r["rc"]), int(ps.LP_ERR_BAD_PACKAGE), r)
        self.assertEqual(int(r["diag_code"]), int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(int(r["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(r["diag_tile"]), 0)
        self.assertEqual(int(r["diag_step"]), 0)
        # Structural-only context path (CHECK_DESC_CONFIG clear) keeps accepting.
        r_legacy = self._run_probe(
            self.core_pkg, mode=0,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
        )
        self.assertEqual(int(r_legacy["rc"]), 0, r_legacy)

        # Mutate descriptor in_dtype to UINT8 while device dtype mask is INT8-only:
        # structural checks pass, dtype-mask config check fails.
        words = _descriptor_words(self.full_pkg, 0)
        in_dtype_shift = int(hwd.HWD_FLAGS_IN_DTYPE_SHIFT)
        in_dtype_mask = int(hwd.HWD_FLAGS_IN_DTYPE_MASK)
        words[0] = (words[0] & ~(in_dtype_mask << in_dtype_shift)) | (
            int(DType.UINT8) << in_dtype_shift
        )
        bad_dtype = _mutate_descriptor_words(self.full_pkg, 0, words)
        r_bad = self._run_probe(
            bad_dtype, mode=1,
            geometry=self.full_geom,
            available_features=int(self.cfg_full_int8.feature_mask),
            dtype_mask=int(self.cfg_full_int8.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(r_bad["rc"]), int(ps.LP_ERR_BAD_PACKAGE), r_bad)
        self.assertEqual(int(r_bad["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(r_bad["diag_tile"]), 0)

    def test_03_missing_descriptor_feature_maps_hw_caps_mismatch(self) -> None:
        # Set descriptor fused_lut bit -> GEMM requires POINTWISE, unavailable.
        words = _descriptor_words(self.core_pkg, 0)
        fused_shift = int(hwd.HWD_FLAGS_FUSED_LUT_SHIFT)
        words[0] |= 1 << fused_shift
        mutated = _mutate_descriptor_words(self.core_pkg, 0, words)

        r = self._run_probe(
            mutated, mode=1,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(r["rc"]), int(ps.LP_ERR_HW_CAPS_MISMATCH), r)
        self.assertEqual(int(r["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(r["diag_tile"]), 0)
        self.assertEqual(int(r["diag_step"]), 0)
        self.assertEqual(int(r["diag_expected"]), int(HWFeature.POINTWISE))
        self.assertEqual(int(r["diag_actual"]), int(self.cfg_core.feature_mask))

        # Direct validator ctx entry point maps identically.
        r2 = self._run_probe(
            mutated, mode=2,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(r2["rc"]), int(ps.LP_ERR_HW_CAPS_MISMATCH), r2)

        # Structural-only context loader accepts the same mutated package.
        r_legacy = self._run_probe(
            mutated, mode=0,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
        )
        self.assertEqual(int(r_legacy["rc"]), 0, r_legacy)

    def test_04_malformed_descriptor_span_raw_space_and_unknown_op_reject(self) -> None:
        # Force primary operand space to RAW (0): structural checks pass,
        # accounting rejects raw space as BAD_PACKAGE.
        words = _descriptor_words(self.core_pkg, 0)
        in_space_shift = int(hwd.HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT)
        in_space_mask = int(hwd.HWD_ADDR_SPACE_CFG_IN_SPACE_MASK)
        words[15] = (words[15] & ~(in_space_mask << in_space_shift)) | (
            int(hwd.HWD_SPACE_RAW) << in_space_shift
        )
        bad_space = _mutate_descriptor_words(self.core_pkg, 0, words)
        r = self._run_probe(
            bad_space, mode=1,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(r["rc"]), int(ps.LP_ERR_BAD_PACKAGE), r)
        self.assertEqual(int(r["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(r["diag_tile"]), 0)
        r_legacy = self._run_probe(
            bad_space, mode=0,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
        )
        self.assertEqual(int(r_legacy["rc"]), 0, r_legacy)

        # Unknown HW op_mode (31) is rejected by the generated op rule table.
        words = _descriptor_words(self.core_pkg, 0)
        op_shift = int(hwd.HWD_FLAGS_OP_MODE_SHIFT)
        op_mask = int(hwd.HWD_FLAGS_OP_MODE_MASK)
        words[0] = (words[0] & ~(op_mask << op_shift)) | (31 << op_shift)
        bad_op = _mutate_descriptor_words(self.core_pkg, 0, words)
        r_op = self._run_probe(
            bad_op, mode=1,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(r_op["rc"]), int(ps.LP_ERR_BAD_PACKAGE), r_op)
        self.assertEqual(int(r_op["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(r_op["diag_tile"]), 0)

        # K-length config mismatch (tk multiple violated) rejects deterministically.
        words = _descriptor_words(self.core_pkg, 0)
        k_word = int(hwd.HWD_FIELD_WORDS["k_len"])
        words[k_word] = int(words[k_word]) + 1
        bad_k = _mutate_descriptor_words(self.core_pkg, 0, words)
        r_k = self._run_probe(
            bad_k, mode=1,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(r_k["rc"]), int(ps.LP_ERR_BAD_PACKAGE), r_k)
        self.assertEqual(int(r_k["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(r_k["diag_tile"]), 0)

    def test_05_context_geometry_and_flags_validation(self) -> None:
        # Geometry mismatch still maps to HW_CAPS_MISMATCH via ctx.
        alt_geom = replace(self.core_geom, tile_n=8)
        # Recompute hash only; header geometry is unchanged so mismatch triggers.
        r = self._run_probe(
            self.core_pkg, mode=1,
            geometry=alt_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=1,
        )
        self.assertEqual(int(r["rc"]), int(ps.LP_ERR_HW_CAPS_MISMATCH), r)
        self.assertEqual(int(r["diag_section"]), 0)

        # Unknown validation-context flags are rejected deterministically.
        r_bad_flag = self._run_probe(
            self.core_pkg, mode=2,
            geometry=self.core_geom,
            available_features=int(self.cfg_core.feature_mask),
            dtype_mask=int(self.cfg_core.dtype_mask),
            flags=0x80000000,
        )
        self.assertEqual(int(r_bad_flag["rc"]), int(ps.LP_ERR_INVALID_ARG), r_bad_flag)


if __name__ == "__main__":
    unittest.main()
