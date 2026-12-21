#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P2.S2 single-pass validator diagnostic/order snapshot test.

Compiles the five `litenpu_plan_validator*.c` owner modules (via shared
`test.harness.validator_sources._validator_sources()`), `litenpu_plan_loader.c`,
and a strict C99 host probe.  For a curated malformed/valid fixture corpus it asserts:

  * exact return code and structured `lp_load_diag_t` snapshot fields from
    `lp_plan_validate_v6_package_ctx_diag()` (single-pass validator with diag);
  * `lp_plan_validate_v6_package_ctx()` (no-diag fast path) returns the same
    return code;
  * `lp_pkg_load_and_validate_ctx()` (single-pass loader) produces byte-identical
    return code and `lp_load_diag_t` bytes as the validator with diag, proving
    there is no failure-time diagnostic rerun and that moved view-hardening
    checks preserve codes/fields/order.

No migen simulation or model graphs are used; the suite is host-only and
deterministic.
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
    get_build_dir,
)
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from test.harness.validator_sources import _validator_sources  # noqa: E402
from test.test_plan_loader import (  # noqa: E402
    _build_binding_package,
    _build_qdq_gemm_onnx,
    _entry_for,
    _mutate_entry,
    _mutate_section,
    _pipeline_plan,
    _plan_with_tensor,
)

_BUILD_DIR = Path(get_build_dir(
    "refactor", "swstack2", "P2", "S2", "test_validator_diag",
))
_INCLUDE_DIR = _REPO_ROOT / "driver" / "include" / "internal"
_LOADER_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"
_BINDING_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"

_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_plan.h"
#include "litenpu_plan_loader.h"
#include "litenpu_plan_loader_internal.h"

static uint32_t probe_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t probe_rd64(const uint8_t *p)
{
    return (uint64_t)probe_rd32(p) | ((uint64_t)probe_rd32(p + 4) << 32);
}

static int probe_read_exact(void *dst, size_t len)
{
    return len == 0u || fread(dst, 1u, len, stdin) == len;
}

static void probe_print_hex(const char *tag, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t i;
    printf("%s=", tag);
    for (i = 0u; i < len; ++i) {
        printf("%02x", (unsigned)p[i]);
    }
    printf("\n");
}

int main(void)
{
    uint8_t hdr[32];
    uint32_t pkg_len, avail, dmask, flags, geom_present, mode;
    uint64_t onchip;
    uint8_t *pkg;
    lp_hw_geometry_t geom;
    lp_plan_validation_context_t ctx;
    lp_load_diag_t diag;
    lp_loaded_package_t loaded;
    int rc;

    if (!probe_read_exact(hdr, sizeof(hdr))) {
        return 2;
    }
    pkg_len = probe_rd32(hdr + 0);
    avail = probe_rd32(hdr + 4);
    dmask = probe_rd32(hdr + 8);
    flags = probe_rd32(hdr + 12);
    geom_present = probe_rd32(hdr + 16);
    mode = probe_rd32(hdr + 20);
    onchip = probe_rd64(hdr + 24);
    if (pkg_len > (80u * 1024u * 1024u) || geom_present > 1u || mode > 2u) {
        return 2;
    }
    pkg = (uint8_t *)malloc(pkg_len == 0u ? 1u : pkg_len);
    if (pkg == NULL || !probe_read_exact(pkg, pkg_len)) {
        return 2;
    }
    memset(&geom, 0, sizeof(geom));
    memset(&ctx, 0, sizeof(ctx));
    memset(&diag, 0, sizeof(diag));
    memset(&loaded, 0, sizeof(loaded));
    if (geom_present != 0u) {
        uint8_t gbuf[LP_HW_GEOMETRY_BYTES];
        if (!probe_read_exact(gbuf, sizeof(gbuf))) {
            return 2;
        }
        if (lp_load_unpack_geometry(gbuf, &geom) != LITENPU_OK) {
            return 2;
        }
    }
    ctx.hw_geometry = geom;
    ctx.available_features = avail;
    ctx.dtype_mask = dmask;
    ctx.onchip_bytes = onchip;
    ctx.flags = flags;
    if (mode == 0u) {
        rc = lp_plan_validate_v6_package_ctx_diag(pkg, pkg_len, &ctx, &diag);
    } else if (mode == 1u) {
        rc = lp_plan_validate_v6_package_ctx(pkg, pkg_len, &ctx);
        diag.code = rc;
    } else {
        rc = lp_pkg_load_and_validate_ctx(pkg, pkg_len, &ctx, &loaded, &diag);
    }
    printf("rc=%d\n", rc);
    probe_print_hex("diag_hex", &diag, sizeof(diag));
    if (mode != 1u) {
        printf("diag_code=%d\n", diag.code);
        printf("diag_section=%u\n", (unsigned)diag.section_id);
        printf("diag_step=%u\n", (unsigned)diag.step_index);
        printf("diag_tile=%u\n", (unsigned)diag.tile_index);
        printf("diag_field=%u\n", (unsigned)diag.field_offset);
        printf("diag_expected=%llu\n", (unsigned long long)diag.expected);
        printf("diag_actual=%llu\n", (unsigned long long)diag.actual);
    }
    printf("loaded_bytes=%u\n", loaded.pkg_bytes);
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
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    probe_src = _BUILD_DIR / "validator_diag_single_probe.c"
    probe_src.write_text(_PROBE_SRC, encoding="utf-8")
    objs: list[Path] = []
    for src in (
        _LOADER_SRC,
        *_validator_sources(),
        _BINDING_SRC,
        probe_src,
    ):
        obj = _BUILD_DIR / (src.stem + ".o")
        cmd = [
            *cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
            "-I", str(_INCLUDE_DIR), "-c", str(src), "-o", str(obj),
        ]
        proc = subprocess.run(
            cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True,
            timeout=120, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"C99 compile failed for {src}:\n{proc.stdout}{proc.stderr}")
        objs.append(obj)
    probe_bin = _BUILD_DIR / "validator_diag_single_probe"
    proc = subprocess.run(
        [*cc, *(str(o) for o in objs), "-o", str(probe_bin)],
        cwd=str(_REPO_ROOT), capture_output=True, text=True,
        timeout=120, check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"probe link failed:\n{proc.stdout}{proc.stderr}")
    return probe_bin


def _build_corpus() -> tuple[list[tuple], dict[str, object]]:
    cfg = HardwareConfig(features=HWFeature.CORE_BASE)
    compiled = pb.compile_onnx_to_v6_package(_build_qdq_gemm_onnx(), hw_config=cfg)
    r1_pkg = bytes(compiled.pkg_bytes)
    parsed = compiled.parsed
    plan = parsed.plan
    geom = ps.hw_geometry_from_hw_config(cfg)
    avail = int(cfg.feature_mask)
    dmask = int(cfg.dtype_mask)
    cases: list[tuple] = []

    def add(name: str, pkg: bytes, *, g=geom, av=avail, dm=dmask,
            fl: int = 1, oc: int = 0) -> None:
        cases.append((name, pkg, g, av, dm, fl, oc))

    def add_plan(name: str, plan_obj: ps.Plan, **kwargs) -> None:
        fl = int(kwargs.pop("fl", 1))
        add(name, ps.build_v6_package(plan_obj, **kwargs), fl=fl)

    # Positives.
    add("valid_ctx", r1_pkg)
    add("valid_no_checkflag", r1_pkg, fl=0)
    add("valid_empty", ps.build_v6_package())
    add("valid_ignore_geom", r1_pkg, g=replace(geom, tile_m=99), fl=3)

    # Header / ABI / misc integrity.
    magic = int(ps.LP_PKG_V6_MAGIC)
    b = bytearray(r1_pkg)
    struct.pack_into("<I", b, 0, 0x12345678)
    add("bad_magic", bytes(b))
    add("bad_abi_4", struct.pack("<II", magic, 4))
    add("truncated_200", r1_pkg[:200])
    add("empty_pkg", b"")
    b = bytearray(r1_pkg)
    struct.pack_into("<I", b, int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE), 129)
    add("bad_header_size", bytes(b))
    b = bytearray(r1_pkg)
    struct.pack_into("<I", b, int(ps.LP_PKG_V6_HEADER_OFFSET_FLAGS), 1)
    add("bad_header_flags", bytes(b))
    b = bytearray(r1_pkg)
    struct.pack_into(
        "<I", b,
        int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY) +
        int(ps.LP_HW_GEOMETRY_OFFSET_RESERVED), 1)
    add("geom_reserved", bytes(b))
    crc_bad = bytearray(r1_pkg)
    crc_bad[-1] ^= 0xFF
    add("payload_crc_bad", bytes(crc_bad))
    add("valid_no_checkflag_bad_geom", r1_pkg,
        g=replace(geom, tile_n=8), fl=2)

    # Context / geometry / features.
    add("ctx_unknown_flags", r1_pkg, fl=0x80000000)
    add("geom_mismatch_tile_m", r1_pkg,
        g=replace(geom, tile_m=int(geom.tile_m) + 16))
    add("features_missing", r1_pkg, av=0)

    # Directory entry / section integrity.
    total = len(r1_pkg)
    e = _entry_for(r1_pkg, ps.SECTION_ID_TENSORS)
    add("entry_oob_offset", _mutate_entry(r1_pkg, ps.SECTION_ID_TENSORS, offset=0))
    add("entry_size_over", _mutate_entry(r1_pkg, ps.SECTION_ID_TENSORS, size=total))
    add("entry_bad_align",
        _mutate_entry(r1_pkg, ps.SECTION_ID_TENSORS, alignment=3))
    add("entry_dup", _mutate_entry(r1_pkg, ps.SECTION_ID_RELOCS,
                                   section_id=ps.SECTION_ID_TENSORS))
    add("entry_bad_flags", _mutate_entry(r1_pkg, ps.SECTION_ID_RELOCS, flags=2))
    add("entry_hash_bad",
        _mutate_entry(r1_pkg, ps.SECTION_ID_TENSORS,
                      hash=int(e["hash"]) ^ 1))
    for count in (0, 2):
        add(f"plan_count_{count}",
            ps.build_v6_package(plan, exec_plan_count=count))

    # Plan header / wire fields.
    add("plan_flags",
        _mutate_section(r1_pkg, ps.SECTION_ID_EXEC_PLAN,
                        int(ps.LP_PLAN_HEADER_OFFSET_FLAGS),
                        struct.pack("<I", 1)))
    add("plan_reserved",
        _mutate_section(r1_pkg, ps.SECTION_ID_EXEC_PLAN,
                        int(ps.LP_PLAN_HEADER_OFFSET_RESERVED),
                        struct.pack("<Q", 1)))
    add("tensor_count_over",
        _mutate_section(r1_pkg, ps.SECTION_ID_EXEC_PLAN,
                        int(ps.LP_PLAN_HEADER_OFFSET_TENSOR_COUNT),
                        struct.pack("<I", int(ps.LP_MAX_TENSORS) + 1)))

    # Names / buffers / tensors base structural checks.
    names_e = _entry_for(r1_pkg, ps.SECTION_ID_NAMES)
    if names_e["size"] >= 8:
        add("names_bad_utf8",
            _mutate_section(r1_pkg, ps.SECTION_ID_NAMES, 4, b"\xFF"))
    add("buf_flags_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_BUFFERS,
                        int(ps.LP_BUFFER_SLOT_OFFSET_FLAGS),
                        struct.pack("<H", 1)))
    add("buf_copies_zero",
        _mutate_section(r1_pkg, ps.SECTION_ID_BUFFERS,
                        int(ps.LP_BUFFER_SLOT_OFFSET_COPIES), bytes([0])))
    add("buf_slot_noncanonical",
        _mutate_section(r1_pkg, ps.SECTION_ID_BUFFERS,
                        int(ps.LP_BUFFER_SLOT_OFFSET_SLOT),
                        struct.pack("<H", 5)))
    # Buffer size*copies overflow (size=UINT64_MAX, copies=2) while all base
    # buffer fields remain structurally valid.
    buf_ov = _mutate_section(r1_pkg, ps.SECTION_ID_BUFFERS,
                             int(ps.LP_BUFFER_SLOT_OFFSET_SIZE),
                             struct.pack("<Q", 0xFFFFFFFFFFFFFFFF))
    buf_ov = _mutate_section(buf_ov, ps.SECTION_ID_BUFFERS,
                             int(ps.LP_BUFFER_SLOT_OFFSET_COPIES), bytes([2]))
    add("buf_size_copies_overflow", buf_ov)

    # Tensor base checks and moved deep view-hardening checks (old loader order).
    qbase = int(ps.LP_TENSOR_DESC_OFFSET_QUANT)
    add("tensor_ndim_over",
        _mutate_section(r1_pkg, ps.SECTION_ID_TENSORS,
                        int(ps.LP_TENSOR_DESC_OFFSET_NDIM),
                        bytes([int(ps.LP_MAX_DIMS) + 1])))
    add("tensor_flags_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_TENSORS,
                        int(ps.LP_TENSOR_DESC_OFFSET_FLAGS),
                        struct.pack("<I", 1)))
    add("tensor_layout_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_TENSORS,
                        int(ps.LP_TENSOR_DESC_OFFSET_LAYOUT_KIND), bytes([99])))
    add("tensor_dtype_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_TENSORS,
                        int(ps.LP_TENSOR_DESC_OFFSET_DTYPE), bytes([250])))
    add("tensor_quant_reserved",
        _mutate_section(r1_pkg, ps.SECTION_ID_TENSORS,
                        qbase + int(ps.LP_QUANT_DESC_OFFSET_RESERVED0),
                        struct.pack("<H", 1)))
    add("tensor_quant_mode_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_TENSORS,
                        qbase + int(ps.LP_QUANT_DESC_OFFSET_MODE), bytes([250])))
    add_plan("tensor_none_fields",
             _plan_with_tensor(parsed, 0, quant={"mode": 0, "scale_count": 1}))
    add_plan("tensor_float_quant",
             _plan_with_tensor(
                 parsed, 0, dtype=int(DType.FP32),
                 quant={"mode": int(ps.QuantMode.PER_TENSOR_AFFINE),
                        "scale_count": 1, "zero_point": 0}))
    dims_bad = list(parsed.tensors[0].dims)
    dims_bad[2] = 1
    add_plan("tensor_trailing_dims",
             _plan_with_tensor(parsed, 0, dims=tuple(dims_bad)))
    add_plan("tensor_valid_m_over",
             _plan_with_tensor(parsed, 0, valid_m=2))
    add_plan("tensor_valid_n_over",
             _plan_with_tensor(parsed, 0, valid_n=25))
    add_plan("tensor_row_stride_small",
             _plan_with_tensor(parsed, 0, row_stride_bytes=12))
    add_plan("tensor_elem_stride_bad",
             _plan_with_tensor(parsed, 0,
                               elem_strides=(12, 1, 0, 0, 0, 0),
                               byte_strides=(24, 1, 0, 0, 0, 0)))
    add_plan("tensor_byte_stride_bad",
             _plan_with_tensor(parsed, 0,
                               byte_strides=(12, 1, 0, 0, 0, 0)))
    span0 = parsed.tensors[0].spans[0]
    add_plan("tensor_offset_oob",
             _plan_with_tensor(parsed, 0, offset_bytes=0xFFFF))
    add_plan("tensor_span_oob",
             _plan_with_tensor(parsed, 0,
                               spans=(replace(span0, byte_len=0xFFFF),)))

    # Steps / access / waits / conflicts / tile_loop.
    add("step_kind_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_STEPS,
                        int(ps.LP_STEP_OFFSET_KIND), bytes([250])))
    add("step_reserved_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_STEPS,
                        int(ps.LP_STEP_OFFSET_RESERVED),
                        struct.pack("<I", 1)))
    buffers = (ps.BufferSlot(slot=0, owner_class=int(ps.BufferOwner.ARENA),
                             copies=1, size=256, alignment=64),)
    acc_read = ps.Access(buffer_slot=0, mode=int(ps.AccessMode.READ),
                         byte_offset=0, byte_len=64)
    acc_write = ps.Access(buffer_slot=0, mode=int(ps.AccessMode.WRITE),
                          byte_offset=0, byte_len=64)

    def sync_step(waits=(), access=()):
        return ps.Step(
            kind=int(ps.StepKind.SYNC_RANGE),
            engine_id=int(ps.EngineId.SYNC),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(ps.PayloadKind.NONE),
            source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
            name_ref=int(ps.NAME_REF_NONE),
            waits_on=tuple(waits), access=tuple(access),
        )

    add_plan("waits_forward",
             ps.Plan(buffers=buffers,
                     steps=(sync_step(waits=(1,)), sync_step())))
    add_plan("access_conflict",
             ps.Plan(buffers=buffers,
                     steps=(sync_step(access=(acc_read,)),
                            sync_step(access=(acc_write,)))))
    add_plan("pipe_depth_1",
             _pipeline_plan(pipe_depth=1, valid_loop=True), fl=0)
    add_plan("pipe_invalid_loop",
             _pipeline_plan(pipe_depth=1, valid_loop=False))

    # Relocations / templates.
    add("reloc_wire_width_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_RELOCS,
                        int(ps.LP_RELOC_OFFSET_WIDTH), bytes([16])))
    add("reloc_wire_pad_bad",
        _mutate_section(r1_pkg, ps.SECTION_ID_RELOCS, 6, b"\x01\x00"))
    pkg_space7, _ = _build_binding_package(set_base_space=7, validate=False)
    add("reloc_space7", pkg_space7)
    bad_words = [0] * 16
    bad_words[15] = 0xF << int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)
    hw_step = ps.Step(
        kind=int(ps.StepKind.COMPUTE_HW),
        engine_id=int(ps.EngineId.TILE),
        flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
        payload_kind=int(ps.PayloadKind.NONE),
        source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
        name_ref=int(ps.NAME_REF_NONE),
        template_offset=0, template_size=64,
    )
    add_plan("template_opcode_bad",
             ps.Plan(steps=(hw_step,),
                     templates=struct.pack("<16I", *bad_words)))

    # Empty-CONSTANTS structural packages still enforce moved step checks.
    empty_compact_step = ps.Step(
        kind=int(ps.StepKind.COMPACT_ROWS),
        engine_id=int(ps.EngineId.DMA2D),
        flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
        payload_kind=int(ps.PayloadKind.NONE),
        source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
        name_ref=int(ps.NAME_REF_NONE),
    )
    add_plan("step_empty_constants_compact_rows",
             ps.Plan(steps=(empty_compact_step,), constants=b""))
    empty_hw_step = ps.Step(
        kind=int(ps.StepKind.COMPUTE_HW),
        engine_id=int(ps.EngineId.TILE),
        flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
        payload_kind=int(ps.PayloadKind.NONE),
        source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
        name_ref=int(ps.NAME_REF_NONE),
        template_offset=0,
        template_size=0,
    )
    add_plan("step_empty_constants_hw_zero_template",
             ps.Plan(steps=(empty_hw_step,), constants=b""))
    add_plan("step_empty_constants_hw_misaligned_template",
             ps.Plan(steps=(replace(empty_hw_step, template_size=32),),
                     templates=b"\x00" * 64, constants=b""))

    # Descriptor config / feature / arena mapping.
    base_words = list(struct.unpack_from("<16I", parsed.templates, 0))
    w = base_words[:]
    w[0] |= 1 << int(hwd.HWD_FLAGS_FUSED_LUT_SHIFT)
    add("desc_missing_feature",
        _mutate_section(r1_pkg, ps.SECTION_ID_TEMPLATES, 0,
                        struct.pack("<16I", *w)))
    w = base_words[:]
    w[0] = (w[0] &
            ~(int(hwd.HWD_FLAGS_IN_DTYPE_MASK) <<
              int(hwd.HWD_FLAGS_IN_DTYPE_SHIFT))) | (
        int(DType.UINT8) << int(hwd.HWD_FLAGS_IN_DTYPE_SHIFT))
    add("desc_bad_dtype",
        _mutate_section(r1_pkg, ps.SECTION_ID_TEMPLATES, 0,
                        struct.pack("<16I", *w)))
    w = base_words[:]
    w[15] = (w[15] &
             ~(int(hwd.HWD_ADDR_SPACE_CFG_OUT_SPACE_MASK) <<
               int(hwd.HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT))) | (
        int(hwd.HWD_SPACE_ONCHIP) <<
        int(hwd.HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT))
    add("desc_onchip_small",
        _mutate_section(r1_pkg, ps.SECTION_ID_TEMPLATES, 0,
                        struct.pack("<16I", *w)), oc=8)
    add("desc_onchip_ok",
        _mutate_section(r1_pkg, ps.SECTION_ID_TEMPLATES, 0,
                        struct.pack("<16I", *w)), oc=1 << 20)

    # Load-time LCP2/OpRecord/ComputePayload/GemmParams/V6IoRecord negatives.
    from litenpu.compiler import plan_payload as pp
    chdr = pp.unpack_constants_header(parsed.constants)
    const_off = _entry_for(r1_pkg, ps.SECTION_ID_CONSTANTS)["offset"]

    def rebuild_consts(fn) -> bytes:
        consts = bytearray(parsed.constants)
        fn(consts)
        return ps.build_v6_package(parsed.plan, constants=bytes(consts))

    def put_bytes(consts: bytearray, rel_off: int, raw: bytes) -> None:
        consts[int(rel_off):int(rel_off) + len(raw)] = raw

    def mut_header(rel_off: int, fmt: str, value: int) -> bytes:
        def fn(consts):
            struct.pack_into(fmt, consts, int(rel_off), int(value))
        return rebuild_consts(fn)

    # LCP2 CONSTANTS header/directory checks.
    add("lcp2_magic", mut_header(0, "<I", 0x58585858))
    add("lcp2_version", mut_header(4, "<I", 1))
    add("lcp2_total_mismatch", mut_header(60, "<I", len(parsed.constants) + 64))
    add("lcp2_region_misaligned", mut_header(12, "<I", int(chdr.weights_offset) + 1))
    add("lcp2_region_size_misaligned", mut_header(16, "<I", int(chdr.weights_size) + 1))
    add("lcp2_region_oob", mut_header(16, "<I", len(parsed.constants)))
    add("lcp2_region_overlap",
        mut_header(20, "<I", int(chdr.weights_offset)))
    add("lcp2_op_records_size_mismatch", mut_header(48, "<I", 0))
    add("lcp2_record_count_mismatch",
        mut_header(8, "<I", int(chdr.record_count) + 1))
    add("lcp2_io_count_mismatch",
        ps.build_v6_package(
            replace(parsed.plan, num_io=int(parsed.plan_header.num_io) + 1)))
    add("lcp2_empty_constants_with_io",
        ps.build_v6_package(replace(ps.Plan(), num_io=1)))

    # OpRecord table/wire/slot/field-range checks.
    op_off = int(chdr.op_records_offset)
    recs = list(pp.unpack_op_records(
        parsed.constants[op_off:op_off + int(chdr.op_records_size)],
        int(chdr.record_count),
    ))

    def rebuild_with_op_record(index: int, new_rec) -> bytes:
        recs2 = list(recs)
        recs2[index] = new_rec
        packed = pp.pack_op_records(recs2)
        return rebuild_consts(lambda c: put_bytes(c, op_off, packed))

    add("op_bad_magic", mut_header(op_off + 0, "<I", 0))
    add("op_bad_version", mut_header(op_off + 4, "<H", 2))
    add("op_bad_tail", mut_header(op_off + 84, "<B", 1))
    add("op_unknown_type",
        rebuild_with_op_record(0, replace(recs[0], op_type=0x7F)))
    add("op_bad_dtype",
        rebuild_with_op_record(0, replace(recs[0], in_dtype=0x7F)))
    add("op_bad_out_dtype_reserved",
        rebuild_with_op_record(0, replace(recs[0], out_dtype=int(recs[0].out_dtype) | 0x0800)))
    add("op_bad_quant_scheme",
        rebuild_with_op_record(0, replace(recs[0], out_dtype=int(recs[0].out_dtype) | (5 << 8))))
    add("op_reserved_u16",
        rebuild_with_op_record(0, replace(recs[0], reserved_u16=1)))
    add("op_reserved_slot",
        rebuild_with_op_record(0, replace(recs[0], reserved_slot=1)))
    add("op_bad_input_slot",
        rebuild_with_op_record(0, replace(recs[0], input_slot=7)))
    add("op_bad_input2_slot",
        rebuild_with_op_record(0, replace(recs[0], input2_slot=7)))
    add("op_bad_output_slot",
        rebuild_with_op_record(0, replace(recs[0], output_slot=7)))
    add("op_slot_oob_buffer",
        rebuild_with_op_record(0, replace(recs[0], output_slot=6)))
    add("op_offset_oob",
        rebuild_with_op_record(0, replace(recs[0], in_arena_off=0xFFFF)))
    add("op_im2col_bad_combo",
        rebuild_with_op_record(0, replace(
            recs[0],
            layer_flags=(int(recs[0].layer_flags) | (1 << 2) | (1 << 11)),
        )))
    step0 = parsed.steps[0]
    add("op_payload_none_wrong_offset",
        ps.build_v6_package(
            replace(
                parsed.plan,
                steps=(replace(
                    step0,
                    payload_kind=int(ps.PayloadKind.NONE),
                    payload_offset=0,
                    payload_size=int(pp.OP_RECORD_BYTES),
                ),) + tuple(parsed.steps[1:]),
            ),
            constants=parsed.constants,
        ))
    add("op_payload_none_wrong_size",
        ps.build_v6_package(
            replace(
                parsed.plan,
                steps=(replace(
                    step0,
                    payload_kind=int(ps.PayloadKind.NONE),
                    payload_offset=int(chdr.op_records_offset),
                    payload_size=16,
                ),) + tuple(parsed.steps[1:]),
            ),
            constants=parsed.constants,
        ))

    # ComputePayload + GemmParams checks.
    cp_off = int(step0.payload_offset)
    cp = ps.ComputePayload.unpack(parsed.constants[cp_off:cp_off + int(ps.LP_COMPUTE_PAYLOAD_BYTES)])
    add("cp_bad_op_kind", mut_header(cp_off + 0, "<H", 2))
    add("cp_reserved_flags", mut_header(cp_off + 2, "<H", int(cp.flags) | 0x0004))
    add("cp_bad_act_type", mut_header(cp_off + 2, "<H", 4 << 8))
    add("cp_bad_params_size", mut_header(cp_off + 20, "<I", 64))

    gp_off = int(cp.params_offset)
    gp = pp.unpack_gemm_params(
        parsed.constants[gp_off:gp_off + int(pp.GEMM_PARAMS_BYTES)])

    def rebuild_with_gemm(new_gp) -> bytes:
        packed = pp.pack_gemm_params(new_gp)
        return rebuild_consts(lambda c: put_bytes(c, gp_off, packed))

    add("gemm_bad_version", rebuild_with_gemm(replace(gp, version=2)))
    add("gemm_zero_m", rebuild_with_gemm(replace(gp, m=0)))
    add("gemm_zero_tile_n", rebuild_with_gemm(replace(gp, tile_n=0)))
    add("gemm_tile_count_mismatch", rebuild_with_gemm(replace(gp, tile_count=int(gp.tile_count) + 1)))
    add("gemm_padded_lt_logical", rebuild_with_gemm(replace(gp, m=int(gp.m_padded) + 1)))
    add("gemm_flags_reserved", rebuild_with_gemm(replace(gp, flags=int(gp.flags) | 0x10)))
    add("gemm_missing_required_flags", rebuild_with_gemm(replace(gp, flags=int(gp.flags) & ~1)))
    add("gemm_reserved_u16", rebuild_with_gemm(replace(gp, reserved_u16=1)))
    add("gemm_reserved_u8", rebuild_with_gemm(replace(gp, reserved_u8_2=1)))
    add("gemm_bad_dtype", rebuild_with_gemm(replace(gp, w_dtype=int(DType.INT32))))
    add("gemm_bad_act_type", rebuild_with_gemm(replace(gp, act_type=4)))
    add("gemm_bad_epilogue_record_bytes", rebuild_with_gemm(replace(gp, epilogue_record_bytes=16)))
    add("gemm_epilogue_count_small", rebuild_with_gemm(replace(gp, epilogue_count=0)))
    add("gemm_row_stride_small", rebuild_with_gemm(replace(gp, weight_row_stride_bytes=0)))
    add("gemm_weight_bytes_small",
        rebuild_with_gemm(replace(gp, weight_bytes=int(gp.weight_bytes) - 1)))
    add("gemm_weight_oob",
        rebuild_with_gemm(replace(gp, weight_offset=len(parsed.constants))))
    add("gemm_epilogue_oob",
        rebuild_with_gemm(replace(gp, epilogue_offset=len(parsed.constants))))
    add("gemm_scale_ref_oob",
        rebuild_with_gemm(replace(gp, weight_scale_ref=len(parsed.constants) - 1)))
    add("gemm_zp_ref_oob",
        rebuild_with_gemm(replace(gp, weight_zp_ref=len(parsed.constants))))
    add("gemm_in_scale_oob",
        rebuild_with_gemm(replace(gp, in_scale_ref=len(parsed.constants) - 1)))
    add("gemm_out_scale_oob",
        rebuild_with_gemm(replace(gp, out_scale_ref=len(parsed.constants) - 1)))

    # V6IoRecord checks + plan direction cardinality.
    io_off = int(chdr.io_records_offset)
    ios = list(pp.unpack_v6_io_records(
        parsed.constants[io_off:io_off + int(chdr.io_records_size)]))

    def rebuild_with_io(new_ios) -> bytes:
        packed = pp.pack_v6_io_records(new_ios)
        return rebuild_consts(lambda c: put_bytes(c, io_off, packed))

    def mut_io_record(index: int, **changes) -> bytes:
        ios2 = list(ios)
        ios2[index] = replace(ios2[index], **changes)
        return rebuild_with_io(ios2)

    add("io_bad_direction", mut_header(io_off + 0, "<B", 3))
    add("io_bad_dtype", mut_header(io_off + 1, "<B", 0))
    add("io_bad_ndim", mut_header(io_off + 3, "<B", 0))
    add("io_bad_name_padding", mut_header(io_off + 36 + 2, "<B", 0x41))
    add("io_bad_name_utf8", mut_header(io_off + 36, "<B", 0xFF))
    add("io_arena_oob", mut_io_record(0, arena_offset=0x7FFFFFFF))
    add("io_bad_layout", mut_io_record(0, layout=5))
    add("io_bad_shape_zero", mut_io_record(0, shape0=0))
    add("io_bad_byte_size", mut_io_record(0, byte_size=int(ios[0].byte_size) + 1))
    add("io_bad_stride", mut_io_record(0, row_stride_bytes=1))
    add("io_bad_scale_nan", mut_io_record(0, scale=float("nan")))
    add("io_bad_scale_zero", mut_io_record(0, scale=0.0))
    add("io_prepack_bad_kind", mut_io_record(0, prepack_kind=2))
    add("io_prepack_bad_stride", mut_io_record(0, prepack_kind=1, row_stride_bytes=1))
    add("io_prepack_bad_dtype",
        mut_io_record(0, prepack_kind=1, dtype=int(DType.FP32)))
    add("io_counts_mismatch", mut_io_record(0, direction=1))
    add("io_plan_counts_mismatch",
        ps.build_v6_package(
            replace(parsed.plan, num_inputs=int(parsed.plan_header.num_inputs) + 1)))
    return cases, {"r1_pkg": r1_pkg, "constants_off": const_off, "chdr": chdr,
                   "params_off": gp_off}


def payload_negative_codes() -> dict[str, int]:
    bad_pkg = int(ps.LP_ERR_BAD_PACKAGE)
    bad_plan = int(ps.LP_ERR_BAD_PLAN)
    bounds = int(ps.LP_ERR_BOUNDS)
    return {
        "lcp2_magic": bad_pkg,
        "lcp2_version": bad_pkg,
        "lcp2_total_mismatch": bad_pkg,
        "lcp2_region_misaligned": bad_pkg,
        "lcp2_region_size_misaligned": bad_pkg,
        "lcp2_region_oob": bad_pkg,
        "lcp2_region_overlap": bad_pkg,
        "lcp2_op_records_size_mismatch": bad_pkg,
        "lcp2_record_count_mismatch": bad_pkg,
        "lcp2_io_count_mismatch": bad_pkg,
        "lcp2_empty_constants_with_io": bad_pkg,
        "op_bad_magic": bad_pkg,
        "op_bad_version": bad_pkg,
        "op_bad_tail": bad_pkg,
        "op_unknown_type": bad_pkg,
        "op_bad_dtype": bad_pkg,
        "op_bad_out_dtype_reserved": bad_pkg,
        "op_bad_quant_scheme": bad_pkg,
        "op_reserved_u16": bad_plan,
        "op_reserved_slot": bad_plan,
        "op_bad_input_slot": bad_plan,
        "op_bad_input2_slot": bad_plan,
        "op_bad_output_slot": bad_plan,
        "op_slot_oob_buffer": bad_plan,
        "op_offset_oob": bad_plan,
        "op_im2col_bad_combo": bad_plan,
        "op_payload_none_wrong_offset": bad_plan,
        "op_payload_none_wrong_size": bad_plan,
        "cp_bad_op_kind": bad_plan,
        "cp_reserved_flags": bad_plan,
        "cp_bad_act_type": bad_plan,
        "cp_bad_params_size": bad_plan,
        "gemm_bad_version": bad_plan,
        "gemm_zero_m": bad_plan,
        "gemm_zero_tile_n": bad_plan,
        "gemm_tile_count_mismatch": bad_plan,
        "gemm_padded_lt_logical": bad_plan,
        "gemm_flags_reserved": bad_plan,
        "gemm_missing_required_flags": bad_plan,
        "gemm_reserved_u16": bad_plan,
        "gemm_reserved_u8": bad_plan,
        "gemm_bad_dtype": bad_plan,
        "gemm_bad_act_type": bad_plan,
        "gemm_bad_epilogue_record_bytes": bad_plan,
        "gemm_epilogue_count_small": bad_plan,
        "gemm_row_stride_small": bad_plan,
        "gemm_weight_bytes_small": bad_plan,
        "gemm_weight_oob": bad_plan,
        "gemm_epilogue_oob": bad_plan,
        "gemm_scale_ref_oob": bad_plan,
        "gemm_zp_ref_oob": bad_plan,
        "gemm_in_scale_oob": bad_plan,
        "gemm_out_scale_oob": bad_plan,
        "io_bad_direction": bad_pkg,
        "io_bad_dtype": bad_pkg,
        "io_bad_ndim": bad_pkg,
        "io_bad_name_padding": bad_pkg,
        "io_bad_name_utf8": bad_pkg,
        "io_arena_oob": bounds,
        "io_bad_layout": bad_pkg,
        "io_bad_shape_zero": bad_pkg,
        "io_bad_byte_size": bad_pkg,
        "io_bad_stride": bad_pkg,
        "io_bad_scale_nan": bad_pkg,
        "io_bad_scale_zero": bad_pkg,
        "io_prepack_bad_kind": bad_pkg,
        "io_prepack_bad_stride": bad_pkg,
        "io_prepack_bad_dtype": bad_pkg,
        "io_counts_mismatch": bad_pkg,
        "io_plan_counts_mismatch": bad_pkg,
        "step_empty_constants_compact_rows": int(ps.LP_ERR_UNSUPPORTED_OP),
        "step_empty_constants_hw_zero_template": bad_plan,
        "step_empty_constants_hw_misaligned_template": bad_plan,
    }


class TestValidatorDiagParity(unittest.TestCase):
    probe: Path
    cases: list[tuple]

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = _compile_probe()
        cls.cases, cls.info = _build_corpus()

    def _run_case(self, case, mode: int) -> dict[str, str]:
        name, pkg, geom, avail, dmask, flags, onchip = case
        header = struct.pack(
            "<IIIIIIQ",
            len(pkg),
            int(avail) & 0xFFFFFFFF,
            int(dmask) & 0xFFFFFFFF,
            int(flags) & 0xFFFFFFFF,
            1 if geom is not None else 0,
            int(mode),
            int(onchip) & 0xFFFFFFFFFFFFFFFF,
        )
        payload = header + pkg
        if geom is not None:
            payload += geom.pack()
        proc = subprocess.run(
            [str(self.probe)],
            input=payload,
            cwd=str(_REPO_ROOT),
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"{name} mode={mode}: probe failed rc={proc.returncode}: "
                f"{proc.stderr.decode('utf-8', 'replace')}"
            )
        return dict(
            line.split("=", 1)
            for line in proc.stdout.decode("utf-8", "replace").splitlines()
            if "=" in line
        )

    @staticmethod
    def _diag_tuple(fields: dict[str, str]) -> tuple[int, ...]:
        return (
            int(fields["diag_code"]),
            int(fields["diag_section"]),
            int(fields["diag_step"]),
            int(fields["diag_tile"]),
            int(fields["diag_field"]),
            int(fields["diag_expected"]),
            int(fields["diag_actual"]),
        )

    def test_01_single_pass_validator_matches_loader_report(self) -> None:
        by_name = {case[0]: case for case in self.cases}
        observed_rcs: set[int] = set()
        observed_sections: set[int] = set()
        for case in self.cases:
            name = case[0]
            f0 = self._run_case(case, 0)
            f1 = self._run_case(case, 1)
            f2 = self._run_case(case, 2)
            self.assertEqual(
                f0["rc"], f1["rc"],
                f"{name}: no-diag validator rc differs from diag validator",
            )
            self.assertEqual(
                int(f0["rc"]), int(f0["diag_code"]),
                f"{name}: diag.code != rc",
            )
            self.assertEqual(
                (f0["rc"], f0["diag_hex"]),
                (f2["rc"], f2["diag_hex"]),
                f"{name}: loader single-pass diag differs from validator diag",
            )
            rc = int(f0["rc"])
            observed_rcs.add(rc)
            if rc != 0:
                observed_sections.add(int(f0["diag_section"]))
            else:
                self.assertEqual(int(f2["loaded_bytes"]), len(by_name[name][1]))

        expected_rcs = {
            0,
            int(ps.LP_ERR_BAD_MAGIC),
            int(ps.LP_ERR_BAD_ABI),
            int(ps.LP_ERR_PKG_TRUNCATED),
            int(ps.LP_ERR_CRC_MISMATCH),
            int(ps.LP_ERR_BOUNDS),
            int(ps.LP_ERR_BAD_PACKAGE),
            int(ps.LP_ERR_BAD_PLAN),
            int(ps.LP_ERR_PLAN_COUNT),
            int(ps.LP_ERR_HW_CAPS_MISMATCH),
            int(ps.LP_ERR_ARENA_TOO_SMALL),
            int(ps.LP_ERR_UNSUPPORTED_OP),
            int(ps.LP_ERR_INVALID_ARG),
        }
        self.assertTrue(
            expected_rcs.issubset(observed_rcs),
            f"missing error codes {sorted(expected_rcs - observed_rcs)}",
        )
        self.assertGreaterEqual(len(observed_sections), 6)

    def test_02_negative_order_and_diag_field_snapshots(self) -> None:
        by_name = {case[0]: case for case in self.cases}
        NONE = 0xFFFFFFFF
        snapshots = {
            "bad_magic": (
                int(ps.LP_ERR_BAD_MAGIC), 0, NONE, NONE, 0,
                int(ps.LP_PKG_V6_MAGIC), 0x12345678,
            ),
            "bad_abi_4": (
                int(ps.LP_ERR_BAD_ABI), 0, NONE, NONE, 4, 6, 4,
            ),
            "truncated_200": (
                int(ps.LP_ERR_PKG_TRUNCATED), 0, NONE, NONE, 12,
                len(self.info["r1_pkg"]), 200,
            ),
            "bad_header_size": (
                int(ps.LP_ERR_BAD_PACKAGE), 0, NONE, NONE,
                int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE),
                int(ps.LP_PKG_V6_HEADER_BYTES), 129,
            ),
            "bad_header_flags": (
                int(ps.LP_ERR_BAD_PACKAGE), 0, NONE, NONE,
                int(ps.LP_PKG_V6_HEADER_OFFSET_FLAGS), 0, 1,
            ),
            "geom_reserved": (
                int(ps.LP_ERR_BAD_PACKAGE), 0, NONE, NONE,
                int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY) +
                int(ps.LP_HW_GEOMETRY_OFFSET_RESERVED), 0, 1,
            ),
            "ctx_unknown_flags": (
                int(ps.LP_ERR_INVALID_ARG), 0, NONE, NONE, 0,
                (1 << 0) | (1 << 1), 0x80000000,
            ),
            "plan_flags": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_EXEC_PLAN),
                NONE, NONE, 388, 0, 1,
            ),
            "plan_reserved": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_EXEC_PLAN),
                NONE, NONE, 504, 0, 1,
            ),
            "plan_count_0": (
                int(ps.LP_ERR_PLAN_COUNT), int(ps.SECTION_ID_EXEC_PLAN),
                NONE, NONE, int(ps.LP_PKG_V6_DIRECTORY_OFFSET), 1, 0,
            ),
            "plan_count_2": (
                int(ps.LP_ERR_PLAN_COUNT), int(ps.SECTION_ID_EXEC_PLAN),
                NONE, NONE, int(ps.LP_PKG_V6_DIRECTORY_OFFSET), 1, 2,
            ),
            "buf_copies_zero": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_BUFFERS),
                NONE, NONE, 2501, 1, 0,
            ),
            "buf_size_copies_overflow": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_BUFFERS),
                NONE, NONE, 2504,
                0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF,
            ),
            "tensor_flags_bad": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_TENSORS),
                NONE, NONE, 576, 0, 1,
            ),
            "tensor_quant_reserved": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_TENSORS),
                NONE, NONE, 546, 0, 1,
            ),
            "step_kind_bad": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_STEPS),
                0, NONE, 1984, 8, 250,
            ),
            "waits_forward": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_STEPS),
                0, NONE, 624, 0, 1,
            ),
            "pipe_depth_1": (
                int(ps.LP_ERR_UNSUPPORTED_OP), int(ps.SECTION_ID_STEPS),
                0, NONE, 556, 0, 1,
            ),
            "desc_missing_feature": (
                int(ps.LP_ERR_HW_CAPS_MISMATCH),
                int(ps.SECTION_ID_TEMPLATES), 0, 0, 2688,
                int(HWFeature.POINTWISE), int(HWFeature.CORE_BASE),
            ),
            "lcp2_magic": (
                int(ps.LP_ERR_BAD_PACKAGE), int(ps.SECTION_ID_CONSTANTS),
                NONE, NONE, self.info["constants_off"] + 0,
                0x3250434C, 0x58585858,
            ),
            "lcp2_op_records_size_mismatch": (
                int(ps.LP_ERR_BAD_PACKAGE), int(ps.SECTION_ID_CONSTANTS),
                NONE, NONE, self.info["constants_off"] + 48,
                int(self.info["chdr"].record_count) << 7, 0,
            ),
            "op_bad_magic": (
                int(ps.LP_ERR_BAD_PACKAGE), int(ps.SECTION_ID_CONSTANTS),
                NONE, NONE,
                self.info["constants_off"] +
                int(self.info["chdr"].op_records_offset),
                0x31504F4C, 0,
            ),
            "op_slot_oob_buffer": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_CONSTANTS),
                NONE, NONE,
                self.info["constants_off"] +
                int(self.info["chdr"].op_records_offset) + 40,
                6, 6,
            ),
            "gemm_bad_version": (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_CONSTANTS),
                NONE, NONE,
                self.info["constants_off"] + self.info["params_off"], 1, 2,
            ),
            "io_bad_direction": (
                int(ps.LP_ERR_BAD_PACKAGE), int(ps.SECTION_ID_CONSTANTS),
                NONE, NONE,
                self.info["constants_off"] +
                int(self.info["chdr"].io_records_offset),
                2, 3,
            ),
            "io_arena_oob": (
                int(ps.LP_ERR_BOUNDS), int(ps.SECTION_ID_CONSTANTS),
                NONE, NONE,
                self.info["constants_off"] +
                int(self.info["chdr"].io_records_offset) + 4,
                128, 0x7FFFFFFF + 24,
            ),
        }
        for name, expected in snapshots.items():
            with self.subTest(case=name):
                f = self._run_case(by_name[name], 0)
                self.assertEqual(self._diag_tuple(f), expected, f"{name}: {f}")

        # Template opcode bad: section offset is layout-dependent; assert core.
        f = self._run_case(by_name["template_opcode_bad"], 0)
        self.assertEqual(int(f["rc"]), int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(int(f["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(f["diag_step"]), NONE)
        self.assertEqual(int(f["diag_tile"]), 0)
        self.assertEqual(int(f["diag_expected"]),
                         int(hwd.HWD_DESC_OPCODE_OP_NOP_FENCE))
        self.assertEqual(int(f["diag_actual"]), 0xF)

        # Descriptor on-chip capacity failure maps to ARENA_TOO_SMALL.
        f = self._run_case(by_name["desc_onchip_small"], 0)
        self.assertEqual(int(f["rc"]), int(ps.LP_ERR_ARENA_TOO_SMALL))
        self.assertEqual(int(f["diag_section"]), int(ps.SECTION_ID_TEMPLATES))
        self.assertEqual(int(f["diag_step"]), 0)
        self.assertEqual(int(f["diag_tile"]), 0)
        self.assertNotEqual(int(f["diag_actual"]), 0)

        # Moved deep tensor checks preserve exact old loader diagnostic fields.
        f = self._run_case(by_name["tensor_trailing_dims"], 0)
        self.assertEqual(int(f["rc"]), int(ps.LP_ERR_BAD_PLAN))
        self.assertEqual(int(f["diag_section"]), int(ps.SECTION_ID_TENSORS))
        self.assertEqual((int(f["diag_field"]), int(f["diag_expected"]),
                          int(f["diag_actual"])), (592, 0, 1))
        f = self._run_case(by_name["tensor_row_stride_small"], 0)
        self.assertEqual(int(f["rc"]), int(ps.LP_ERR_BAD_PLAN))
        self.assertEqual((int(f["diag_field"]), int(f["diag_expected"]),
                          int(f["diag_actual"])), (524, 24, 12))

        # Empty-CONSTANTS packages still enforce moved step-kind/template checks.
        def _steps_off(case_name: str) -> int:
            pkg = by_name[case_name][1]
            return int(_entry_for(pkg, ps.SECTION_ID_STEPS)["offset"])

        name = "step_empty_constants_compact_rows"
        f = self._run_case(by_name[name], 0)
        self.assertEqual(
            self._diag_tuple(f),
            (
                int(ps.LP_ERR_UNSUPPORTED_OP), int(ps.SECTION_ID_STEPS),
                0, NONE,
                _steps_off(name) + int(ps.LP_STEP_OFFSET_KIND),
                0, int(ps.StepKind.COMPACT_ROWS),
            ),
            f,
        )
        name = "step_empty_constants_hw_zero_template"
        f = self._run_case(by_name[name], 0)
        self.assertEqual(
            self._diag_tuple(f),
            (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_STEPS),
                0, NONE,
                _steps_off(name) + int(ps.LP_STEP_OFFSET_TEMPLATE_SIZE),
                int(ps.LP_HW_TILE_DESC_BYTES), 0,
            ),
            f,
        )
        name = "step_empty_constants_hw_misaligned_template"
        f = self._run_case(by_name[name], 0)
        self.assertEqual(
            self._diag_tuple(f),
            (
                int(ps.LP_ERR_BAD_PLAN), int(ps.SECTION_ID_STEPS),
                0, NONE,
                _steps_off(name) + int(ps.LP_STEP_OFFSET_TEMPLATE_SIZE),
                int(ps.LP_HW_TILE_DESC_BYTES), 32,
            ),
            f,
        )


    def test_03_load_time_payload_negative_codes(self) -> None:
        by_name = {case[0]: case for case in self.cases}
        for name, code in payload_negative_codes().items():
            with self.subTest(case=name):
                self.assertIn(name, by_name)
                f = self._run_case(by_name[name], 0)
                self.assertEqual(int(f["rc"]), code, f"{name}: {f}")
                self.assertEqual(int(f["diag_code"]), code, f"{name}: {f}")
                expected_section = (
                    int(ps.SECTION_ID_STEPS)
                    if (name.startswith("op_payload_none_") or
                        name.startswith("cp_") or
                        name.startswith("step_"))
                    else int(ps.SECTION_ID_CONSTANTS)
                )
                self.assertEqual(int(f["diag_section"]),
                                 expected_section, f"{name}: {f}")


if __name__ == "__main__":
    unittest.main()
