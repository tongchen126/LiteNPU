#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 v6 loader/view/admission/binding contract tests (C probe driven).

Covers:
  * strict C99 build (`-std=c99 -Wall -Wextra -Werror`) of
    `litenpu_plan_loader.c`, the five `litenpu_plan_validator*.c` owner modules
    (via `test.harness.validator_sources._validator_sources()`), and
    `test/c_fixtures/v6_loader_probe.c` into `build/refactor/P4/SCHEMA/`;
  * positive R1 v6 package load/views/counts/diagnostics/admission and
    address-independent width32 relocation patching;
  * synthetic width64 `OP_SET_BASE` + width32 `TILE` (including `in2_base` /
    `in2_stride` space bindings) binding/apply positive and negative cases;
  * negative magic/ABI/truncation/CRC/FNV/hash/directory bounds/alignment/
    overlap/duplicate/reserved PLAN_DIRECTORY/plan cardinality/plan schema/
    waits/conflict/tile_loop/pipe_depth/reloc/tensor-layout-quant hardening/
    geometry field-by-field/required_features/admission OOM/on-chip cases;
  * all-zero-weight package positive load (runtime never inspects weight values).
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    AddrSpaceID,
    DescOpcode,
    DType,
    HWFeature,
    HardwareConfig,
    compute_crc32,
    get_build_dir,
    pack_addr_space_cfg,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.layout_normalize import BUFFER_SPACE_IDS
from test.harness.validator_sources import _validator_sources

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BUILD_DIR = get_build_dir("refactor", "P4", "SCHEMA")
_PROBE_SRC = _REPO_ROOT / "test" / "c_fixtures" / "v6_loader_probe.c"
_LOADER_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"
_INCLUDE_DIR = _REPO_ROOT / "driver" / "include" / "internal"

def _build_qdq_gemm_onnx() -> onnx.ModelProto:
    """Deterministic inline 2-layer INT8 QDQ GEMM model matching micro_gemm_odd_m1."""
    rng = np.random.default_rng(102)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr) -> str:
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def qdq(src: str, tag: str, scale: float, zp: int) -> str:
        s = const(f"{tag}_s", np.float32(scale))
        z = const(f"{tag}_z", np.asarray(zp, dtype=np.int8))
        q = f"{tag}_q"
        dq = f"{tag}_dq"
        nodes.append(helper.make_node("QuantizeLinear", [src, s, z], [q], name=f"{tag}_ql"))
        nodes.append(helper.make_node("DequantizeLinear", [q, s, z], [dq], name=f"{tag}_dql"))
        return dq

    def linear(src: str, tag: str, k: int, n: int, *, act: str | None) -> str:
        w_fp = (rng.standard_normal((k, n)) * 0.16).astype(np.float32)
        sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
        zp = np.zeros((n,), dtype=np.int8)
        wq = np.clip(np.rint(w_fp / sc[None, :]) + zp[None, :], -127, 127).astype(np.int8)
        wqn = const(f"{tag}_wq", np.ascontiguousarray(wq.T))
        wsn = const(f"{tag}_ws", sc)
        wzn = const(f"{tag}_wz", zp)
        wdq = f"{tag}_wdq"
        nodes.append(helper.make_node("DequantizeLinear", [wqn, wsn, wzn], [wdq], axis=0, name=f"{tag}_dq"))
        b_i32 = rng.integers(-60, 61, size=(n,), dtype=np.int32)
        bs = (np.float64(0.035) * np.asarray(sc, dtype=np.float64)).astype(np.float32)
        bq = const(f"{tag}_bq", b_i32)
        bsn = const(f"{tag}_bs", bs)
        bzn = const(f"{tag}_bz", np.zeros((n,), dtype=np.int32))
        bdq = f"{tag}_bdq"
        nodes.append(helper.make_node("DequantizeLinear", [bq, bsn, bzn], [bdq], name=f"{tag}_bdql", axis=0))
        raw = f"{tag}_raw"
        nodes.append(helper.make_node("Gemm", [src, wdq, bdq], [raw], transB=1, name=tag))
        if act == "relu":
            r = f"{tag}_relu"
            nodes.append(helper.make_node("Relu", [raw], [r], name=r))
            return qdq(r, tag, 0.045, -128)
        return qdq(raw, tag, 0.045, 0)

    x = qdq("X", "in", 0.03, -6)
    h = linear(x, "fc0", 24, 24, act="relu")
    y = linear(h, "fc_out", 24, 12, act=None)
    nodes.append(helper.make_node("Identity", [y], ["Y"], name="param_gemm_out_id"))
    graph = helper.make_graph(
        nodes,
        "param_gemm_m1_k24_n12",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 24])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 12])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    return model


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc")
        if not gcc:
            raise AssertionError("host gcc is required for test_plan_loader (no silent skip)")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found (no silent skip)")
    return argv


def _compile_probe() -> Path:
    cc = _find_cc()
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    loader_obj = _BUILD_DIR / "litenpu_plan_loader.o"
    validator_sources = _validator_sources()
    binding_obj = _BUILD_DIR / "litenpu_reloc_binding.o"
    probe_obj = _BUILD_DIR / "v6_loader_probe.o"
    probe_bin = _BUILD_DIR / "v6_loader_probe"
    cflags = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(_INCLUDE_DIR)]
    compile_steps = (
        (loader_obj, _LOADER_SRC),
        *((_BUILD_DIR / f"{src.stem}.o", src) for src in validator_sources),
        (binding_obj, _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
        (probe_obj, _PROBE_SRC),
    )
    for obj, src in compile_steps:
        cmd = [*cc, *cflags, "-c", str(src), "-o", str(obj)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise AssertionError(
                f"strict C99 compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            )
    link = [*cc, str(probe_obj), str(loader_obj),
            *[str(_BUILD_DIR / f"{src.stem}.o") for src in validator_sources],
            str(binding_obj), "-o", str(probe_bin)]
    proc = subprocess.run(link, capture_output=True, text=True, timeout=120)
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


def _section_entries(raw: bytes | bytearray) -> list[dict[str, int]]:
    count = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT))[0]
    dir_off = int(ps.PKG_V6_DIRECTORY_OFFSET)
    out = []
    for idx in range(int(count)):
        pos = dir_off + idx * int(ps.SECTION_ENTRY_BYTES)
        sid, flags, offset, size, alignment, crc32, reserved, h = struct.unpack_from(
            "<HHIIIIIQ", raw, pos
        )
        out.append({
            "index": idx,
            "pos": pos,
            "section_id": int(sid),
            "flags": int(flags),
            "offset": int(offset),
            "size": int(size),
            "alignment": int(alignment),
            "crc32": int(crc32),
            "reserved": int(reserved),
            "hash": int(h),
        })
    return out


def _entry_for(raw: bytes | bytearray, section_id: int) -> dict[str, int]:
    for entry in _section_entries(raw):
        if entry["section_id"] == int(section_id):
            return entry
    raise AssertionError(f"section {section_id} not found")


def _repair_payload_crc(raw: bytearray) -> None:
    hdr_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_HEADER_SIZE))[0]
    total_size = struct.unpack_from("<I", raw, int(ps.LP_PKG_V6_HEADER_OFFSET_TOTAL_SIZE))[0]
    body = bytes(raw[int(hdr_size):int(total_size)])
    struct.pack_into(
        "<I",
        raw,
        int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
        int(compute_crc32(body)),
    )


def _mutate_section(raw: bytes, section_id: int, rel_off: int, new_bytes: bytes) -> bytes:
    out = bytearray(raw)
    entry = _entry_for(out, section_id)
    start = entry["offset"] + int(rel_off)
    out[start:start + len(new_bytes)] = new_bytes
    payload = bytes(out[entry["offset"]:entry["offset"] + entry["size"]])
    struct.pack_into("<I", out, entry["pos"] + int(ps.LP_SECTION_ENTRY_OFFSET_CRC32), int(compute_crc32(payload)))
    struct.pack_into("<Q", out, entry["pos"] + int(ps.LP_SECTION_ENTRY_OFFSET_HASH), _fnv1a64(payload))
    _repair_payload_crc(out)
    return bytes(out)


def _mutate_entry(raw: bytes, target_section_id: int, **changes) -> bytes:
    out = bytearray(raw)
    entry = _entry_for(out, target_section_id)
    fields = {
        "section_id": entry["section_id"],
        "flags": entry["flags"],
        "offset": entry["offset"],
        "size": entry["size"],
        "alignment": entry["alignment"],
        "crc32": entry["crc32"],
        "reserved": entry["reserved"],
        "hash": entry["hash"],
    }
    fields.update({k: int(v) for k, v in changes.items()})
    struct.pack_into(
        "<HHIIIIIQ",
        out,
        entry["pos"],
        fields["section_id"],
        fields["flags"],
        fields["offset"],
        fields["size"],
        fields["alignment"],
        fields["crc32"],
        fields["reserved"],
        fields["hash"],
    )
    _repair_payload_crc(out)
    return bytes(out)


def _r1_bindings(
    window_base: int = 0x1000,
    window_step: int = 0x1000,
    base64_base: int = 0x10000000,
) -> list[tuple[int, int, int, int]]:
    bindings = []
    for slot, space in enumerate(BUFFER_SPACE_IDS):
        bindings.append((
            1,
            int(space),
            int(base64_base) + slot * 0x01000000,
            int(window_base) + slot * int(window_step),
        ))
    return bindings


def _expected_model_resident_bytes(parsed: ps.ParsedPackage) -> int:
    """Mirror C loader admission formula: WEIGHTS/CONSTANT buffers + templates + relocs."""
    total = len(parsed.templates) + len(parsed.relocs) * int(ps.LP_RELOC_BYTES)
    for buf in parsed.buffers:
        if int(buf.owner_class) in (
            int(ps.BufferOwner.WEIGHTS), int(ps.BufferOwner.CONSTANT),
        ):
            total += int(buf.size) * int(buf.copies)
    return int(total)


def _expected_workspace_bytes(parsed: ps.ParsedPackage) -> int:
    """Mirror C loader workspace formula: non-WEIGHTS/CONSTANT buffer slots."""
    total = 0
    for buf in parsed.buffers:
        if int(buf.owner_class) not in (
            int(ps.BufferOwner.WEIGHTS), int(ps.BufferOwner.CONSTANT),
        ):
            total += int(buf.size) * int(buf.copies)
    return int(total)


def _expected_patch(parsed: ps.ParsedPackage, bindings) -> bytes:
    out = bytearray(parsed.templates)
    for rel in parsed.relocs:
        slot = int(rel.bo_slot)
        valid, _space, base64, window = bindings[slot]
        if not valid:
            raise AssertionError(f"expected patch uses invalid binding slot {slot}")
        offset = int(rel.bo_byte_offset)
        if int(rel.width) == 32:
            value = int(window) if int(rel.kind) == 0 else int(window) + offset
            nbytes = 4
        elif int(rel.width) == 64:
            value = int(base64) if int(rel.kind) == 0 else int(base64) + offset
            nbytes = 8
        else:
            raise AssertionError(f"unsupported reloc width {rel.width}")
        if value < 0 or value >= (1 << (nbytes * 8)):
            raise AssertionError(f"expected patch value overflow {value:#x}")
        start = int(rel.template_byte_offset)
        out[start:start + nbytes] = value.to_bytes(nbytes, "little")
    return bytes(out)


def _pack_bindings(bindings) -> bytes:
    out = bytearray()
    for valid, space_id, base64, window in bindings:
        out += struct.pack(
            "<BBHIQQ",
            int(valid) & 0xFF,
            int(space_id) & 0xFF,
            0,
            0,
            int(base64) & 0xFFFFFFFFFFFFFFFF,
            int(window) & 0xFFFFFFFFFFFFFFFF,
        )
    return bytes(out)


def _build_binding_package(
    *,
    set_base_first: bool = True,
    set_base_space: int = int(AddrSpaceID.WEIGHTS),
    width64_kind: int = int(ps.RelocKind.ABS_BASE),
    width64_bo_offset: int = 0,
    width32_abs: bool = False,
    in2_space: int = int(AddrSpaceID.AUX_KV),
    lut_space: int = int(AddrSpaceID.LUT),
    in2_stride_slot: int = 2,
    in2_base_slot: int = 3,
    validate: bool = True,
) -> tuple[bytes, ps.ParsedPackage | None]:
    def tile_words() -> bytes:
        words = [0] * 16
        words[15] = int(pack_addr_space_cfg(
            in_space=int(AddrSpaceID.INPUT),
            weight_space=int(AddrSpaceID.WEIGHTS),
            epi_space=int(AddrSpaceID.LUT),
            out_space=int(AddrSpaceID.OUTPUT),
            in2_space=int(in2_space),
            lut_space=int(lut_space),
            irq_fence=0,
            op_space_id=0,
            desc_opcode=int(DescOpcode.TILE),
        ))
        return struct.pack("<16I", *words)

    def set_base_words(space_id: int) -> bytes:
        words = [0] * 16
        words[1] = 0
        words[2] = 0
        words[15] = int(pack_addr_space_cfg(
            op_space_id=int(space_id),
            desc_opcode=int(DescOpcode.OP_SET_BASE),
        ))
        return struct.pack("<16I", *words)

    tile_tpl = tile_words()
    sb_tpl = set_base_words(set_base_space)
    if set_base_first:
        templates = sb_tpl + tile_tpl
        sb_desc = 0
        tile_desc = 1
    else:
        templates = tile_tpl + sb_tpl
        sb_desc = 1
        tile_desc = 0

    w32_kind = int(ps.RelocKind.ABS_BASE if width32_abs else ps.RelocKind.BASE_PLUS_OFFSET)
    relocs = (
        ps.Reloc(
            template_byte_offset=sb_desc * 64 + 4,
            bo_slot=1,
            bo_byte_offset=int(width64_bo_offset),
            width=64,
            kind=int(width64_kind),
            flags=0,
        ),
        ps.Reloc(template_byte_offset=tile_desc * 64 + 4, bo_slot=0, bo_byte_offset=0x20, width=32, kind=w32_kind, flags=0),
        ps.Reloc(template_byte_offset=tile_desc * 64 + 8, bo_slot=1, bo_byte_offset=0x10, width=32, kind=w32_kind, flags=0),
        ps.Reloc(template_byte_offset=tile_desc * 64 + 12, bo_slot=2, bo_byte_offset=0x30, width=32, kind=w32_kind, flags=0),
        ps.Reloc(template_byte_offset=tile_desc * 64 + 16, bo_slot=5, bo_byte_offset=0x40, width=32, kind=w32_kind, flags=0),
        ps.Reloc(template_byte_offset=tile_desc * 64 + 36, bo_slot=int(in2_base_slot), bo_byte_offset=0x50, width=32, kind=w32_kind, flags=0),
        ps.Reloc(template_byte_offset=tile_desc * 64 + 40, bo_slot=int(in2_stride_slot), bo_byte_offset=0x60, width=32, kind=w32_kind, flags=0),
    )
    owners = (
        int(ps.BufferOwner.INPUT),
        int(ps.BufferOwner.WEIGHTS),
        int(ps.BufferOwner.CONSTANT),
        int(ps.BufferOwner.CONSTANT),
        int(ps.BufferOwner.ARENA),
        int(ps.BufferOwner.OUTPUT),
    )
    buffers = tuple(
        ps.BufferSlot(slot=i, owner_class=o, copies=1, size=0x1000, alignment=64)
        for i, o in enumerate(owners)
    )
    loop = ps.TileLoop(
        tile_count=2,
        pipe_depth=0,
        stages=(ps.TileStage(engine_id=int(ps.EngineId.TILE), lag=0, access=()),),
    )
    step = ps.Step(
        kind=int(ps.StepKind.COMPUTE_HW),
        engine_id=int(ps.EngineId.TILE),
        flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
        payload_kind=int(ps.PayloadKind.NONE),
        source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
        name_ref=int(ps.NAME_REF_NONE),
        template_offset=0,
        template_size=len(templates),
        tile_loop=loop,
    )
    plan = ps.Plan(
        buffers=buffers,
        steps=(step,),
        templates=templates,
        relocs=relocs,
        constants=b"",
    )
    pkg = ps.build_v6_package(plan)
    parsed = ps.parse_v6_package(pkg) if validate else None
    return pkg, parsed


def _synthetic_binding_bindings(
    *,
    base64_weights: int = 0x0000000123450000,
    window_base: int = 0x4000,
) -> list[tuple[int, int, int, int]]:
    spaces = (
        int(AddrSpaceID.INPUT),
        int(AddrSpaceID.WEIGHTS),
        int(AddrSpaceID.LUT),
        int(AddrSpaceID.AUX_KV),
        int(AddrSpaceID.ARENA),
        int(AddrSpaceID.OUTPUT),
    )
    out = []
    for slot, space in enumerate(spaces):
        base64 = base64_weights if slot == 1 else 0x0000000100000000 + slot * 0x1000000
        out.append((1, space, base64, window_base + slot * 0x1000))
    return out


def _plan_with_tensor(parsed: ps.ParsedPackage, index: int, **changes) -> ps.Plan:
    tensors = list(parsed.plan.tensors)
    tensor = tensors[index]
    if "quant" in changes:
        quant_changes = changes.pop("quant")
        tensor = replace(tensor, quant=replace(tensor.quant, **quant_changes))
    if changes:
        tensor = replace(tensor, **changes)
    tensors[index] = tensor
    return replace(parsed.plan, tensors=tuple(tensors))


def _pipeline_plan(*, pipe_depth: int, valid_loop: bool = True) -> ps.Plan:
    buffers = (
        ps.BufferSlot(slot=0, owner_class=int(ps.BufferOwner.ARENA), copies=2, size=256, alignment=64),
    )
    acc = (ps.Access(buffer_slot=0, mode=int(ps.AccessMode.WRITE), byte_offset=0, byte_len=64),)
    engine = int(ps.EngineId.TILE) if valid_loop else int(ps.EngineId.DMA2D)
    loop = ps.TileLoop(
        tile_count=1,
        pipe_depth=int(pipe_depth),
        stages=(ps.TileStage(engine_id=engine, lag=0, access=acc),),
    )
    step = ps.Step(
        kind=int(ps.StepKind.COMPUTE_HW),
        engine_id=int(ps.EngineId.TILE),
        flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
        payload_kind=int(ps.PayloadKind.NONE),
        source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
        name_ref=int(ps.NAME_REF_NONE),
        access=acc,
        tile_loop=loop,
        template_offset=0,
        template_size=64,
    )
    return ps.Plan(buffers=buffers, steps=(step,), templates=b"\x00" * 64, constants=b"")


class TestPlanLoader(unittest.TestCase):
    """C probe driven v6 loader/view/admission/binding contract tests."""

    probe: Path
    r1: object
    r1_parsed: ps.ParsedPackage
    r1_pkg: bytes

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = _compile_probe()
        model = _build_qdq_gemm_onnx()
        cls.r1 = pb.compile_onnx_to_v6_package(model, hw_config=HardwareConfig(features=HWFeature.CORE_BASE))
        cls.r1_parsed = cls.r1.parsed
        cls.r1_pkg = cls.r1.pkg_bytes

    def _run_probe(
        self,
        pkg: bytes,
        *,
        expected_geometry=None,
        available_features: int = 0,
        expect_load_rc: int = 0,
        admission=None,
        bindings=None,
        expect_apply_rc: int = 0,
        expected_patch: bytes | None = None,
    ) -> dict[str, str]:
        geom_present = 1 if expected_geometry is not None else 0
        admission_check = 1 if admission is not None else 0
        if admission is None:
            mem_total = mem_free = onchip = 0
            expect_admission_rc = 0
        else:
            mem_total, mem_free, onchip, expect_admission_rc = admission
        binding_list = list(bindings or ())
        apply_check = 1 if (bindings is not None or expected_patch is not None) else 0
        expected_patch_present = 1 if expected_patch is not None else 0
        expected_patch_len = len(expected_patch) if expected_patch is not None else 0
        header = struct.pack(
            "<12I3Q",
            len(pkg),
            geom_present,
            int(available_features) & 0xFFFFFFFF,
            int(expect_load_rc) & 0xFFFFFFFF,
            admission_check,
            int(expect_admission_rc) & 0xFFFFFFFF,
            len(binding_list),
            apply_check,
            int(expect_apply_rc) & 0xFFFFFFFF,
            expected_patch_present,
            expected_patch_len,
            0,
            int(mem_total),
            int(mem_free),
            int(onchip),
        )
        payload = bytearray(header)
        payload += pkg
        if expected_geometry is not None:
            payload += expected_geometry.pack()
        payload += _pack_bindings(binding_list)
        if expected_patch is not None:
            payload += expected_patch
        proc = subprocess.run(
            [str(self.probe)],
            input=bytes(payload),
            capture_output=True,
            timeout=120,
            check=False,
        )
        out_text = proc.stdout.decode("utf-8", "replace")
        err_text = proc.stderr.decode("utf-8", "replace")
        self.assertEqual(proc.returncode, 0, f"probe failed:\n{out_text}\n{err_text}")
        lines = [line for line in out_text.splitlines() if "=" in line]
        fields = dict(line.split("=", 1) for line in lines)
        self.assertEqual(fields.get("result"), "PASS", out_text)
        self.assertEqual(int(fields["load_rc"]), int(expect_load_rc), out_text)
        self.assertEqual(int(fields["diag_code"]), int(expect_load_rc), out_text)
        return fields

    def _assert_load_error(self, pkg: bytes, expected_rc: int, **kwargs) -> dict[str, str]:
        fields = self._run_probe(pkg, expect_load_rc=expected_rc, **kwargs)
        self.assertEqual(int(fields["load_rc"]), int(expected_rc))
        return fields

    @staticmethod
    def _views(fields: dict[str, str]) -> tuple[int, ...]:
        return tuple(int(x) for x in fields["views"].split(","))

    @staticmethod
    def _diag(fields: dict[str, str], prefix: str = "diag") -> dict[str, int]:
        return {
            key: int(value)
            for key, value in fields.items()
            if key.startswith(f"{prefix}_") and key not in (
                f"{prefix}_required_bytes",
                f"{prefix}_available_bytes",
            )
        }

    # Positive Load / Views / Admission / Binding -------------------------------------------------

    def test_01_positive_r1_load_views_admission_binding(self) -> None:
        bindings = _r1_bindings()
        expected_patch = _expected_patch(self.r1_parsed, bindings)
        py_bases = [b[3] for b in bindings]
        py_patch = ps.apply_relocations(
            self.r1_parsed.templates,
            self.r1_parsed.relocs,
            py_bases,
            steps=self.r1_parsed.steps,
            templates=self.r1_parsed.templates,
        )
        self.assertEqual(expected_patch, py_patch)
        fields = self._run_probe(
            self.r1_pkg,
            expected_geometry=self.r1.hw_geometry,
            available_features=int(self.r1.hw_config.feature_mask),
            expect_load_rc=0,
            admission=(1 << 30, 1 << 30, 1 << 20, 0),
            bindings=bindings,
            expect_apply_rc=0,
            expected_patch=expected_patch,
        )
        views = self._views(fields)
        ph = self.r1_parsed.plan_header
        expected_tensors = len(self.r1_parsed.tensors)
        expected_names = len(self.r1_parsed.sections[ps.SECTION_ID_NAMES])
        self.assertEqual(views[0], len(self.r1_pkg))
        self.assertEqual(views[1], 6)
        self.assertEqual(views[2], int(ps.LP_PKG_V6_MAGIC))
        self.assertEqual(views[3], expected_tensors)
        self.assertEqual(views[4], int(ph.step_count))
        self.assertEqual(views[5], int(ph.buffer_count))
        self.assertEqual(views[6], int(ph.waits_count))
        self.assertEqual(views[7], int(ph.access_count))
        self.assertEqual(views[8], int(ph.stage_count))
        self.assertEqual(views[9], len(self.r1_parsed.templates))
        self.assertEqual(views[10], len(self.r1_parsed.relocs))
        self.assertEqual(views[11], expected_names)
        self.assertEqual(views[12], len(self.r1_parsed.constants))
        self.assertEqual(views[13], _expected_model_resident_bytes(self.r1_parsed))
        self.assertEqual(views[14], _expected_workspace_bytes(self.r1_parsed))
        self.assertEqual(views[15], int(ph.total_onchip_bytes))
        self.assertEqual(fields["diag_step"], str(0xFFFFFFFF))
        self.assertEqual(fields["diag_tile"], str(0xFFFFFFFF))
        self.assertEqual(fields["admission_rc"], "0")
        self.assertEqual(fields["apply_rc"], "0")
        self.assertEqual(fields["patched"], expected_patch.hex())

    def test_02_r1_binding_address_windows_independent_maps(self) -> None:
        for window_base, step in ((0x1000, 0x1000), (0x08000000, 0x00100000)):
            bindings = _r1_bindings(window_base=window_base, window_step=step)
            expected = _expected_patch(self.r1_parsed, bindings)
            fields = self._run_probe(
                self.r1_pkg,
                expected_geometry=self.r1.hw_geometry,
                available_features=0,
                bindings=bindings,
                expected_patch=expected,
            )
            self.assertEqual(fields["patched"], expected.hex())

    def test_02b_padded_row_r1_package_positive(self) -> None:
        padded = pb.compile_onnx_to_v6_package(
            _build_qdq_gemm_onnx(),
            hw_config=HardwareConfig(features=HWFeature.CORE_BASE),
            padded_row_align_bytes=64,
        )
        bindings = _r1_bindings()
        expected = _expected_patch(padded.parsed, bindings)
        fields = self._run_probe(
            padded.pkg_bytes,
            expected_geometry=padded.hw_geometry,
            admission=(1 << 30, 1 << 30, 1 << 20, 0),
            bindings=bindings,
            expected_patch=expected,
        )
        self.assertEqual(fields["load_rc"], "0")
        self.assertEqual(fields["apply_rc"], "0")
        self.assertTrue(any(int(t.layout_kind) == int(ps.LayoutKind.PADDED_ROW) for t in padded.parsed.tensors))

    def test_03_synthetic_op_set_base_and_in2_binding_positive(self) -> None:
        for width32_abs in (False, True):
            pkg, parsed = _build_binding_package(width32_abs=width32_abs)
            assert parsed is not None
            bindings = _synthetic_binding_bindings()
            expected = _expected_patch(parsed, bindings)
            fields = self._run_probe(
                pkg,
                expected_geometry=self.r1.hw_geometry,
                admission=(1 << 30, 1 << 30, 1 << 20, 0),
                bindings=bindings,
                expect_apply_rc=0,
                expected_patch=expected,
            )
            self.assertEqual(fields["apply_rc"], "0")
            self.assertEqual(fields["patched"], expected.hex())
            # Width64 OP_SET_BASE payload is patched at descriptor 0 offset 4..11.
            patched = bytes.fromhex(fields["patched"])
            base64 = int.from_bytes(patched[4:12], "little")
            self.assertEqual(base64, 0x0000000123450000)
            # Width32 in2_base/in2_stride fields patched from bound windows.
            self.assertEqual(
                int.from_bytes(patched[64 + 36:64 + 40], "little"),
                0x4000 + 3 * 0x1000 + (0x50 if not width32_abs else 0),
            )
            self.assertEqual(
                int.from_bytes(patched[64 + 40:64 + 44], "little"),
                0x4000 + 2 * 0x1000 + (0x60 if not width32_abs else 0),
            )

    def test_04_width64_base_plus_offset_binding_positive(self) -> None:
        pkg, parsed = _build_binding_package(
            width64_kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
            width64_bo_offset=0x1000,
        )
        assert parsed is not None
        bindings = _synthetic_binding_bindings(base64_weights=0x0000000123450000)
        expected = _expected_patch(parsed, bindings)
        fields = self._run_probe(
            pkg,
            expected_geometry=self.r1.hw_geometry,
            bindings=bindings,
            expected_patch=expected,
        )
        patched = bytes.fromhex(fields["patched"])
        self.assertEqual(
            int.from_bytes(patched[4:12], "little"),
            0x0000000123450000 + 0x1000,
        )

    def test_05_minimal_and_all_zero_weight_package_positive(self) -> None:
        minimal = ps.build_v6_package()
        fields = self._run_probe(
            minimal,
            expected_geometry=self.r1.hw_geometry,
            admission=(0, 0, 0, 0),
        )
        views = self._views(fields)
        self.assertEqual(views[3], 0)
        self.assertEqual(views[4], 0)
        self.assertEqual(views[13], 0)
        self.assertEqual(views[14], 0)

        constants = bytearray(self.r1_parsed.constants)
        header = pp.unpack_constants_header(bytes(constants))
        w_off = int(header.weights_offset)
        w_size = int(header.weights_size)
        self.assertGreater(w_size, 0)
        constants[w_off:w_off + w_size] = b"\x00" * w_size
        zero_pkg = ps.build_v6_package(self.r1_parsed.plan, constants=bytes(constants))
        ps.parse_v6_package(zero_pkg)
        zero_fields = self._run_probe(
            zero_pkg,
            expected_geometry=self.r1.hw_geometry,
            admission=(1 << 30, 1 << 30, 1 << 20, 0),
        )
        self.assertEqual(zero_fields["load_rc"], "0")
        # Dump views to ensure weights/constants unchanged structurally.
        self.assertEqual(self._views(zero_fields)[10], len(self.r1_parsed.relocs))

    # Magic / ABI / Truncation / Integrity -------------------------------------------------------

    def test_06_magic_abi_and_truncation_negatives(self) -> None:
        magic = int(ps.LP_PKG_V6_MAGIC)
        abi = int(ps.PKG_V6_ABI_VERSION)
        bad_magic = bytearray(self.r1_pkg)
        struct.pack_into("<I", bad_magic, 0, 0x12345678)
        fields = self._assert_load_error(bytes(bad_magic), int(ps.LP_ERR_BAD_MAGIC))
        self.assertEqual(int(fields["diag_expected"]), magic)
        self.assertEqual(int(fields["diag_actual"]), 0x12345678)
        self.assertEqual(int(fields["diag_field"]), 0)

        for version in (0, 4, 5, 99, 0xFFFFFFFF):
            fields = self._assert_load_error(
                struct.pack("<II", magic, version), int(ps.LP_ERR_BAD_ABI)
            )
            self.assertEqual(int(fields["diag_expected"]), 6)
            self.assertEqual(int(fields["diag_actual"]), version)
            self.assertEqual(int(fields["diag_field"]), 4)
            full_bad_abi = bytearray(self.r1_pkg)
            struct.pack_into("<I", full_bad_abi, 4, version)
            full_bad_abi[-1] ^= 0xFF
            self._assert_load_error(bytes(full_bad_abi), int(ps.LP_ERR_BAD_ABI))
            self._assert_load_error(
                struct.pack("<II", magic, version) + b"\x00" * 24,
                int(ps.LP_ERR_BAD_ABI),
            )
        # Bad magic precedes bad ABI.
        self._assert_load_error(struct.pack("<II", 0x12345678, 5), int(ps.LP_ERR_BAD_MAGIC))

        self._assert_load_error(b"", int(ps.LP_ERR_PKG_TRUNCATED))
        self._assert_load_error(struct.pack("<II", magic, abi), int(ps.LP_ERR_PKG_TRUNCATED))
        self._assert_load_error(self.r1_pkg[:200], int(ps.LP_ERR_PKG_TRUNCATED))
        self._assert_load_error(self.r1_pkg[:-1], int(ps.LP_ERR_PKG_TRUNCATED))
        self._assert_load_error(self.r1_pkg + b"\x00" * 8, int(ps.LP_ERR_BAD_PACKAGE))

    def test_07_crc_fnv_geometry_integrity_negatives(self) -> None:
        # Payload CRC mismatch (header payload CRC covers [header_size,total_size)).
        crc_bad = bytearray(self.r1_pkg)
        crc_bad[-1] ^= 0xFF
        fields = self._assert_load_error(bytes(crc_bad), int(ps.LP_ERR_CRC_MISMATCH))
        self.assertEqual(int(fields["diag_section"]), 0)

        # Section CRC mismatch with package payload CRC repaired.
        tensors = _entry_for(self.r1_pkg, ps.SECTION_ID_TENSORS)
        section_crc = bytearray(self.r1_pkg)
        section_crc[tensors["offset"]] ^= 0xFF
        _repair_payload_crc(section_crc)
        fields = self._assert_load_error(bytes(section_crc), int(ps.LP_ERR_CRC_MISMATCH))
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_TENSORS))

        # FNV section hash mismatch with payload CRC repaired.
        hash_tampered = _mutate_entry(
            self.r1_pkg,
            ps.SECTION_ID_TENSORS,
            hash=int(tensors["hash"]) ^ 1,
        )
        fields = self._assert_load_error(hash_tampered, int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_TENSORS))

        # Geometry reserved field nonzero (header, not payload CRC covered).
        geom_reserved = bytearray(self.r1_pkg)
        struct.pack_into(
            "<I",
            geom_reserved,
            int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY) + int(ps.LP_HW_GEOMETRY_OFFSET_RESERVED),
            1,
        )
        fields = self._assert_load_error(bytes(geom_reserved), int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(
            int(fields["diag_field"]),
            int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY) + int(ps.LP_HW_GEOMETRY_OFFSET_RESERVED),
        )

        # Geometry self-hash mismatch (header field tampered without recomputing hash).
        geom_hash_bad = bytearray(self.r1_pkg)
        struct.pack_into(
            "<I",
            geom_hash_bad,
            int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY) + int(ps.LP_HW_GEOMETRY_OFFSET_TILE_M),
            32,
        )
        fields = self._assert_load_error(bytes(geom_hash_bad), int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(
            int(fields["diag_field"]),
            int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY) + int(ps.LP_HW_GEOMETRY_OFFSET_HASH),
        )
        self.assertNotEqual(int(fields["diag_expected"]), int(fields["diag_actual"]))

        # Header reserved / flags nonzero.
        hdr_reserved = bytearray(self.r1_pkg)
        struct.pack_into("<I", hdr_reserved, int(ps.LP_PKG_V6_HEADER_OFFSET_RESERVED), 1)
        self._assert_load_error(bytes(hdr_reserved), int(ps.LP_ERR_BAD_PACKAGE))
        hdr_flags = ps.build_v6_package(self.r1_parsed.plan, flags=1)
        self._assert_load_error(hdr_flags, int(ps.LP_ERR_BAD_PACKAGE))

    def test_08_directory_bounds_alignment_overlap_ids_and_plan_count(self) -> None:
        total_size = len(self.r1_pkg)
        dir_off = int(ps.PKG_V6_DIRECTORY_OFFSET)
        entries = _section_entries(self.r1_pkg)
        dir_end = dir_off + len(entries) * int(ps.SECTION_ENTRY_BYTES)

        # Directory end exceeds total_size.
        dir_trunc = bytearray(ps.build_v6_package())
        struct.pack_into("<I", dir_trunc, int(ps.LP_PKG_V6_HEADER_OFFSET_SECTION_COUNT), 13)
        self._assert_load_error(bytes(dir_trunc), int(ps.LP_ERR_BOUNDS))

        # Section offset overlaps header/directory (< dir_end).
        fields = self._assert_load_error(
            _mutate_entry(self.r1_pkg, ps.SECTION_ID_TENSORS, offset=0),
            int(ps.LP_ERR_BOUNDS),
        )
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_TENSORS))

        # Section end exceeds total_size.
        self._assert_load_error(
            _mutate_entry(self.r1_pkg, ps.SECTION_ID_TENSORS, size=total_size),
            int(ps.LP_ERR_BOUNDS),
        )

        # Invalid alignment (non-power-of-two / > package alignment) and misaligned offset.
        for align in (3, 128):
            fields = self._assert_load_error(
                _mutate_entry(self.r1_pkg, ps.SECTION_ID_TENSORS, alignment=align),
                int(ps.LP_ERR_BAD_PACKAGE),
            )
            self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_TENSORS))
        fields = self._assert_load_error(
            _mutate_entry(self.r1_pkg, ps.SECTION_ID_TENSORS, offset=entries[1]["offset"] + 1),
            int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_TENSORS))

        # Overlapping sections.
        tensors_entry = _entry_for(self.r1_pkg, ps.SECTION_ID_TENSORS)
        fields = self._assert_load_error(
            _mutate_entry(self.r1_pkg, ps.SECTION_ID_RELOCS, offset=tensors_entry["offset"]),
            int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_RELOCS))

        # Duplicate section id.
        fields = self._assert_load_error(
            _mutate_entry(self.r1_pkg, ps.SECTION_ID_RELOCS, section_id=ps.SECTION_ID_TENSORS),
            int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertGreaterEqual(int(fields["diag_section"]), 1)

        # Unknown / reserved PLAN_DIRECTORY section ids; reserved entry flags.
        for bad_id in (0, 9, 0xFF00, 0xFFFF):
            fields = self._assert_load_error(
                _mutate_entry(self.r1_pkg, ps.SECTION_ID_RELOCS, section_id=bad_id),
                int(ps.LP_ERR_BAD_PACKAGE),
            )
            self.assertEqual(int(fields["diag_section"]), bad_id)
        self._assert_load_error(
            _mutate_entry(self.r1_pkg, ps.SECTION_ID_RELOCS, flags=2),
            int(ps.LP_ERR_BAD_PACKAGE),
        )

        # Missing required section (NAMES optional; remove TENSORS).
        raw_sections = {
            int(e["section_id"]): self.r1_parsed.sections[int(e["section_id"])]
            for e in entries
            if int(e["section_id"]) != int(ps.SECTION_ID_TENSORS)
        }
        pkg_missing = ps.build_v6_package(self.r1_parsed.plan, raw_sections=raw_sections)
        fields = self._assert_load_error(pkg_missing, int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(int(fields["diag_code"]), int(ps.LP_ERR_BAD_PACKAGE))

        # Plan cardinality 0 and 2.
        for count in (0, 2):
            pkg = ps.build_v6_package(self.r1_parsed.plan, exec_plan_count=count)
            fields = self._assert_load_error(pkg, int(ps.LP_ERR_PLAN_COUNT))
            self.assertEqual(int(fields["diag_expected"]), 1)
            self.assertEqual(int(fields["diag_actual"]), count)
        # Keep bounds calculation exercised.
        self.assertLess(dir_end, total_size)

    # Plan Semantics / Tile Loop / Template Hardening -------------------------------------------

    def test_09_plan_semantics_negatives(self) -> None:
        plan = self.r1_parsed.plan
        steps = list(plan.steps)
        # Unknown step kind.
        for bad_kind in (9, 42, 255):
            bad_plan = replace(plan, steps=(replace(steps[0], kind=bad_kind),) + tuple(steps[1:]))
            pkg = ps.build_v6_package(bad_plan)
            fields = self._assert_load_error(pkg, int(ps.LP_ERR_BAD_PLAN))
            self.assertEqual(int(fields["diag_step"]), 0)
            self.assertEqual(int(fields["diag_actual"]), bad_kind)
        # Unknown engine / payload kind.
        bad_engine = replace(plan, steps=(replace(steps[0], engine_id=250),) + tuple(steps[1:]))
        self._assert_load_error(ps.build_v6_package(bad_engine), int(ps.LP_ERR_BAD_PLAN))
        bad_payload = replace(plan, steps=(replace(steps[0], payload_kind=250),) + tuple(steps[1:]))
        self._assert_load_error(ps.build_v6_package(bad_payload), int(ps.LP_ERR_BAD_PLAN))

        # Waits forward reference and access conflict closure.
        buffers = (
            ps.BufferSlot(slot=0, owner_class=int(ps.BufferOwner.ARENA), copies=1, size=256, alignment=64),
        )
        acc_read = ps.Access(buffer_slot=0, mode=int(ps.AccessMode.READ), byte_offset=0, byte_len=64)
        acc_write = ps.Access(buffer_slot=0, mode=int(ps.AccessMode.WRITE), byte_offset=0, byte_len=64)

        def sync_step(waits=(), access=()):
            return ps.Step(
                kind=int(ps.StepKind.SYNC_RANGE),
                engine_id=int(ps.EngineId.SYNC),
                flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
                payload_kind=int(ps.PayloadKind.NONE),
                source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
                name_ref=int(ps.NAME_REF_NONE),
                waits_on=tuple(waits),
                access=tuple(access),
            )

        waits_bad = ps.Plan(
            buffers=buffers,
            steps=(sync_step(waits=(1,)), sync_step()),
        )
        fields = self._assert_load_error(ps.build_v6_package(waits_bad), int(ps.LP_ERR_BAD_PLAN))
        self.assertEqual(int(fields["diag_step"]), 0)

        conflict = ps.Plan(
            buffers=buffers,
            steps=(sync_step(access=(acc_read,)), sync_step(access=(acc_write,))),
        )
        fields = self._assert_load_error(ps.build_v6_package(conflict), int(ps.LP_ERR_BAD_PLAN))
        self.assertEqual(int(fields["diag_step"]), 1)

        # Well-formed pipe_depth > 0 -> UNSUPPORTED_OP; schema violation stays BAD_PLAN first.
        pkg_pipe = ps.build_v6_package(_pipeline_plan(pipe_depth=1, valid_loop=True))
        fields = self._assert_load_error(pkg_pipe, int(ps.LP_ERR_UNSUPPORTED_OP))
        self.assertEqual(int(fields["diag_step"]), 0)
        self.assertEqual(int(fields["diag_actual"]), 1)
        pkg_bad_loop = ps.build_v6_package(_pipeline_plan(pipe_depth=1, valid_loop=False))
        self._assert_load_error(pkg_bad_loop, int(ps.LP_ERR_BAD_PLAN))

        # Active tile_loop on non-COMPUTE_HW.
        non_hw_loop = ps.Plan(
            buffers=buffers,
            steps=(ps.Step(
                kind=int(ps.StepKind.SYNC_RANGE),
                engine_id=int(ps.EngineId.SYNC),
                flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
                payload_kind=int(ps.PayloadKind.NONE),
                source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
                name_ref=int(ps.NAME_REF_NONE),
                tile_loop=_pipeline_plan(pipe_depth=0).steps[0].tile_loop,
                template_offset=0,
                template_size=64,
            ),),
            templates=b"\x00" * 64,
        )
        self._assert_load_error(ps.build_v6_package(non_hw_loop), int(ps.LP_ERR_BAD_PLAN))

        # Hardening: non-COMPUTE_HW step owning templates (base validator accepts).
        non_hw_tpl = ps.Plan(
            steps=(sync_step(),),
            templates=b"\x00" * 64,
        )
        non_hw_tpl = replace(
            non_hw_tpl,
            steps=(replace(non_hw_tpl.steps[0], template_offset=0, template_size=64),),
        )
        fields = self._assert_load_error(ps.build_v6_package(non_hw_tpl), int(ps.LP_ERR_BAD_PLAN))
        self.assertEqual(int(fields["diag_step"]), 0)

        # Hardening: overlapping step template ranges.
        hw_inactive = ps.Step(
            kind=int(ps.StepKind.COMPUTE_HW),
            engine_id=int(ps.EngineId.TILE),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(ps.PayloadKind.NONE),
            source_op_index=int(ps.SOURCE_OP_INDEX_NONE),
            name_ref=int(ps.NAME_REF_NONE),
            template_offset=0,
            template_size=64,
        )
        overlap_tpl = ps.Plan(
            steps=(hw_inactive, hw_inactive),
            templates=b"\x00" * 64,
        )
        fields = self._assert_load_error(ps.build_v6_package(overlap_tpl), int(ps.LP_ERR_BAD_PLAN))
        self.assertEqual(int(fields["diag_step"]), 1)

        # Hardening: unknown template opcode / OP_SET_BASE ONCHIP space with no reloc.
        bad_tpl_words = [0] * 16
        bad_tpl_words[15] = 0xF << int(ps.LP_HW_TILE_DESC_OPCODE_SHIFT)
        bad_tpl = ps.Plan(steps=(hw_inactive,), templates=struct.pack("<16I", *bad_tpl_words))
        fields = self._assert_load_error(ps.build_v6_package(bad_tpl), int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(int(fields["diag_tile"]), 0)

        sb7_words = [0] * 16
        sb7_words[15] = int(pack_addr_space_cfg(
            op_space_id=7,
            desc_opcode=int(DescOpcode.OP_SET_BASE),
        ))
        sb7_plan = ps.Plan(steps=(hw_inactive,), templates=struct.pack("<16I", *sb7_words))
        self._assert_load_error(ps.build_v6_package(sb7_plan), int(ps.LP_ERR_BAD_PACKAGE))

    # Relocation Validation Negatives -----------------------------------------------------------

    def test_10_reloc_validation_negatives(self) -> None:
        plan = self.r1_parsed.plan
        relocs = tuple(plan.relocs)

        # Dangling: no step owns any template range, but relocs exist.
        no_owner_steps = tuple(
            replace(s, template_offset=0, template_size=0, tile_loop=ps.TileLoop())
            for s in plan.steps
        )
        dangling_plan = replace(plan, steps=no_owner_steps)
        fields = self._assert_load_error(ps.build_v6_package(dangling_plan), int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_RELOCS))

        # OOB target.
        oob_relocs = (replace(relocs[0], template_byte_offset=len(self.r1_parsed.templates)),) + relocs[1:]
        fields = self._assert_load_error(
            ps.build_v6_package(plan, relocs=oob_relocs),
            int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_RELOCS))

        # Duplicate/overlapping targets.
        dup_relocs = relocs + (relocs[0],)
        self._assert_load_error(ps.build_v6_package(plan, relocs=dup_relocs), int(ps.LP_ERR_BAD_PACKAGE))

        # Invalid allowed field offset / bad width / bo_slot / flags.
        stale = (replace(relocs[0], template_byte_offset=17),) + relocs[1:]
        self._assert_load_error(ps.build_v6_package(plan, relocs=stale), int(ps.LP_ERR_BAD_PACKAGE))
        width64_on_tile = (replace(relocs[0], width=64),) + relocs[1:]
        self._assert_load_error(ps.build_v6_package(plan, relocs=width64_on_tile), int(ps.LP_ERR_BAD_PACKAGE))
        bad_slot = (replace(relocs[0], bo_slot=99),) + relocs[1:]
        self._assert_load_error(ps.build_v6_package(plan, relocs=bad_slot), int(ps.LP_ERR_BAD_PACKAGE))
        bad_flags = (replace(relocs[0], flags=1),) + relocs[1:]
        self._assert_load_error(ps.build_v6_package(plan, relocs=bad_flags), int(ps.LP_ERR_BAD_PACKAGE))
        cross_boundary = (replace(relocs[0], template_byte_offset=62),) + relocs[1:]
        self._assert_load_error(ps.build_v6_package(plan, relocs=cross_boundary), int(ps.LP_ERR_BAD_PACKAGE))

        # Wire-level invalid width and nonzero padding with CRC/hash repair.
        reloc_entry = _entry_for(self.r1_pkg, ps.SECTION_ID_RELOCS)
        first_rel_off = 0
        width_bad = _mutate_section(
            self.r1_pkg,
            ps.SECTION_ID_RELOCS,
            first_rel_off + int(ps.LP_RELOC_OFFSET_WIDTH),
            bytes([16]),
        )
        self._assert_load_error(width_bad, int(ps.LP_ERR_BAD_PACKAGE))
        pad_bad = _mutate_section(
            self.r1_pkg,
            ps.SECTION_ID_RELOCS,
            first_rel_off + 6,
            b"\x01\x00",
        )
        self._assert_load_error(pad_bad, int(ps.LP_ERR_BAD_PACKAGE))

        # Width64 OP_SET_BASE with space_id=7 rejected at load.
        pkg_space7, _ = _build_binding_package(set_base_space=7, validate=False)
        fields = self._assert_load_error(pkg_space7, int(ps.LP_ERR_BAD_PACKAGE))
        self.assertEqual(int(fields["diag_section"]), int(ps.SECTION_ID_RELOCS))
        self.assertEqual(int(fields["diag_tile"]), 0)
        self.assertEqual(reloc_entry["size"], len(relocs) * int(ps.LP_RELOC_BYTES))

    # Tensor / Layout / Quant Hardening ---------------------------------------------------------

    def test_11_tensor_layout_quant_hardening_negatives(self) -> None:
        plan = self.r1_parsed.plan

        def expect_plan(plan_obj, max_expected_rc: int):
            return self._assert_load_error(
                ps.build_v6_package(plan_obj), int(max_expected_rc)
            )

        # Reserved flags / plan header flags.
        expect_plan(_plan_with_tensor(self.r1_parsed, 0, flags=1), int(ps.LP_ERR_BAD_PLAN))
        expect_plan(
            _plan_with_tensor(self.r1_parsed, 0, quant={"flags": 1}),
            int(ps.LP_ERR_BAD_PLAN),
        )
        span0 = self.r1_parsed.tensors[0].spans[0]
        expect_plan(
            _plan_with_tensor(self.r1_parsed, 0, spans=(replace(span0, flags=1),)),
            int(ps.LP_ERR_BAD_PLAN),
        )
        buffers = list(plan.buffers)
        buffers[0] = replace(buffers[0], flags=1)
        expect_plan(replace(plan, buffers=tuple(buffers)), int(ps.LP_ERR_BAD_PLAN))
        self._assert_load_error(
            ps.build_v6_package(plan, plan_flags=1), int(ps.LP_ERR_BAD_PLAN)
        )

        # Trailing dims/strides nonzero, invalid tails, row-stride/stride inconsistency.
        dims_bad = list(self.r1_parsed.tensors[0].dims)
        dims_bad[2] = 1
        expect_plan(_plan_with_tensor(self.r1_parsed, 0, dims=tuple(dims_bad)), int(ps.LP_ERR_BAD_PLAN))
        expect_plan(_plan_with_tensor(self.r1_parsed, 0, valid_m=2), int(ps.LP_ERR_BAD_PLAN))
        expect_plan(_plan_with_tensor(self.r1_parsed, 0, valid_n=25), int(ps.LP_ERR_BAD_PLAN))
        expect_plan(_plan_with_tensor(self.r1_parsed, 0, valid_n=0, valid_k=25), int(ps.LP_ERR_BAD_PLAN))
        expect_plan(_plan_with_tensor(self.r1_parsed, 0, row_stride_bytes=12), int(ps.LP_ERR_BAD_PLAN))
        expect_plan(
            _plan_with_tensor(
                self.r1_parsed,
                0,
                elem_strides=(12, 1, 0, 0, 0, 0),
                byte_strides=(24, 1, 0, 0, 0, 0),
            ),
            int(ps.LP_ERR_BAD_PLAN),
        )
        expect_plan(
            _plan_with_tensor(self.r1_parsed, 0, byte_strides=(12, 1, 0, 0, 0, 0)),
            int(ps.LP_ERR_BAD_PLAN),
        )
        expect_plan(_plan_with_tensor(self.r1_parsed, 0, offset_bytes=0xFFFF), int(ps.LP_ERR_BAD_PLAN))

        # Quant hardening: NONE with fields, sym nonzero zp, GROUP dtype, float quant,
        # per-channel scale end (resolve tensor roles by descriptor content).
        none_idx = next(
            i for i, t in enumerate(self.r1_parsed.tensors)
            if int(t.quant.mode) == int(ps.QuantMode.NONE)
        )
        sym_idx = next(
            i for i, t in enumerate(self.r1_parsed.tensors)
            if int(t.quant.mode) in (
                int(ps.QuantMode.PER_TENSOR_SYM), int(ps.QuantMode.PER_CHANNEL_SYM)
            )
        )
        per_ch_idx = next(
            i for i, t in enumerate(self.r1_parsed.tensors)
            if int(t.quant.mode) == int(ps.QuantMode.PER_CHANNEL_SYM)
        )
        expect_plan(
            _plan_with_tensor(self.r1_parsed, none_idx, quant={"scale_count": 1}),
            int(ps.LP_ERR_BAD_PLAN),
        )
        expect_plan(
            _plan_with_tensor(self.r1_parsed, none_idx, quant={"zero_point": 1}),
            int(ps.LP_ERR_BAD_PLAN),
        )
        expect_plan(
            _plan_with_tensor(self.r1_parsed, sym_idx, quant={"zero_point": 1}),
            int(ps.LP_ERR_BAD_PLAN),
        )
        expect_plan(
            _plan_with_tensor(
                self.r1_parsed,
                0,
                quant={
                    "mode": int(ps.QuantMode.GROUP_SYM),
                    "group_size": 16,
                    "scale_count": 1,
                },
            ),
            int(ps.LP_ERR_BAD_PLAN),
        )
        expect_plan(
            _plan_with_tensor(
                self.r1_parsed,
                0,
                dtype=int(DType.FP32),
                quant={"mode": int(ps.QuantMode.PER_TENSOR_AFFINE), "zero_point": 0},
            ),
            int(ps.LP_ERR_BAD_PLAN),
        )
        per_ch = self.r1_parsed.tensors[per_ch_idx]
        expect_plan(
            _plan_with_tensor(
                self.r1_parsed,
                per_ch_idx,
                quant={"scale_count": int(per_ch.dims[0]) + 1},
            ),
            int(ps.LP_ERR_BAD_PLAN),
        )
        constants_len = len(self.r1_parsed.constants)
        expect_plan(
            _plan_with_tensor(
                self.r1_parsed,
                per_ch_idx,
                quant={"zp_ref": constants_len - 1},
            ),
            int(ps.LP_ERR_BAD_PLAN),
        )

        # Layout-kind hardening: TILED_BLOCKED accepted per frozen contract with
        # structural span/offset/flags checks; dense-stride rules are waived for the
        # packed layout. ONCHIP requires >= 1 span.
        tiled_plan = _plan_with_tensor(
            self.r1_parsed,
            0,
            layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
            elem_strides=(7, 3, 0, 0, 0, 0),
            byte_strides=(9, 2, 0, 0, 0, 0),
            row_stride_bytes=5,
        )
        ps.validate_plan(tiled_plan)
        fields = self._run_probe(
            ps.build_v6_package(tiled_plan),
            expected_geometry=self.r1.hw_geometry,
            available_features=0,
            admission=(1 << 30, 1 << 30, 1 << 20, 0),
            expect_load_rc=0,
        )
        self.assertEqual(fields["load_rc"], "0")
        for label, changes in (
            ("span_flags", {"spans": (replace(span0, flags=1),)}),
            ("span_reserved", {"spans": (replace(span0, reserved=1),)}),
            ("span_oob", {"spans": (replace(span0, byte_len=0xFFFF),)}),
            ("offset_oob", {"offset_bytes": 0xFFFF}),
        ):
            with self.subTest(tiled_blocked=label):
                expect_plan(
                    _plan_with_tensor(
                        self.r1_parsed,
                        0,
                        layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
                        **changes,
                    ),
                    int(ps.LP_ERR_BAD_PLAN),
                )
        onchip_plan = _plan_with_tensor(
            self.r1_parsed, 0, layout_kind=int(ps.LayoutKind.ONCHIP)
        )
        ps.validate_plan(onchip_plan)
        self._run_probe(
            ps.build_v6_package(onchip_plan),
            expected_geometry=self.r1.hw_geometry,
            available_features=0,
            expect_load_rc=0,
        )
        expect_plan(
            _plan_with_tensor(
                self.r1_parsed,
                0,
                layout_kind=int(ps.LayoutKind.ONCHIP),
                spans=(),
                span_count=0,
            ),
            int(ps.LP_ERR_BAD_PLAN),
        )

        # Malformed spans (base validator): reserved, oob slot, size exceeds buffer.
        expect_plan(
            _plan_with_tensor(self.r1_parsed, 0, spans=(replace(span0, reserved=1),)),
            int(ps.LP_ERR_BAD_PLAN),
        )
        expect_plan(
            _plan_with_tensor(self.r1_parsed, 0, spans=(replace(span0, buffer_slot=99),)),
            int(ps.LP_ERR_BAD_PLAN),
        )
        expect_plan(
            _plan_with_tensor(self.r1_parsed, 0, spans=(replace(span0, byte_len=0xFFFF),)),
            int(ps.LP_ERR_BAD_PLAN),
        )

    # Geometry / Features / Admission -----------------------------------------------------------

    def test_12_geometry_field_mismatch_and_required_features(self) -> None:
        base = self.r1.hw_geometry
        field_changes = (
            ("tile_m", 32, int(ps.LP_HW_GEOMETRY_OFFSET_TILE_M)),
            ("tile_n", 32, int(ps.LP_HW_GEOMETRY_OFFSET_TILE_N)),
            ("tile_k", 32, int(ps.LP_HW_GEOMETRY_OFFSET_TILE_K)),
            ("simd_k", 4, int(ps.LP_HW_GEOMETRY_OFFSET_SIMD_K)),
            ("lanes_n", 4, int(ps.LP_HW_GEOMETRY_OFFSET_LANES_N)),
            ("dma_bus_width", 64, int(ps.LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH)),
            ("onchip_arena_bytes", 4096, int(ps.LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES)),
        )
        for name, value, offset in field_changes:
            with self.subTest(field=name):
                alt = ps.make_hw_geometry(
                    tile_m=value if name == "tile_m" else int(base.tile_m),
                    tile_n=value if name == "tile_n" else int(base.tile_n),
                    tile_k=value if name == "tile_k" else int(base.tile_k),
                    simd_k=value if name == "simd_k" else int(base.simd_k),
                    lanes_n=value if name == "lanes_n" else int(base.lanes_n),
                    dma_bus_width=value if name == "dma_bus_width" else int(base.dma_bus_width),
                    onchip_arena_bytes=value if name == "onchip_arena_bytes" else int(base.onchip_arena_bytes),
                )
                pkg = ps.build_v6_package(self.r1_parsed.plan, hw_geometry=alt)
                fields = self._assert_load_error(
                    pkg,
                    int(ps.LP_ERR_HW_CAPS_MISMATCH),
                    expected_geometry=base,
                )
                self.assertEqual(
                    int(fields["diag_field"]),
                    int(ps.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY) + offset,
                )
                self.assertEqual(int(fields["diag_expected"]), int(getattr(base, name)))
                self.assertEqual(int(fields["diag_actual"]), value)
                self.assertEqual(int(fields["diag_section"]), 0)
        # Matching geometry succeeds.
        self._run_probe(self.r1_pkg, expected_geometry=base, expect_load_rc=0)

        # Missing required feature bits -> HW_CAPS_MISMATCH with expected/actual.
        req = int(HWFeature.SPATIAL2D)
        pkg_req = ps.build_v6_package(self.r1_parsed.plan, required_features=req)
        fields = self._assert_load_error(
            pkg_req,
            int(ps.LP_ERR_HW_CAPS_MISMATCH),
            expected_geometry=base,
            available_features=0,
        )
        self.assertEqual(int(fields["diag_expected"]), req)
        self.assertEqual(int(fields["diag_actual"]), 0)
        self.assertEqual(
            int(fields["diag_field"]),
            int(ps.LP_PKG_V6_HEADER_OFFSET_REQUIRED_FEATURES),
        )
        # Satisfied required feature bit succeeds.
        self._run_probe(
            pkg_req,
            expected_geometry=base,
            available_features=req,
            expect_load_rc=0,
        )

    def test_13_admission_oom_and_onchip(self) -> None:
        # Model resident requirement follows loader formula (WEIGHTS/CONSTANT buffers
        # plus templates + relocation table).
        req = _expected_model_resident_bytes(self.r1_parsed)
        fields = self._run_probe(
            self.r1_pkg,
            expected_geometry=self.r1.hw_geometry,
            admission=(req - 1, 1 << 30, 1 << 20, int(getattr(ps, 'LP_ERR_NO_MEM', -20))),
        )
        self.assertEqual(int(fields["admission_rc"]), int(getattr(ps, 'LP_ERR_NO_MEM', -20)))
        self.assertEqual(int(fields["admission_diag_code"]), int(getattr(ps, 'LP_ERR_NO_MEM', -20)))
        self.assertEqual(int(fields["admission_diag_section"]), int(ps.SECTION_ID_BUFFERS))
        self.assertEqual(int(fields["admission_diag_required_bytes"]), req)
        self.assertEqual(int(fields["admission_diag_available_bytes"]), req - 1)

        fields = self._run_probe(
            self.r1_pkg,
            expected_geometry=self.r1.hw_geometry,
            admission=(1 << 30, req - 1, 1 << 20, int(getattr(ps, 'LP_ERR_NO_MEM', -20))),
        )
        self.assertEqual(int(fields["admission_diag_available_bytes"]), req - 1)
        # Boundary equality succeeds.
        self._run_probe(
            self.r1_pkg,
            expected_geometry=self.r1.hw_geometry,
            admission=(req, req, 0, 0),
        )

        # On-chip requirement from plan header -> ARENA_TOO_SMALL with numbers.
        pkg_onchip = ps.build_v6_package(self.r1_parsed.plan, total_onchip_bytes=4096)
        fields = self._run_probe(
            pkg_onchip,
            expected_geometry=self.r1.hw_geometry,
            admission=(1 << 30, 1 << 30, 2048, int(ps.LP_ERR_ARENA_TOO_SMALL)),
        )
        self.assertEqual(int(fields["admission_rc"]), int(ps.LP_ERR_ARENA_TOO_SMALL))
        self.assertEqual(int(fields["admission_diag_code"]), int(ps.LP_ERR_ARENA_TOO_SMALL))
        self.assertEqual(int(fields["admission_diag_required_onchip"]), 4096)
        self.assertEqual(int(fields["admission_diag_available_onchip"]), 2048)
        views = self._views(fields)
        self.assertEqual(views[15], 4096)
        self._run_probe(
            pkg_onchip,
            expected_geometry=self.r1.hw_geometry,
            admission=(1 << 30, 1 << 30, 4096, 0),
        )

    # Binding / Relocation Apply Negatives ------------------------------------------------------

    def test_14_binding_apply_negatives(self) -> None:
        base_bindings = _r1_bindings()

        # Missing/truncated bindings and invalid binding records.
        fields = self._run_probe(
            self.r1_pkg,
            expected_geometry=self.r1.hw_geometry,
            bindings=base_bindings[:3],
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(int(fields["apply_rc"]), int(ps.LP_ERR_BAD_PACKAGE))
        bad_valid = list(base_bindings)
        bad_valid[0] = (0,) + tuple(bad_valid[0][1:])
        fields = self._run_probe(
            self.r1_pkg,
            expected_geometry=self.r1.hw_geometry,
            bindings=bad_valid,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(int(fields["apply_diag_section"]), int(ps.SECTION_ID_RELOCS))

        # Width32 space mismatch (input slot bound to OUTPUT).
        wrong_space = list(base_bindings)
        wrong_space[0] = (1, int(AddrSpaceID.OUTPUT), wrong_space[0][2], wrong_space[0][3])
        fields = self._run_probe(
            self.r1_pkg,
            expected_geometry=self.r1.hw_geometry,
            bindings=wrong_space,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(
            int(fields["apply_diag_expected"]),
            int(AddrSpaceID.INPUT),
        )
        self.assertEqual(
            int(fields["apply_diag_actual"]),
            int(AddrSpaceID.OUTPUT),
        )

        # Binding space id > 7.
        invalid_space = list(base_bindings)
        invalid_space[0] = (1, 8, invalid_space[0][2], invalid_space[0][3])
        self._run_probe(
            self.r1_pkg,
            expected_geometry=self.r1.hw_geometry,
            bindings=invalid_space,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )

        # Width32 overflow (>32-bit / uint64 overflow) via synthetic reloc with offset 0x20.
        pkg, parsed = _build_binding_package()
        assert parsed is not None
        synth_bindings = _synthetic_binding_bindings()
        synth_overflow = list(synth_bindings)
        synth_overflow[0] = (1, int(AddrSpaceID.INPUT), 0, 0xFFFFFFF0)
        self._run_probe(
            pkg,
            expected_geometry=self.r1.hw_geometry,
            bindings=synth_overflow,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )
        synth_u64_overflow = list(synth_bindings)
        synth_u64_overflow[0] = (1, int(AddrSpaceID.INPUT), 0, 0xFFFFFFFFFFFFFFF0)
        self._run_probe(
            pkg,
            expected_geometry=self.r1.hw_geometry,
            bindings=synth_u64_overflow,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )

        # Width64 OP_SET_BASE space mismatch / ONCHIP binding / BASE_PLUS_OFFSET overflow.
        pkg_sb, parsed_sb = _build_binding_package()
        assert parsed_sb is not None
        sb_bindings = _synthetic_binding_bindings()
        wrong_sb_space = list(sb_bindings)
        wrong_sb_space[1] = (1, int(AddrSpaceID.INPUT), wrong_sb_space[1][2], wrong_sb_space[1][3])
        fields = self._run_probe(
            pkg_sb,
            expected_geometry=self.r1.hw_geometry,
            bindings=wrong_sb_space,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(
            int(fields["apply_diag_expected"]),
            int(AddrSpaceID.WEIGHTS),
        )
        self.assertEqual(
            int(fields["apply_diag_actual"]),
            int(AddrSpaceID.INPUT),
        )
        onchip_binding = list(sb_bindings)
        onchip_binding[1] = (1, int(AddrSpaceID.ONCHIP), onchip_binding[1][2], onchip_binding[1][3])
        self._run_probe(
            pkg_sb,
            expected_geometry=self.r1.hw_geometry,
            bindings=onchip_binding,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )
        pkg_overflow, _ = _build_binding_package(
            width64_kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
            width64_bo_offset=0x1000,
        )
        ov_bindings = _synthetic_binding_bindings()
        ov_bindings[1] = (1, int(AddrSpaceID.WEIGHTS), 0xFFFFFFFFFFFFFF00, ov_bindings[1][3])
        self._run_probe(
            pkg_overflow,
            expected_geometry=self.r1.hw_geometry,
            bindings=ov_bindings,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )

        # OP_SET_BASE precedence (SET_BASE template after TILE).
        pkg_prec, parsed_prec = _build_binding_package(set_base_first=False)
        assert parsed_prec is not None
        prec_bindings = _synthetic_binding_bindings()
        fields = self._run_probe(
            pkg_prec,
            expected_geometry=self.r1.hw_geometry,
            bindings=prec_bindings,
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )
        self.assertEqual(int(fields["apply_diag_expected"]), 1)
        self.assertEqual(int(fields["apply_diag_actual"]), 0)

        # in2_base / in2_stride template-space mismatch against bound slot space.
        pkg_lut_raw, _ = _build_binding_package(lut_space=int(AddrSpaceID.RAW))
        self._run_probe(
            pkg_lut_raw,
            expected_geometry=self.r1.hw_geometry,
            bindings=_synthetic_binding_bindings(),
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )
        pkg_in2_bad, _ = _build_binding_package(in2_space=int(AddrSpaceID.OUTPUT))
        self._run_probe(
            pkg_in2_bad,
            expected_geometry=self.r1.hw_geometry,
            bindings=_synthetic_binding_bindings(),
            expect_apply_rc=int(ps.LP_ERR_BAD_PACKAGE),
        )


if __name__ == "__main__":
    unittest.main()
