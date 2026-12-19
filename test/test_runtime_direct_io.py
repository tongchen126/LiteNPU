#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""MF-15 runtime def-use/liveness direct-IO eligibility tests.

Covers:
  * pure freestanding def-use/liveness analyzer over synthetic v6 plan fixture
    bundles: arena-reuse disjoint liveness positive, aliased inputs/outputs,
    GATHER/norm/pointwise/transpose first/last families, masked/padded/tail
    output, prepack/strided/quant/xform/alignment deterministic rejections,
    unsupported layouts, and conservative unsafe overlap rejection;
  * integrated session zero-copy external-BO paths on mock backend using real
    compiled packages + GoldenTileEmulator 0-ULP references: direct RAW GEMM,
    GATHER-first INT32-input model, unaligned-N head with padded output rows,
    async wait path, and misaligned physical-address fallback (no over-claim);
  * all C sources resolved from `driver/sources.mk`; artifacts under relative
    build directory (`build/refactor/P5/RT2_MF15/`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import unittest

import numpy as np
import onnx
from onnx import helper

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness import OnnxQDQGraphBuilder


WORK_ROOT = get_build_dir("refactor", "P5", "RT2_MF15")
FIXTURE_ROOT = WORK_ROOT / "fixtures"

_LNFX_MAGIC = 0x58464E4C  # "LNFX" little-endian
_LNFX_VERSION = 1
_HDR_WORDS = 10
_HDR_FMT = "<10I"

_SCENARIO_PLAN = "plan"
_SCENARIO_VIEW_OK = "view_ok"
_SCENARIO_VIEW_STRICT = "view_strict"
_SCENARIO_VIEW_UNALIGNED = "view_unaligned"
_SCENARIO_VIEW_STRIDED = "view_strided"
_SCENARIO_VIEW_QUANT = "view_quant"
_SCENARIO_VIEW_XFORM = "view_xform"
_SCENARIO_VIEW_MISSING_PHYS = "view_missing_phys"
_SCENARIO_VIEW_DTYPE = "view_dtype"
_SCENARIO_VIEW_EXT_PHYS = "view_ext_phys"


def _load_liveness_enum(prefix: str) -> dict[str, int]:
    header = Path(get_driver_internal_include_dir()) / "litenpu_liveness.h"
    text = header.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    next_val = 0
    for line in text.splitlines():
        m = re.search(rf"\b({prefix}[A-Z0-9_]+)(?:\s*=\s*([0-9]+))?\s*,", line)
        if not m:
            continue
        name = m.group(1)
        if m.group(2) is not None:
            next_val = int(m.group(2))
        out[name] = next_val
        next_val += 1
    if not out:
        raise RuntimeError(f"cannot parse {prefix} enum from {header}")
    return out


_REASON_ENUM = _load_liveness_enum("LITENPU_LIVENESS_REASON_")
_FAMILY_ENUM = _load_liveness_enum("LITENPU_LIVENESS_FAMILY_")
_FLAG_ELIGIBLE = 1 << 0
_FLAG_PADDED_ROW = 1 << 7
_FLAG_CANONICALIZE = 1 << 8
_FLAG_PREPACK = 1 << 9


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    """Resolve C source paths listed under ``var_name`` in `driver/sources.mk`."""
    if not manifest_path.is_file():
        raise RuntimeError(f"canonical driver source manifest missing: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise RuntimeError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_*]+\.c", match.group(1))
    if not rels:
        raise RuntimeError(f"{var_name} lists no C sources in canonical driver/sources.mk")
    paths: list[Path] = []
    seen: set[Path] = set()
    for rel in rels:
        candidates = (
            sorted(manifest_path.parent.glob(rel)) if "*" in rel else [manifest_path.parent / rel]
        )
        for path in candidates:
            if path not in seen:
                seen.add(path)
                paths.append(path)
    if not paths:
        raise RuntimeError(f"{var_name} resolved no C sources in canonical driver/sources.mk")
    return paths


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        resolved = shutil.which(cc)
        if resolved is None:
            raise RuntimeError(f"CC={cc!r} not found (no silent skip)")
        return resolved
    gcc = shutil.which("gcc")
    if gcc is None:
        raise RuntimeError("Host C compiler (CC / gcc) required (no silent skip)")
    return gcc


def _compile_probe(work: Path, src_text: str) -> Path:
    cc = _find_cc()
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    kernel_inc = Path(get_driver_dir()) / "kernel" / "include"
    manifest = Path(get_driver_dir()) / "sources.mk"
    env = get_tool_env(include_vivado=False)

    common_srcs = _manifest_source_paths(manifest, "LITENPU_DRIVER_COMMON_SRCS")
    backend_srcs = (
        _manifest_source_paths(manifest, "LITENPU_DRIVER_BACKEND_PROD_SRCS")
        + _manifest_source_paths(manifest, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )
    src = work / "direct_io_probe.c"
    src.write_text(src_text, encoding="utf-8")
    obj_dir = work / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)

    base_flags = [
        "-D_FILE_OFFSET_BITS=64",
        "-D_DEFAULT_SOURCE",
        "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_ENABLE_MOCK_BACKEND=1",
        "-DLITENPU_LINK_LINUX_BACKENDS",
        "-O0",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc_dir}",
        f"-I{int_dir}",
        f"-I{com_dir}",
        f"-I{bak_dir}",
        f"-I{kernel_inc}",
    ]

    jobs: list[tuple[Path, Path, list[str]]] = []
    for path in [src, *common_srcs, *backend_srcs]:
        is_backend = path.parent.resolve() == bak_dir.resolve()
        std = "-std=gnu99" if is_backend else "-std=c99"
        obj = obj_dir / f"{path.parent.name}_{path.stem}.o"
        jobs.append((path, obj, [cc, std, *base_flags, "-c", str(path), "-o", str(obj)]))

    def _run(job: tuple[Path, Path, list[str]]) -> tuple[Path, subprocess.CompletedProcess[str]]:
        path, _obj, argv = job
        proc = subprocess.run(
            argv,
            cwd=str(Path(__file__).resolve().parent.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return path, proc

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run, jobs))
    for path, proc in results:
        if proc.returncode != 0:
            raise RuntimeError(f"Compile failed for {path.name}:\n{proc.stdout}{proc.stderr}")

    objs = [str(obj) for _path, obj, _argv in jobs]
    out = work / "direct_io_probe"
    proc = subprocess.run(
        [cc, "-O0", "-pthread", *objs, "-lm", "-o", str(out)],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Link failed:\n{proc.stdout}{proc.stderr}")
    return out


# Synthetic Plan Fixture Construction -----------------------------------------------------------

def _buffer_slots(sizes: dict[int, int] | None = None) -> tuple[ps.BufferSlot, ...]:
    default_sizes = {
        0: 128,
        1: 64,
        2: 64,
        3: 512,
        4: 512,
        5: 512,
    }
    if sizes:
        default_sizes.update(sizes)
    owners = (
        int(ps.BufferOwner.INPUT),
        int(ps.BufferOwner.WEIGHTS),
        int(ps.BufferOwner.CONSTANT),
        int(ps.BufferOwner.CONSTANT),
        int(ps.BufferOwner.ARENA),
        int(ps.BufferOwner.OUTPUT),
    )
    return tuple(
        ps.BufferSlot(
            slot=slot,
            flags=0,
            owner_class=owners[slot],
            copies=1,
            size=int(default_sizes[slot]),
            alignment=64,
            reserved0=0,
            reserved1=0,
        )
        for slot in range(6)
    )


def _tensor_desc(
    *,
    slot: int,
    offset: int,
    byte_len: int,
    dtype: int = int(DType.INT8),
    rows: int = 4,
    cols: int = 16,
    row_stride: int = 16,
    layout_kind: int = int(ps.LayoutKind.RAW),
) -> ps.TensorDesc:
    elem_bytes = 1 if dtype in (int(DType.INT8), int(DType.UINT8)) else 4
    return ps.TensorDesc(
        addr=0,
        offset_bytes=int(offset),
        row_stride_bytes=int(row_stride),
        valid_m=int(rows),
        valid_n=int(cols),
        valid_k=int(cols),
        dtype=int(dtype),
        layout_kind=int(layout_kind),
        ndim=2,
        span_count=1,
        quant=ps.QuantDesc(),
        flags=0,
        source_op_index=0,
        name_ref=0,
        dims=(int(rows), int(cols), 0, 0, 0, 0),
        elem_strides=(int(cols), 1, 0, 0, 0, 0),
        byte_strides=(int(row_stride), int(elem_bytes), 0, 0, 0, 0),
        spans=(
            ps.MemorySpan(
                buffer_slot=int(slot),
                flags=0,
                byte_offset=int(offset),
                byte_len=int(byte_len),
                reserved=0,
            ),
        ),
    )


def _io_rec(
    direction: int | str,
    *,
    dtype: int = int(DType.INT8),
    ndim: int = 2,
    shape: tuple[int, ...] = (4, 16),
    arena_offset: int = 0,
    byte_size: int = 64,
    row_stride: int = 16,
    layout: int = 0,
    prepack_kind: int = 0,
    name: str = "io",
) -> pp.V6IoRecord:
    shape4 = list(shape[:4]) + [1] * (4 - len(shape[:4]))
    if isinstance(direction, str):
        direction = {"INPUT": 0, "OUTPUT": 1, "STATE_INOUT": 2}[direction]
    return pp.V6IoRecord(
        direction=int(direction),
        dtype=dtype,
        zp=0,
        ndim=ndim,
        arena_offset=arena_offset,
        byte_size=byte_size,
        row_stride_bytes=row_stride,
        scale=1.0,
        shape0=shape4[0],
        shape1=shape4[1],
        shape2=shape4[2],
        shape3=shape4[3],
        name=name,
        layout=layout,
        prepack_kind=prepack_kind,
        prepack_pad_value=0,
        prepack_flags=0,
    )


def _op_record(op_type: int, *, dtype: int = int(DType.INT8)) -> pp.OpRecord:
    return pp.OpRecord(
        op_type=int(op_type),
        in_dtype=int(dtype),
        w_dtype=int(DType.INT8),
        out_dtype=int(dtype),
        layer_flags=1,
        clamp_min=-128,
        clamp_max=127,
    )


@dataclass(frozen=True)
class _StepSpec:
    kind: int
    engine_id: int
    op_type: int
    accesses: tuple[tuple[int, int, int, int], ...]  # (slot, mode, offset, len)


def _write_liveness_fixture(
    path: Path,
    *,
    io_records: tuple[pp.V6IoRecord, ...],
    tensors: tuple[ps.TensorDesc, ...],
    steps: tuple[_StepSpec, ...],
    buffers: tuple[ps.BufferSlot, ...] | None = None,
) -> Path:
    buffers_t = buffers if buffers is not None else _buffer_slots()
    op_records = pp.pack_op_records(
        tuple(_op_record(s.op_type, dtype=int(DType.INT8)) for s in steps)
    )
    io_bytes = pp.pack_v6_io_records(io_records)
    constants, c_header = pp.build_constants_image(
        op_records=op_records,
        io_records=io_bytes,
    )
    op_off = int(c_header.op_records_offset)

    accesses_raw = bytearray()
    steps_raw = bytearray()
    for idx, spec in enumerate(steps):
        access_off = len(accesses_raw) // ps.LP_ACCESS_BYTES
        for slot, mode, off, length in spec.accesses:
            access = ps.Access(
                buffer_slot=int(slot),
                mode=int(mode),
                flags=0,
                byte_offset=int(off),
                byte_len=int(length),
                reserved=0,
            )
            accesses_raw += access.pack()
        step = ps.Step(
            kind=int(spec.kind),
            engine_id=int(spec.engine_id),
            flags=int(ps.LP_STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(ps.PayloadKind.NONE),
            source_op_index=0,
            name_ref=0,
            waits_on=(),
            access=(),
            payload_offset=int(op_off + idx * pp.OP_RECORD_BYTES),
            payload_size=int(pp.OP_RECORD_BYTES),
            template_offset=0,
            template_size=0,
            tile_loop=ps.TileLoop(),
            reserved=0,
        )
        steps_raw += step.pack(
            waits_offset=0,
            waits_count=0,
            access_offset=access_off,
            access_count=len(spec.accesses),
            stage_offset=0,
            stage_count=0,
        )

    tensors_raw = b"".join(t.pack() for t in tensors)
    buffers_raw = b"".join(b.pack() for b in buffers_t)
    accesses_bytes = bytes(accesses_raw)
    steps_bytes = bytes(steps_raw)
    header = struct.pack(
        _HDR_FMT,
        _LNFX_MAGIC,
        _LNFX_VERSION,
        len(tensors),
        len(steps),
        len(accesses_bytes) // ps.LP_ACCESS_BYTES,
        0,  # stage_count
        len(buffers_t),
        0,  # waits_count
        len(constants),
        len(io_records),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        header
        + tensors_raw
        + steps_bytes
        + accesses_bytes
        + buffers_raw
        + constants
    )
    return path


def _read_mode(name: str) -> int:
    return int(getattr(ps.AccessMode, name))


def _kind(name: str) -> int:
    return int(getattr(ps.StepKind, name))


def _engine(name: str) -> int:
    return int(getattr(ps.EngineId, name))


def _op(name: str) -> int:
    return int(getattr(OpType, name))


def _build_synthetic_fixtures(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    read = _read_mode("READ")
    write = _read_mode("WRITE")
    rw = _read_mode("RW")
    hw = _kind("COMPUTE_HW")
    engine_tile = _engine("TILE")
    engine_norm = _engine("NORM_REDUCE")
    engine_pw = _engine("POINTWISE")
    engine_dma = _engine("DMA2D")
    engine_tr = _engine("TRANSPOSE")

    fixtures: dict[str, Path] = {}

    # 1. Arena-reuse liveness positive: input initial value read before later
    #    activation write reuses slot0, then reads the reused value; output
    #    producer is GATHER (first/last op family positive).
    fixtures["arena_reuse_gather"] = _write_liveness_fixture(
        root / "arena_reuse_gather.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, byte_size=64, name="out"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_dma, op_type=_op("GATHER"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
            _StepSpec(
                kind=hw, engine_id=engine_pw, op_type=_op("ELEMWISE_ADD"),
                accesses=((0, write, 0, 64),),
            ),
            _StepSpec(
                kind=hw, engine_id=engine_pw, op_type=_op("ELEMWISE_ADD"),
                accesses=((0, read, 0, 64),),
            ),
        ),
    )

    # 2. Output arena-reuse positive: earlier LN writes a partial prefix of the
    #    output span; later final producer overwrites the full output span.
    fixtures["output_reuse_norm"] = _write_liveness_fixture(
        root / "output_reuse_norm.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, byte_size=64, name="out"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=32, rows=2, cols=16),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_norm, op_type=_op("LAYERNORM"),
                accesses=((0, read, 0, 64), (5, write, 0, 32)),
            ),
            _StepSpec(
                kind=hw, engine_id=engine_norm, op_type=_op("RMSNORM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 3. Aliased inputs (exact same plan span) -> deterministic rejection.
    fixtures["aliased_inputs"] = _write_liveness_fixture(
        root / "aliased_inputs.lnfx",
        io_records=(
            _io_rec("INPUT", name="a", byte_size=64),
            _io_rec("INPUT", arena_offset=0, name="b", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="out", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 4. Aliased outputs (exact same output span) + partial overlap outputs.
    fixtures["aliased_outputs"] = _write_liveness_fixture(
        root / "aliased_outputs.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="o0", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="o1", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )
    fixtures["partial_overlap_outputs"] = _write_liveness_fixture(
        root / "partial_overlap_outputs.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="o0", byte_size=64),
            _io_rec("OUTPUT", arena_offset=32, name="o1", byte_size=32),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=32, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 5. Disjoint multi-output positive (two output spans).
    fixtures["multi_output_disjoint"] = _write_liveness_fixture(
        root / "multi_output_disjoint.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="o0", byte_size=64),
            _io_rec("OUTPUT", arena_offset=64, name="o1", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=64, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=(
                    (0, read, 0, 64),
                    (5, write, 0, 64),
                    (5, write, 64, 64),
                ),
            ),
        ),
    )

    # 6. Unsafe foreign overwrite of output after producer + never written +
    #    read-before-write.
    fixtures["output_foreign_overwrite"] = _write_liveness_fixture(
        root / "output_foreign_overwrite.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="out", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=32, rows=2, cols=16),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
            _StepSpec(
                kind=hw, engine_id=engine_pw, op_type=_op("ELEMWISE_ADD"),
                accesses=((5, write, 0, 32),),
            ),
        ),
    )
    fixtures["output_never_written"] = _write_liveness_fixture(
        root / "output_never_written.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="out", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64),),
            ),
        ),
    )
    fixtures["output_read_before_write"] = _write_liveness_fixture(
        root / "output_read_before_write.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="out", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, read, 0, 64)),
            ),
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 7. Padded/unaligned-head output (logical 40B inside 64B span, row stride 16)
    #    plus prepack input view case.
    fixtures["padded_output"] = _write_liveness_fixture(
        root / "padded_output.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec(
                "OUTPUT", arena_offset=0, byte_size=40, row_stride=16,
                shape=(2, 10), name="out",
            ),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(
                slot=5, offset=0, byte_len=64, rows=2, cols=10, row_stride=16,
                layout_kind=int(ps.LayoutKind.PADDED_ROW),
            ),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )
    fixtures["prepack_input"] = _write_liveness_fixture(
        root / "prepack_input.lnfx",
        io_records=(
            _io_rec(
                "INPUT", arena_offset=0, byte_size=64, row_stride=16,
                prepack_kind=1, name="in",
            ),
            _io_rec("OUTPUT", arena_offset=0, byte_size=64, name="out"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 8. First/last op family support matrix: norm, pointwise, transpose, gather.
    for tag, engine_id, op_type, step_kind in (
        ("norm", engine_norm, _op("LAYERNORM"), hw),
        ("pointwise", engine_pw, _op("ELEMWISE_ADD"), hw),
        ("transpose", engine_tr, _op("TRANSPOSE_2D"), hw),
        ("gather", engine_dma, _op("GATHER"), hw),
    ):
        fixtures[f"family_{tag}"] = _write_liveness_fixture(
            root / f"family_{tag}.lnfx",
            io_records=(
                _io_rec("INPUT", name="in", byte_size=64),
                _io_rec("OUTPUT", arena_offset=0, name="out", byte_size=64),
            ),
            tensors=(
                _tensor_desc(slot=0, offset=0, byte_len=64),
                _tensor_desc(slot=5, offset=0, byte_len=64),
            ),
            steps=(
                _StepSpec(
                    kind=step_kind, engine_id=engine_id, op_type=op_type,
                    accesses=((0, read, 0, 64), (5, write, 0, 64)),
                ),
            ),
        )

    # 9. Unsupported layouts: TILED_BLOCKED and ONCHIP output tensors.
    fixtures["layout_tiled"] = _write_liveness_fixture(
        root / "layout_tiled.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="out", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(
                slot=5, offset=0, byte_len=64,
                layout_kind=int(ps.LayoutKind.TILED_BLOCKED),
            ),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )
    fixtures["layout_onchip"] = _write_liveness_fixture(
        root / "layout_onchip.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="out", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(
                slot=5, offset=0, byte_len=64,
                layout_kind=int(ps.LayoutKind.ONCHIP),
            ),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 10. RW step still legally defines output (write/read containment); also
    #     input/output in/out alias scenario (output shares slot0 span).
    fixtures["in_out_alias"] = _write_liveness_fixture(
        root / "in_out_alias.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec("OUTPUT", arena_offset=0, name="out", byte_size=64),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (0, write, 0, 64)),
            ),
        ),
    )

    # 11. Complex interval capacity conservative rejection: >32 disjoint
    #     foreign writes across output logical range cannot be represented.
    foreign_writes = tuple(
        (5, write, i * 16, 8) for i in range(40)
    )
    fixtures["complex_liveness"] = _write_liveness_fixture(
        root / "complex_liveness.lnfx",
        io_records=(
            _io_rec("INPUT", name="in", byte_size=64),
            _io_rec(
                "OUTPUT", arena_offset=0, byte_size=560, row_stride=16,
                shape=(35, 16), name="out",
            ),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=576, rows=4, cols=16, row_stride=16),
        ),
        buffers=_buffer_slots({5: 1024}),
        steps=(
            _StepSpec(
                kind=hw, engine_id=engine_tile, op_type=_op("GEMM"),
                accesses=((0, read, 0, 64), (5, write, 0, 576)),
            ),
            _StepSpec(
                kind=hw, engine_id=engine_pw, op_type=_op("ELEMWISE_ADD"),
                accesses=foreign_writes,
            ),
        ),
    )
    return fixtures


@dataclass
class _CompiledFixture:
    name: str
    pkg: Path
    in_bytes: Path
    exp_bytes: Path
    in_size: int
    out_size: int


def _compile_real_fixtures(root: Path) -> dict[str, _CompiledFixture]:
    cfg = HardwareConfig(features=HWFeature.FULL)
    out: dict[str, _CompiledFixture] = {}
    root.mkdir(parents=True, exist_ok=True)

    # Direct RAW GEMM (INT8 contiguous input/output; 64B aligned zero-copy path).
    rng = np.random.default_rng(20261216)
    b = OnnxQDQGraphBuilder("rt_mf15_direct_gemm", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -2)
    y = b.linear(rng, x, "fc", 16, 16, act="relu")
    m = b.finalize("X", (1, 8, 16), y, (1, 8, 16))
    comp = compile_onnx_to_package(m, hw_config=cfg)
    in_arr = rng.integers(-128, 127, size=128, dtype=np.int16).astype(np.int8)
    exp = np.asarray(GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(in_arr)).reshape(-1).astype(np.int8)
    pkg_p = root / "direct_gemm_pkg.bin"
    in_p = root / "direct_gemm_in.bin"
    exp_p = root / "direct_gemm_exp.bin"
    pkg_p.write_bytes(comp.pkg_bytes)
    in_p.write_bytes(in_arr.tobytes())
    exp_p.write_bytes(exp.tobytes())
    out["direct_gemm"] = _CompiledFixture(
        "direct_gemm", pkg_p, in_p, exp_p, int(in_arr.nbytes), int(exp.nbytes)
    )

    # Unaligned-N head with padded output rows (logical 20B, span 64B,
    # row_stride 16B) to exercise padded/tail canonicalization + 64B align.
    rng = np.random.default_rng(20261217)
    b = OnnxQDQGraphBuilder("rt_mf15_unaligned_head", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, 0)
    y = b.linear(rng, x, "fc", 16, 10, act="relu")
    m = b.finalize("X", (1, 2, 16), y, (1, 2, 10))
    comp = compile_onnx_to_package(m, hw_config=cfg)
    in_arr = rng.integers(-128, 127, size=32, dtype=np.int16).astype(np.int8)
    exp = np.asarray(GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(in_arr)).reshape(-1).astype(np.int8)
    pkg_p = root / "unaligned_head_pkg.bin"
    in_p = root / "unaligned_head_in.bin"
    exp_p = root / "unaligned_head_exp.bin"
    pkg_p.write_bytes(comp.pkg_bytes)
    in_p.write_bytes(in_arr.tobytes())
    exp_p.write_bytes(exp.tobytes())
    out["unaligned_head"] = _CompiledFixture(
        "unaligned_head", pkg_p, in_p, exp_p, int(in_arr.nbytes), int(exp.nbytes)
    )

    # GATHER-first INT32-input embedding lookup (pure single HW step).
    rng = np.random.default_rng(20261218)
    b = OnnxQDQGraphBuilder("rt_mf15_gather_first", act_dtype=DType.INT8)
    emb = b.embedding_gather(rng, "input_ids", "tok_emb", 8, 16, scale=0.035)
    m = b.finalize_with_elem_types(
        "input_ids", (1, 4), onnx.TensorProto.INT32, emb, (1, 4, 16),
        output_elem_type=onnx.TensorProto.FLOAT,
    )
    comp = compile_onnx_to_package(m, hw_config=cfg)
    idx = np.array([[0, 3, 7, 1]], dtype=np.int32)
    exp = np.asarray(GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(idx)).reshape(-1).astype(np.int8)
    pkg_p = root / "gather_first_pkg.bin"
    in_p = root / "gather_first_in.bin"
    exp_p = root / "gather_first_exp.bin"
    pkg_p.write_bytes(comp.pkg_bytes)
    in_p.write_bytes(idx.tobytes())
    exp_p.write_bytes(exp.tobytes())
    out["gather_first"] = _CompiledFixture(
        "gather_first", pkg_p, in_p, exp_p, int(idx.nbytes), int(exp.nbytes)
    )
    return out


_HARNESS_C = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_exec_core.h"
#include "litenpu_liveness.h"

#define PROBE_OK                    0
#define PROBE_USAGE                 2
#define PROBE_ZERO                  0u
#define PROBE_ONE                   1u
#define PROBE_TWO                   2u
#define PROBE_THREE                 3u
#define PROBE_FOUR                  4u
#define PROBE_U32_BYTES             sizeof(uint32_t)
#define PROBE_LNFX_HDR_WORDS        10u
#define PROBE_LNFX_HDR_BYTES        (PROBE_LNFX_HDR_WORDS * PROBE_U32_BYTES)
#define PROBE_WORD_MAGIC            0u
#define PROBE_WORD_VERSION          1u
#define PROBE_WORD_TENSORS          2u
#define PROBE_WORD_STEPS            3u
#define PROBE_WORD_ACCESSES         4u
#define PROBE_WORD_STAGES           5u
#define PROBE_WORD_BUFFERS          6u
#define PROBE_WORD_WAITS            7u
#define PROBE_WORD_CONSTANTS        8u
#define PROBE_WORD_NUM_IO           9u
#define PROBE_LNFX_MAGIC            0x58464E4Cu
#define PROBE_LNFX_VERSION          1u
#define PROBE_MOCK_URI              "mock://?features=0xf&onchip_kb=0"
#define PROBE_WAIT_TIMEOUT_MS       5000u
#define PROBE_PHYS_BASE_IN          0x10000000ULL
#define PROBE_PHYS_BASE_OUT         0x20000000ULL
#define PROBE_PHYS_UNALIGNED_OFF    8ULL
#define PROBE_SENTINEL              0xA5u
#define PROBE_PATH_CAP              512u
#define PROBE_MIN_ARGC              2
#define PROBE_PLAN_ARGC             6
#define PROBE_SESSION_ARGC          5
#define PROBE_ONE_IO                1u
#define PROBE_MODEL_IO_MAX          4u
#define PROBE_DUMMY_BYTES           64u
#define PROBE_IO_NAME_BYTES         24u
#define PROBE_GUARD_BYTES           64u
#define PROBE_PLAN_ARENA_BYTES      0x10000ULL
#define PROBE_SCENARIO_PLAN         "plan"
#define PROBE_SCENARIO_VIEW_OK      "view_ok"
#define PROBE_SCENARIO_STRICT       "view_strict"
#define PROBE_SCENARIO_UNALIGNED    "view_unaligned"
#define PROBE_SCENARIO_STRIDED      "view_strided"
#define PROBE_SCENARIO_QUANT        "view_quant"
#define PROBE_SCENARIO_XFORM        "view_xform"
#define PROBE_SCENARIO_MISSING_PHYS "view_missing_phys"
#define PROBE_SCENARIO_DTYPE        "view_dtype"
#define PROBE_SCENARIO_EXT_PHYS     "view_ext_phys"
#define PROBE_MODE_ANALYZE_PLAN     "analyze_plan"
#define PROBE_MODE_ANALYZE_ALL      "analyze_all"
#define PROBE_MODE_ANALYZE_MODEL    "analyze_model"
#define PROBE_MODE_SESSION          "session"
#define PROBE_MODE_SESSION_ASYNC    "session_async"
#define PROBE_MODE_SESSION_MISALIGN "session_misaligned"
#define PROBE_XFORM_NCHW_NHWC       1u

#define PROBE_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return 1; \
        } \
    } while (0)

static uint32_t probe_rd32(const uint8_t *p)
{
    return ((uint32_t)p[0]) | (((uint32_t)p[1]) << 8) |
           (((uint32_t)p[2]) << 16) | (((uint32_t)p[3]) << 24);
}

static uint8_t *probe_read_file(const char *path, size_t *len_out)
{
    FILE *fp;
    long  sz;
    uint8_t *buf;

    *len_out = (size_t)PROBE_ZERO;
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != (int)PROBE_ZERO) {
        (void)fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        (void)fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > (size_t)PROBE_ZERO ? (size_t)sz : (size_t)PROBE_ONE);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, (size_t)PROBE_ONE, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void probe_print_result(const char *tag, const litenpu_liveness_result_t *r, int rc)
{
    printf("%s rc=%d eligible=%d plan=%d view=%d reason_code=%d flags=0x%x "
           "first_family=%u last_family=%u first_supported=%d last_supported=%d "
           "arena_reuse=%d output_defined=%d input_read=%d alias_overlap=%d "
           "alias_count=%u target_writers=%u foreign_writers=%u "
           "first_read=%u last_read=%u first_write=%u last_write=%u producer=%u "
           "span_len=%llu logical_bytes=%llu row_stride=%llu row_bytes=%llu "
           "tensor_index=%u buffer_slot=%u layout_kind=%u first_op_type=%u last_op_type=%u | %s\n",
           tag, rc, (int)r->eligible, (int)r->plan_eligible, (int)r->view_eligible,
           r->reason_code, (unsigned)r->flags,
           (unsigned)r->first_op_family, (unsigned)r->last_op_family,
           (int)r->first_op_supported, (int)r->last_op_supported,
           (int)r->arena_reuse_disjoint, (int)r->output_fully_defined,
           (int)r->input_initial_read, (int)r->alias_overlap,
           (unsigned)r->alias_io_count, (unsigned)r->target_writer_steps,
           (unsigned)r->foreign_writer_steps,
           (unsigned)r->first_read_step, (unsigned)r->last_read_step,
           (unsigned)r->first_write_step, (unsigned)r->last_write_step,
           (unsigned)r->producer_step,
           (unsigned long long)r->span_len,
           (unsigned long long)r->logical_bytes,
           (unsigned long long)r->row_stride_bytes,
           (unsigned long long)r->row_bytes,
           (unsigned)r->tensor_index, (unsigned)r->buffer_slot,
           (unsigned)r->tensor_layout_kind, (unsigned)r->first_op_type,
           (unsigned)r->last_op_type,
           r->reason != NULL ? r->reason : "(null)");
}

static int probe_make_view(
    const char                         *scenario,
    const litenpu_v6_io_record_t       *rec,
    litenpu_io_info_t                  *info,
    litenpu_tensor_view_t              *view,
    litenpu_liveness_view_req_t        *req)
{
    static uint8_t dummy_storage[PROBE_DUMMY_BYTES];
    uint32_t i;
    uint64_t phys = PROBE_PHYS_BASE_IN;

    litenpu_drv_memzero(info, sizeof(*info));
    info->direction = rec->direction;
    info->dtype = rec->dtype;
    info->zp = rec->zp;
    info->ndim = rec->ndim;
    info->arena_offset = rec->arena_offset;
    info->byte_size = rec->byte_size;
    info->row_stride_bytes = rec->row_stride_bytes;
    info->scale = rec->scale;
    for (i = PROBE_ZERO; i < PROBE_FOUR; ++i) {
        info->shape[i] = rec->shape[i];
    }
    for (i = PROBE_ZERO; i < PROBE_IO_NAME_BYTES && rec->name[i] != '\0'; ++i) {
        info->name[i] = rec->name[i];
    }
    info->layout = rec->layout;
    info->prepack_kind = rec->prepack_kind;
    info->prepack_pad_value = rec->prepack_pad_value;

    litenpu_tensor_view_init(view);
    view->data = (void *)dummy_storage;
    view->phys_addr = phys;
    view->dtype = info->dtype;
    view->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim = (rec->ndim == PROBE_ZERO || rec->ndim > LITENPU_TENSOR_MAX_DIMS)
        ? PROBE_ONE : rec->ndim;
    for (i = PROBE_ZERO; i < view->ndim; ++i) {
        view->shape[i] = (int64_t)rec->shape[i];
        view->byte_strides[i] = 0;
    }

    litenpu_drv_memzero(req, sizeof(*req));
    if (strcmp(scenario, PROBE_SCENARIO_UNALIGNED) == (int)PROBE_ZERO) {
        view->phys_addr = phys + PROBE_PHYS_UNALIGNED_OFF;
    } else if (strcmp(scenario, PROBE_SCENARIO_QUANT) == (int)PROBE_ZERO) {
        view->dtype = (uint8_t)LITENPU_DTYPE_FP32;
    } else if (strcmp(scenario, PROBE_SCENARIO_MISSING_PHYS) == (int)PROBE_ZERO) {
        view->phys_addr = LITENPU_DEV_ADDR_INVALID;
    } else if (strcmp(scenario, PROBE_SCENARIO_DTYPE) == (int)PROBE_ZERO) {
        view->dtype = (info->dtype == (uint8_t)LITENPU_DTYPE_INT8)
            ? (uint8_t)LITENPU_DTYPE_UINT8 : (uint8_t)LITENPU_DTYPE_INT8;
    }
    litenpu_session_describe_io_view(info, view, &req->view_info);
    req->has_view_info = true;
    req->view_info.is_contiguous = true;
    req->view_info.needs_quant = false;
    req->view_info.layout_xform = (uint8_t)PROBE_ZERO;
    req->require_ext_phys = true;
    req->allow_padded_canonicalize = true;
    req->required_align_bytes = (uint32_t)LITENPU_ALIGN_BYTES;
    if (strcmp(scenario, PROBE_SCENARIO_VIEW_OK) == (int)PROBE_ZERO) {
        req->require_ext_phys = false;
    } else if (strcmp(scenario, PROBE_SCENARIO_STRICT) == (int)PROBE_ZERO) {
        req->allow_padded_canonicalize = false;
        req->require_ext_phys = false;
    } else if (strcmp(scenario, PROBE_SCENARIO_EXT_PHYS) == (int)PROBE_ZERO) {
        /* default require_ext_phys = true */
    } else if (strcmp(scenario, PROBE_SCENARIO_STRIDED) == (int)PROBE_ZERO) {
        req->view_info.is_contiguous = false;
    } else if (strcmp(scenario, PROBE_SCENARIO_QUANT) == (int)PROBE_ZERO) {
        req->view_info.needs_quant = true;
    } else if (strcmp(scenario, PROBE_SCENARIO_XFORM) == (int)PROBE_ZERO) {
        req->view_info.layout_xform = (uint8_t)PROBE_XFORM_NCHW_NHWC;
    } else if (strcmp(scenario, PROBE_SCENARIO_MISSING_PHYS) == (int)PROBE_ZERO) {
        /* describe_io_view reflects missing physical address */
    } else if (strcmp(scenario, PROBE_SCENARIO_DTYPE) == (int)PROBE_ZERO) {
        /* describe_io_view reflects dtype mismatch */
    }
    return PROBE_OK;
}

static int probe_select_record(
    const lp_loaded_package_t           *loaded,
    const litenpu_v6_constants_header_t *cmeta,
    uint8_t                              is_output,
    uint32_t                             io_idx,
    litenpu_v6_io_record_t              *rec_out)
{
    uint32_t io_count = cmeta->io_records_size >> LITENPU_LIVENESS_IO_RECORD_SHIFT;
    uint32_t seen_in = PROBE_ZERO;
    uint32_t seen_out = PROBE_ZERO;
    uint32_t i;

    for (i = PROBE_ZERO; i < io_count; ++i) {
        litenpu_v6_io_record_t rec;
        bool is_in;
        bool is_out;
        if (litenpu_v6_read_io_record(loaded, cmeta, i, &rec) != LITENPU_OK) {
            return LITENPU_ERR_BAD_PLAN;
        }
        is_in = (rec.direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                 rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        is_out = (rec.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT ||
                  rec.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
        if (!is_output && is_in && seen_in == io_idx) {
            *rec_out = rec;
            return LITENPU_OK;
        }
        if (is_output && is_out && seen_out == io_idx) {
            *rec_out = rec;
            return LITENPU_OK;
        }
        if (is_in) {
            seen_in += 1u;
        }
        if (is_out) {
            seen_out += 1u;
        }
    }
    return LITENPU_ERR_BOUNDS;
}

static int probe_load_fixture(
    const char                 *path,
    uint8_t                   **blob_out,
    lp_loaded_package_t        *loaded,
    litenpu_v6_constants_header_t *cmeta)
{
    uint8_t *blob;
    size_t   len = 0;
    uint32_t words[PROBE_LNFX_HDR_WORDS];
    uint32_t i;
    const uint8_t *p;
    size_t   off;
    uint64_t need = PROBE_LNFX_HDR_BYTES;

    blob = probe_read_file(path, &len);
    if (blob == NULL || len < PROBE_LNFX_HDR_BYTES) {
        free(blob);
        return LITENPU_ERR_BOUNDS;
    }
    for (i = PROBE_ZERO; i < PROBE_LNFX_HDR_WORDS; ++i) {
        words[i] = probe_rd32(blob + (size_t)i * PROBE_U32_BYTES);
    }
    if (words[PROBE_WORD_MAGIC] != (uint32_t)PROBE_LNFX_MAGIC ||
        words[PROBE_WORD_VERSION] != (uint32_t)PROBE_LNFX_VERSION) {
        free(blob);
        return LITENPU_ERR_BAD_PACKAGE;
    }
    need += (uint64_t)words[PROBE_WORD_TENSORS] * LP_TENSOR_DESC_BYTES;
    need += (uint64_t)words[PROBE_WORD_STEPS] * LP_STEP_BYTES;
    need += (uint64_t)words[PROBE_WORD_ACCESSES] * LP_ACCESS_BYTES;
    need += (uint64_t)words[PROBE_WORD_STAGES] * LP_TILE_STAGE_BYTES;
    need += (uint64_t)words[PROBE_WORD_BUFFERS] * LP_BUFFER_SLOT_BYTES;
    need += (uint64_t)words[PROBE_WORD_WAITS] * PROBE_U32_BYTES;
    need += (uint64_t)words[PROBE_WORD_CONSTANTS];
    if (need != (uint64_t)len) {
        free(blob);
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memzero(loaded, sizeof(*loaded));
    litenpu_drv_memzero(cmeta, sizeof(*cmeta));
    loaded->pkg = blob;
    loaded->pkg_bytes = (uint32_t)len;
    loaded->tensor_count = words[PROBE_WORD_TENSORS];
    loaded->step_count = words[PROBE_WORD_STEPS];
    loaded->access_count = words[PROBE_WORD_ACCESSES];
    loaded->stage_count = words[PROBE_WORD_STAGES];
    loaded->buffer_count = words[PROBE_WORD_BUFFERS];
    loaded->waits_count = words[PROBE_WORD_WAITS];
    loaded->constants_bytes = words[PROBE_WORD_CONSTANTS];
    loaded->plan.tensor_count = loaded->tensor_count;
    loaded->plan.step_count = loaded->step_count;
    loaded->plan.access_count = loaded->access_count;
    loaded->plan.stage_count = loaded->stage_count;
    loaded->plan.buffer_count = loaded->buffer_count;
    loaded->plan.waits_count = loaded->waits_count;
    loaded->plan.num_io = words[PROBE_WORD_NUM_IO];
    loaded->plan.total_arena_bytes = PROBE_PLAN_ARENA_BYTES;
    loaded->plan.num_inputs = words[PROBE_WORD_NUM_IO];
    loaded->plan.num_outputs = words[PROBE_WORD_NUM_IO];

    p = blob + PROBE_LNFX_HDR_BYTES;
    loaded->tensors_raw = p;
    off = (size_t)PROBE_LNFX_HDR_BYTES + (size_t)loaded->tensor_count * LP_TENSOR_DESC_BYTES;
    loaded->steps_raw = blob + off;
    off += (size_t)loaded->step_count * LP_STEP_BYTES;
    loaded->access_raw = blob + off;
    off += (size_t)loaded->access_count * LP_ACCESS_BYTES;
    loaded->stage_raw = blob + off;
    off += (size_t)loaded->stage_count * LP_TILE_STAGE_BYTES;
    loaded->buffers_raw = blob + off;
    off += (size_t)loaded->buffer_count * LP_BUFFER_SLOT_BYTES;
    loaded->waits_raw = blob + off;
    off += (size_t)loaded->waits_count * PROBE_U32_BYTES;
    loaded->constants_raw = blob + off;
    *blob_out = blob;
    return litenpu_v6_parse_constants_header(loaded, cmeta);
}


static int probe_analyze_all_file(int argc, char **argv)
{
    uint8_t *blob = NULL;
    lp_loaded_package_t loaded;
    litenpu_v6_constants_header_t cmeta;
    litenpu_liveness_result_t results[LP_MAX_IO];
    uint32_t count = PROBE_ZERO;
    int rc;

    if (argc != PROBE_MIN_ARGC + 1) {
        return PROBE_USAGE;
    }
    rc = probe_load_fixture(argv[2], &blob, &loaded, &cmeta);
    PROBE_CHECK(rc == LITENPU_OK, "load all-fixture");
    litenpu_drv_memzero(results, sizeof(results));
    rc = litenpu_liveness_analyze_plan(&loaded, &cmeta, NULL,
                                       results, (uint32_t)LP_MAX_IO, &count);
    PROBE_CHECK(rc == LITENPU_OK, "analyze_plan");
    printf("ALL rc=%d count=%u "
           "io0_eligible=%d io0_reason=%d "
           "io1_eligible=%d io1_reason=%d | ok\n",
           rc, (unsigned)count,
           (int)results[0].eligible, results[0].reason_code,
           (int)results[1].eligible, results[1].reason_code);
    free(blob);
    return PROBE_OK;
}

static int probe_analyze_plan_file(int argc, char **argv)
{
    uint8_t *blob = NULL;
    lp_loaded_package_t loaded;
    litenpu_v6_constants_header_t cmeta;
    litenpu_v6_io_record_t rec;
    litenpu_io_info_t info;
    litenpu_tensor_view_t view;
    litenpu_liveness_view_req_t req;
    litenpu_liveness_result_t res;
    uint8_t is_output;
    uint32_t io_idx;
    const char *scenario;
    const litenpu_liveness_view_req_t *req_ptr = NULL;
    int rc;

    if (argc != PROBE_PLAN_ARGC) {
        return PROBE_USAGE;
    }
    is_output = (uint8_t)atoi(argv[3]);
    io_idx = (uint32_t)atoi(argv[4]);
    scenario = argv[5];
    rc = probe_load_fixture(argv[2], &blob, &loaded, &cmeta);
    PROBE_CHECK(rc == LITENPU_OK, "load synthetic liveness fixture");
    rc = probe_select_record(&loaded, &cmeta, is_output, io_idx, &rec);
    PROBE_CHECK(rc == LITENPU_OK, "select synthetic IO record");
    if (strcmp(scenario, PROBE_SCENARIO_PLAN) != (int)PROBE_ZERO) {
        rc = probe_make_view(scenario, &rec, &info, &view, &req);
        PROBE_CHECK(rc == LITENPU_OK, "make probe view");
        req_ptr = &req;
    }
    litenpu_drv_memzero(&res, sizeof(res));
    rc = litenpu_liveness_eval_io(&loaded, &cmeta, is_output, io_idx, req_ptr, &res);
    probe_print_result("PLAN", &res, rc);
    free(blob);
    return PROBE_OK;
}

static int probe_analyze_model_file(int argc, char **argv)
{
    size_t pkg_len = 0;
    uint8_t *pkg;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    uint32_t i;
    int rc;

    if (argc < PROBE_MIN_ARGC + 1) {
        return PROBE_USAGE;
    }
    pkg = probe_read_file(argv[2], &pkg_len);
    PROBE_CHECK(pkg != NULL, "read model pkg");
    PROBE_CHECK(litenpu_open_uri(PROBE_MOCK_URI, NULL, &dev) == LITENPU_OK && dev != NULL,
                "open mock device");
    PROBE_CHECK(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model) == LITENPU_OK &&
                model != NULL, "load model pkg");
    printf("MODEL n_in=%u n_out=%u\n",
           (unsigned)litenpu_model_num_inputs(model),
           (unsigned)litenpu_model_num_outputs(model));
    for (i = PROBE_ZERO; i < litenpu_model_num_inputs(model) && i < PROBE_MODEL_IO_MAX; ++i) {
        litenpu_liveness_result_t r;
        litenpu_io_info_t info;
        litenpu_tensor_view_t view;
        litenpu_liveness_view_req_t req;
        litenpu_drv_memzero(&info, sizeof(info));
        litenpu_tensor_view_init(&view);
        litenpu_drv_memzero(&req, sizeof(req));
        PROBE_CHECK(litenpu_model_get_input_info(model, i, &info) == LITENPU_OK,
                    "get input info");
        litenpu_drv_memzero(&r, sizeof(r));
        rc = litenpu_liveness_eval_model_io(litenpu_model_get_rt_model(model), (uint8_t)PROBE_ZERO, i, NULL, &r);
        probe_print_result("MODEL_IN_PLAN", &r, rc);
        view.data = (void *)&r;
        view.phys_addr = PROBE_PHYS_BASE_IN;
        view.dtype = info.dtype;
        view.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        view.ndim = info.ndim;
        for (uint32_t d = PROBE_ZERO; d < info.ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
            view.shape[d] = (int64_t)info.shape[d];
        }
        litenpu_session_describe_io_view(&info, &view, &req.view_info);
        req.has_view_info = true;
        req.view_info.is_contiguous = true;
        req.allow_padded_canonicalize = true;
        req.require_ext_phys = true;
        req.required_align_bytes = (uint32_t)LITENPU_ALIGN_BYTES;
        litenpu_drv_memzero(&r, sizeof(r));
        rc = litenpu_liveness_eval_model_io(litenpu_model_get_rt_model(model), (uint8_t)PROBE_ZERO, i, &req, &r);
        probe_print_result("MODEL_IN_VIEW", &r, rc);
    }
    for (i = PROBE_ZERO; i < litenpu_model_num_outputs(model) && i < PROBE_MODEL_IO_MAX; ++i) {
        litenpu_liveness_result_t r;
        litenpu_io_info_t info;
        litenpu_tensor_view_t view;
        litenpu_liveness_view_req_t req;
        litenpu_drv_memzero(&info, sizeof(info));
        litenpu_tensor_view_init(&view);
        litenpu_drv_memzero(&req, sizeof(req));
        PROBE_CHECK(litenpu_model_get_output_info(model, i, &info) == LITENPU_OK,
                    "get output info");
        litenpu_drv_memzero(&r, sizeof(r));
        rc = litenpu_liveness_eval_model_io(litenpu_model_get_rt_model(model), (uint8_t)PROBE_ONE, i, NULL, &r);
        probe_print_result("MODEL_OUT_PLAN", &r, rc);
        view.data = (void *)&r;
        view.phys_addr = PROBE_PHYS_BASE_OUT;
        view.dtype = info.dtype;
        view.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        view.ndim = info.ndim;
        for (uint32_t d = PROBE_ZERO; d < info.ndim && d < LITENPU_TENSOR_MAX_DIMS; ++d) {
            view.shape[d] = (int64_t)info.shape[d];
        }
        litenpu_session_describe_io_view(&info, &view, &req.view_info);
        req.has_view_info = true;
        req.view_info.is_contiguous = true;
        req.allow_padded_canonicalize = true;
        req.require_ext_phys = true;
        req.required_align_bytes = (uint32_t)LITENPU_ALIGN_BYTES;
        litenpu_drv_memzero(&r, sizeof(r));
        rc = litenpu_liveness_eval_model_io(litenpu_model_get_rt_model(model), (uint8_t)PROBE_ONE, i, &req, &r);
        probe_print_result("MODEL_OUT_VIEW", &r, rc);
    }
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    return PROBE_OK;
}

static uint32_t probe_count_ext_bo(const litenpu_session_t *sess)
{
    const litenpu_exec_core_t *core = litenpu_exec_session_core(sess);
    uint32_t i;
    uint32_t count = PROBE_ZERO;
    for (i = PROBE_ZERO; i < LITENPU_SESSION_SHAPE_CACHE; ++i) {
        litenpu_exec_core_shape_cache_view_t e;
        if (!litenpu_exec_core_shape_cache_peek(core, i, &e)) {
            continue;
        }
        if (e.valid && e.has_ext_bo) {
            count += 1u;
        }
    }
    return count;
}

static int probe_run_session(int argc, char **argv)
{
    const char *mode = argv[1];
    const char *pkg_path = argv[2];
    const char *in_path = argv[3];
    const char *exp_path = argv[4];
    uint8_t *pkg = NULL, *in_buf = NULL, *exp_buf = NULL;
    size_t pkg_len = 0, in_len = 0, exp_len = 0;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_session_t *sess = NULL;
    litenpu_session_cfg_t scfg;
    litenpu_io_info_t in_info, out_info;
    litenpu_tensor_view_t iv, ov;
    uint8_t *in_data = NULL;
    uint8_t *out_data = NULL;
    litenpu_run_stats_t stats;
    uint32_t i;
    bool misaligned = (strcmp(mode, PROBE_MODE_SESSION_MISALIGN) == (int)PROBE_ZERO);
    bool use_async = (strcmp(mode, PROBE_MODE_SESSION_ASYNC) == (int)PROBE_ZERO);
    uint64_t phys_in = PROBE_PHYS_BASE_IN;
    uint64_t phys_out = PROBE_PHYS_BASE_OUT;
    uint32_t ext_before;
    uint32_t ext_after;
    int rc;

    if (argc != PROBE_SESSION_ARGC) {
        return PROBE_USAGE;
    }
    pkg = probe_read_file(pkg_path, &pkg_len);
    in_buf = probe_read_file(in_path, &in_len);
    exp_buf = probe_read_file(exp_path, &exp_len);
    PROBE_CHECK(pkg != NULL && in_buf != NULL && exp_buf != NULL, "read session fixtures");
    PROBE_CHECK(litenpu_open_uri(PROBE_MOCK_URI, NULL, &dev) == LITENPU_OK && dev != NULL,
                "open mock device");
    PROBE_CHECK(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model) == LITENPU_OK &&
                model != NULL, "load model");
    PROBE_CHECK(litenpu_model_num_inputs(model) == PROBE_ONE_IO &&
                litenpu_model_num_outputs(model) == PROBE_ONE_IO, "model 1-IO");
    litenpu_drv_memzero(&in_info, sizeof(in_info));
    litenpu_drv_memzero(&out_info, sizeof(out_info));
    PROBE_CHECK(litenpu_model_get_input_info(model, PROBE_ZERO, &in_info) == LITENPU_OK,
                "input info");
    PROBE_CHECK(litenpu_model_get_output_info(model, PROBE_ZERO, &out_info) == LITENPU_OK,
                "output info");
    PROBE_CHECK(in_len == (size_t)in_info.byte_size, "input file size");
    PROBE_CHECK(exp_len == (size_t)out_info.byte_size, "expected file size");
    in_data = (uint8_t *)malloc((size_t)in_info.byte_size + (size_t)PROBE_GUARD_BYTES);
    out_data = (uint8_t *)malloc((size_t)out_info.byte_size + (size_t)PROBE_GUARD_BYTES);
    PROBE_CHECK(in_data != NULL && out_data != NULL, "alloc session buffers");
    memcpy(in_data, in_buf, (size_t)in_info.byte_size);
    memset(out_data, (int)PROBE_SENTINEL, (size_t)out_info.byte_size + (size_t)PROBE_GUARD_BYTES);

    litenpu_session_cfg_init_default(&scfg);
    PROBE_CHECK(litenpu_session_create(model, &scfg, &sess) == LITENPU_OK && sess != NULL,
                "session create");
    litenpu_tensor_view_init(&iv);
    litenpu_tensor_view_init(&ov);
    if (misaligned) {
        phys_in += PROBE_PHYS_UNALIGNED_OFF;
        phys_out += PROBE_PHYS_UNALIGNED_OFF;
    }
    iv.data = in_data;
    iv.phys_addr = phys_in;
    iv.dtype = in_info.dtype;
    iv.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    iv.ndim = in_info.ndim;
    for (i = PROBE_ZERO; i < in_info.ndim && i < LITENPU_TENSOR_MAX_DIMS; ++i) {
        iv.shape[i] = (int64_t)in_info.shape[i];
    }
    ov.data = out_data;
    ov.phys_addr = phys_out;
    ov.dtype = out_info.dtype;
    ov.layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    ov.ndim = out_info.ndim;
    for (i = PROBE_ZERO; i < out_info.ndim && i < LITENPU_TENSOR_MAX_DIMS; ++i) {
        ov.shape[i] = (int64_t)out_info.shape[i];
    }
    ext_before = probe_count_ext_bo(sess);
    litenpu_drv_memzero(&stats, sizeof(stats));
    if (use_async) {
        litenpu_async_handle_t ah;
        litenpu_drv_memzero(&ah, sizeof(ah));
        rc = litenpu_session_run_async(sess, &iv, PROBE_ONE_IO, &ov, PROBE_ONE_IO, &ah);
        PROBE_CHECK(rc == LITENPU_OK, "session_run_async");
        rc = litenpu_session_wait(sess, ah, (uint32_t)PROBE_WAIT_TIMEOUT_MS, &stats);
        PROBE_CHECK(rc == LITENPU_OK, "session_wait async");
    } else {
        rc = litenpu_session_run(sess, &iv, PROBE_ONE_IO, &ov, PROBE_ONE_IO, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "session_run sync rc=%d err=%s\n", rc, litenpu_session_last_error(sess));
        }
        PROBE_CHECK(rc == LITENPU_OK, "session_run sync");
    }
    PROBE_CHECK(memcmp(out_data, exp_buf, (size_t)out_info.byte_size) == (int)PROBE_ZERO,
                "session output 0-ULP");
    PROBE_CHECK(out_data[(size_t)out_info.byte_size] == (uint8_t)PROBE_SENTINEL,
                "session output guard untouched");
    ext_after = probe_count_ext_bo(sess);
    printf("SESSION mode=%s ok=1 ext_bo_before=%u ext_bo_after=%u logical_ops=%llu\n",
           mode, (unsigned)ext_before, (unsigned)ext_after,
           (unsigned long long)stats.logical_ops);
    litenpu_session_destroy(sess);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(in_data);
    free(out_data);
    free(pkg);
    free(in_buf);
    free(exp_buf);
    return PROBE_OK;
}

int main(int argc, char **argv)
{
    if (argc < PROBE_MIN_ARGC) {
        return PROBE_USAGE;
    }
    if (strcmp(argv[1], PROBE_MODE_ANALYZE_PLAN) == (int)PROBE_ZERO) {
        return probe_analyze_plan_file(argc, argv);
    }
    if (strcmp(argv[1], PROBE_MODE_ANALYZE_ALL) == (int)PROBE_ZERO) {
        return probe_analyze_all_file(argc, argv);
    }
    if (strcmp(argv[1], PROBE_MODE_ANALYZE_MODEL) == (int)PROBE_ZERO) {
        return probe_analyze_model_file(argc, argv);
    }
    if (strcmp(argv[1], PROBE_MODE_SESSION) == (int)PROBE_ZERO ||
        strcmp(argv[1], PROBE_MODE_SESSION_ASYNC) == (int)PROBE_ZERO ||
        strcmp(argv[1], PROBE_MODE_SESSION_MISALIGN) == (int)PROBE_ZERO) {
        return probe_run_session(argc, argv);
    }
    return PROBE_USAGE;
}
"""


def _parse_kv_line(line: str) -> dict[str, str]:
    body, _, reason = line.partition(" | ")
    out: dict[str, str] = {}
    for token in body.split():
        key, _, value = token.partition("=")
        if key:
            out[key] = value
    out["reason"] = reason.strip()
    return out


class TestRuntimeDirectIo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls.probe = _compile_probe(WORK_ROOT, _HARNESS_C)
        cls.synth = _build_synthetic_fixtures(FIXTURE_ROOT / "synthetic")
        cls.real = _compile_real_fixtures(FIXTURE_ROOT / "real")

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [str(self.probe), *args],
            capture_output=True,
            text=True,
            timeout=60,
            env=get_tool_env(include_vivado=False),
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            msg=f"probe failed args={args}\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        return proc

    def _plan(self, fixture: str, is_output: int, io_idx: int, scenario: str) -> dict[str, str]:
        proc = self._run("analyze_plan", str(self.synth[fixture]), str(is_output),
                         str(io_idx), scenario)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("PLAN ")]
        self.assertEqual(len(lines), 1, msg=proc.stdout)
        return _parse_kv_line(lines[0])

    def test_01_arena_reuse_liveness_positive_and_gather_family(self) -> None:
        for is_output, io_idx in ((0, 0), (1, 0)):
            r = self._plan("arena_reuse_gather", is_output, io_idx, _SCENARIO_PLAN)
            self.assertEqual(r["rc"], "0")
            self.assertEqual(r["eligible"], "1")
            self.assertEqual(r["plan"], "1")
            self.assertEqual(r["reason_code"], "0")
            self.assertEqual(r["reason"], "direct-IO eligible")
            self.assertEqual(r["first_family"], str(int(_family("GATHER"))))
            self.assertEqual(r["last_family"], str(int(_family("GATHER"))))
            self.assertEqual(r["first_op_type"], str(_op("GATHER")))
            self.assertEqual(r["last_op_type"], str(_op("GATHER")))
            self.assertEqual(r["first_supported"], "1")
            self.assertEqual(r["last_supported"], "1")
        rin = self._plan("arena_reuse_gather", 0, 0, _SCENARIO_PLAN)
        self.assertEqual(rin["arena_reuse"], "1")
        self.assertEqual(rin["input_read"], "1")
        self.assertTrue(int(rin["flags"], 16) & _FLAG_ELIGIBLE)

        rout = self._plan("output_reuse_norm", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(rout["eligible"], "1")
        self.assertEqual(rout["output_defined"], "1")
        self.assertEqual(rout["arena_reuse"], "1")
        self.assertEqual(rout["first_family"], str(int(_family("NORM"))))
        self.assertEqual(rout["last_family"], str(int(_family("NORM"))))
        self.assertEqual(rout["first_op_type"], str(_op("LAYERNORM")))
        self.assertEqual(rout["last_op_type"], str(_op("RMSNORM")))
        proc = self._run("analyze_all", str(self.synth["arena_reuse_gather"]))
        self.assertIn("count=2", proc.stdout)
        self.assertIn("io0_eligible=1", proc.stdout)
        self.assertIn("io1_eligible=1", proc.stdout)

    def test_02_aliased_inputs_outputs_and_multi_output(self) -> None:
        # Aliased inputs (exact duplicate slot/span) are rejected for both.
        for io_idx in (0, 1):
            r = self._plan("aliased_inputs", 0, io_idx, _SCENARIO_PLAN)
            self.assertEqual(r["eligible"], "0")
            self.assertEqual(r["plan"], "0")
            self.assertEqual(r["reason_code"], str(int(_reason("INPUT_OVERLAP_CONFLICT"))))
            self.assertEqual(r["alias_overlap"], "1")
        # Output on the same model still passes.
        r_out = self._plan("aliased_inputs", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_out["eligible"], "1")

        # Aliased outputs (exact same output span) rejected both.
        for io_idx in (0, 1):
            r = self._plan("aliased_outputs", 1, io_idx, _SCENARIO_PLAN)
            self.assertEqual(r["eligible"], "0")
            self.assertEqual(r["reason_code"], str(int(_reason("OUTPUT_OVERLAP_CONFLICT"))))
            self.assertEqual(r["alias_overlap"], "1")

        # Partial overlap rejected.
        r_part = self._plan("partial_overlap_outputs", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_part["eligible"], "0")
        self.assertEqual(r_part["reason_code"], str(int(_reason("IO_PARTIAL_OVERLAP"))))
        self.assertEqual(r_part["alias_overlap"], "1")

        # Disjoint multi-output tensors are both positively eligible.
        for io_idx in (0, 1):
            r = self._plan("multi_output_disjoint", 1, io_idx, _SCENARIO_PLAN)
            self.assertEqual(r["eligible"], "1")
            self.assertEqual(r["reason_code"], str(int(_reason("OK"))))
            self.assertEqual(r["output_defined"], "1")

        # Input/output exact alias rejected as in/out alias.
        r_io = self._plan("in_out_alias", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_io["eligible"], "0")
        self.assertEqual(r_io["reason_code"], str(int(_reason("IO_IN_OUT_ALIAS"))))

    def test_03_padded_prepack_alignment_and_family_cases(self) -> None:
        # Unaligned-N padded output: plan-level positive canonicalized, strict
        # exact-layout query rejects with explicit reason, runtime-session view
        # (allow canonicalize) accepts.
        r_plan = self._plan("padded_output", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_plan["eligible"], "1")
        self.assertEqual(r_plan["reason_code"],
                         str(int(_reason("OK_PADDED_CANONICALIZED"))))
        self.assertEqual(r_plan["row_stride"], "16")
        self.assertEqual(r_plan["row_bytes"], "10")
        self.assertEqual(r_plan["logical_bytes"], "40")
        self.assertEqual(r_plan["span_len"], "64")
        self.assertTrue(int(r_plan["flags"], 16) & _FLAG_PADDED_ROW)
        self.assertTrue(int(r_plan["flags"], 16) & _FLAG_CANONICALIZE)

        r_strict = self._plan("padded_output", 1, 0, _SCENARIO_VIEW_STRICT)
        self.assertEqual(r_strict["eligible"], "0")
        self.assertEqual(r_strict["plan"], "1")
        self.assertEqual(r_strict["view"], "0")
        self.assertEqual(r_strict["reason_code"],
                         str(int(_reason("VIEW_PADDED_REQUIRES_CANONICALIZE"))))

        r_ok = self._plan("padded_output", 1, 0, _SCENARIO_VIEW_OK)
        self.assertEqual(r_ok["eligible"], "1")
        self.assertEqual(r_ok["reason_code"],
                         str(int(_reason("OK_PADDED_CANONICALIZED"))))

        # External 64B-aligned output BO path rejects 40B logical size explicitly
        # instead of claiming zero-copy.
        r_ext = self._plan("padded_output", 1, 0, _SCENARIO_VIEW_EXT_PHYS)
        self.assertEqual(r_ext["eligible"], "0")
        self.assertEqual(r_ext["plan"], "1")
        self.assertEqual(r_ext["view"], "0")
        self.assertEqual(r_ext["reason_code"],
                         str(int(_reason("VIEW_SIZE_ALIGNMENT"))))

        # Alignment/strided/quant/xform/missing-phys/dtype rejections are deterministic.
        for scenario, reason in (
            (_SCENARIO_VIEW_UNALIGNED, "VIEW_ALIGNMENT"),
            (_SCENARIO_VIEW_STRIDED, "VIEW_NOT_CONTIGUOUS"),
            (_SCENARIO_VIEW_QUANT, "VIEW_NEEDS_QUANT"),
            (_SCENARIO_VIEW_XFORM, "VIEW_LAYOUT_XFORM"),
            (_SCENARIO_VIEW_MISSING_PHYS, "VIEW_PHYS_ADDR_MISSING"),
            (_SCENARIO_VIEW_DTYPE, "VIEW_DTYPE_MISMATCH"),
        ):
            r = self._plan("padded_output", 0, 0, scenario)
            self.assertEqual(r["eligible"], "0", msg=scenario)
            self.assertEqual(r["plan"], "1", msg=scenario)
            self.assertEqual(r["view"], "0", msg=scenario)
            self.assertEqual(r["reason_code"], str(int(_reason(reason))), msg=scenario)

        # Prepacked input requires staging, explicit rejection.
        r_pre = self._plan("prepack_input", 0, 0, _SCENARIO_VIEW_OK)
        self.assertEqual(r_pre["eligible"], "0")
        self.assertEqual(r_pre["plan"], "1")
        self.assertEqual(r_pre["reason_code"],
                         str(int(_reason("VIEW_PREPACK_REQUIRES_STAGING"))))
        self.assertTrue(int(r_pre["flags"], 16) & _FLAG_PREPACK)

        # First/last families: norm, pointwise, transpose, gather all accepted.
        for tag, family_name, op_name in (
            ("norm", "NORM", "LAYERNORM"),
            ("pointwise", "POINTWISE", "ELEMWISE_ADD"),
            ("transpose", "TRANSPOSE", "TRANSPOSE_2D"),
            ("gather", "GATHER", "GATHER"),
        ):
            r = self._plan(f"family_{tag}", 1, 0, _SCENARIO_PLAN)
            self.assertEqual(r["eligible"], "1", msg=tag)
            self.assertEqual(r["first_family"], str(int(_family(family_name))))
            self.assertEqual(r["last_family"], str(int(_family(family_name))))
            self.assertEqual(r["first_op_type"], str(_op(op_name)))
            self.assertEqual(r["last_op_type"], str(_op(op_name)))

    def test_04_unsafe_overlap_unsupported_layout_and_complex_reject(self) -> None:
        r_foreign = self._plan("output_foreign_overwrite", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_foreign["eligible"], "0")
        self.assertEqual(r_foreign["plan"], "0")
        self.assertEqual(r_foreign["reason_code"],
                         str(int(_reason("OUTPUT_FOREIGN_WRITE"))))
        self.assertEqual(r_foreign["foreign_writers"], "1")

        r_never = self._plan("output_never_written", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_never["eligible"], "0")
        self.assertEqual(r_never["reason_code"],
                         str(int(_reason("OUTPUT_NEVER_WRITTEN"))))

        r_rbw = self._plan("output_read_before_write", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_rbw["eligible"], "0")
        self.assertEqual(r_rbw["reason_code"],
                         str(int(_reason("OUTPUT_READ_BEFORE_WRITE"))))

        r_tiled = self._plan("layout_tiled", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_tiled["eligible"], "0")
        self.assertEqual(r_tiled["reason_code"],
                         str(int(_reason("LAYOUT_TILED_BLOCKED"))))

        r_onchip = self._plan("layout_onchip", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_onchip["eligible"], "0")
        self.assertEqual(r_onchip["reason_code"],
                         str(int(_reason("LAYOUT_ONCHIP"))))

        r_complex = self._plan("complex_liveness", 1, 0, _SCENARIO_PLAN)
        self.assertEqual(r_complex["eligible"], "0")
        self.assertEqual(r_complex["reason_code"],
                         str(int(_reason("COMPLEX_LIVENESS"))))

    def test_05_real_model_analyzer_and_session_direct_0ulp(self) -> None:
        for name in ("direct_gemm", "unaligned_head", "gather_first"):
            fx = self.real[name]
            proc = self._run("analyze_model", str(fx.pkg))
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(("MODEL_IN", "MODEL_OUT"))]
            self.assertGreaterEqual(len(lines), 4, msg=proc.stdout)
            for ln in lines:
                kv = _parse_kv_line(ln)
                self.assertEqual(kv["rc"], "0", msg=ln)
                self.assertEqual(kv["plan"], "1", msg=ln)
                if name == "unaligned_head" and ln.startswith("MODEL_OUT_VIEW"):
                    # Plan liveness is positive (padded/unaligned head), but
                    # external output BO size alignment is explicitly rejected.
                    self.assertEqual(kv["eligible"], "0", msg=ln)
                    self.assertEqual(kv["view"], "0", msg=ln)
                    self.assertEqual(kv["reason_code"],
                                     str(int(_reason("VIEW_SIZE_ALIGNMENT"))), msg=ln)
                else:
                    self.assertEqual(kv["eligible"], "1", msg=ln)
            if name == "gather_first":
                # Both plan and view checks report GATHER first/last family.
                g = _parse_kv_line(next(ln for ln in lines if ln.startswith("MODEL_OUT_PLAN")))
                self.assertEqual(g["first_family"], str(int(_family("GATHER"))))
                self.assertEqual(g["last_family"], str(int(_family("GATHER"))))

        # Direct RAW GEMM sync + async 0-ULP with external BO import (aligned).
        for mode in ("session", "session_async"):
            fx = self.real["direct_gemm"]
            proc = self._run(mode, str(fx.pkg), str(fx.in_bytes), str(fx.exp_bytes))
            self.assertIn("ok=1", proc.stdout)
            kv = _parse_kv_line(proc.stdout.splitlines()[-1].replace("SESSION ", "", 1))
            self.assertEqual(kv["ext_bo_before"], "0")
            self.assertEqual(kv["ext_bo_after"], "2")

        # Unaligned-N padded output head: plan liveness/padded canonicalization
        # is positive and input external BO imports, while the 20B output BO is
        # deterministically rejected for external zero-copy size alignment and
        # runs 0-ULP through the safe fallback path.
        fx = self.real["unaligned_head"]
        proc = self._run("session", str(fx.pkg), str(fx.in_bytes), str(fx.exp_bytes))
        kv = _parse_kv_line(proc.stdout.splitlines()[-1].replace("SESSION ", "", 1))
        self.assertEqual(kv["ok"], "1")
        self.assertEqual(kv["ext_bo_after"], "1")

        # GATHER-first INT32 input model runs 0-ULP with external BOs.
        fx = self.real["gather_first"]
        proc = self._run("session", str(fx.pkg), str(fx.in_bytes), str(fx.exp_bytes))
        kv = _parse_kv_line(proc.stdout.splitlines()[-1].replace("SESSION ", "", 1))
        self.assertEqual(kv["ok"], "1")
        self.assertEqual(kv["ext_bo_after"], "2")

        # Misaligned physical address falls back (no external BO import) and
        # still produces 0-ULP output: no over-claim.
        fx = self.real["direct_gemm"]
        proc = self._run("session_misaligned", str(fx.pkg), str(fx.in_bytes), str(fx.exp_bytes))
        kv = _parse_kv_line(proc.stdout.splitlines()[-1].replace("SESSION ", "", 1))
        self.assertEqual(kv["ok"], "1")
        self.assertEqual(kv["ext_bo_after"], "0")


def _family(name: str) -> int:
    key = f"LITENPU_LIVENESS_FAMILY_{name}"
    if key not in _FAMILY_ENUM:
        raise KeyError(key)
    return _FAMILY_ENUM[key]


def _reason(name: str) -> int:
    key = f"LITENPU_LIVENESS_REASON_{name}"
    if key not in _REASON_ENUM:
        raise KeyError(key)
    return _REASON_ENUM[key]


if __name__ == "__main__":
    unittest.main()
