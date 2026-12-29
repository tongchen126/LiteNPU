#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 2A WP D2A.1 + L1.4a: Role-aware `STATE_INOUT` v0 static liveness tests.

Covers (ADR-0018 & Plan §3.3 D2A.1):
  * Positive: single valid `STATE_INOUT` v0 plan (both standalone and multi-IO
    recurrent graph) passes static plan & single-view checks for BOTH
    `LITENPU_LIVENESS_ROLE_INPUT` (slot 0) and `LITENPU_LIVENESS_ROLE_OUTPUT`
    (slot 5) with deterministic `LITENPU_LIVENESS_REASON_OK`;
  * Responsibility split: `litenpu_liveness.c` performs ONLY static plan/package
    and single-view role checks and does NOT compare caller BO range overlap;
  * Negative matrix: `ROLE_AUTO` on `STATE_INOUT`, mismatched explicit roles on
    `INPUT`/`OUTPUT`, invalid role enum, multi-state (`>1` `STATE_INOUT`),
    CPU fallback layer, quantize/dequantize step, layout/prepass/multi-segment
    steps, prepack, non-RAW layout, packed4 dtype, padded-row/strided/tail
    non-contiguous layout, misaligned offset/byte_size/zero-byte state, wrong
    slot/owner, state-in/state-out pair shape mismatch, input-role in-place
    overwrite / never-read, output-role never-written / read-before-write,
    cross-IO output slot alias, and view negatives (quant, layout_xform,
    non-RAW view layout, non-contiguous view, alignment, output size align);
  * Regression: standard `INPUT`/`OUTPUT` plans and loaded v6 model wrapper APIs
    (`eval_model_io_role`, `eval_model_io_plan_role`, `apply_view_req`) behave
    identically;
  * Freestanding RV32IM ILP32 compile check on `driver/common/litenpu_liveness.c`
    confirming zero warnings, zero `.data`/`.bss` mutable globals, and zero
    64-bit libgcc/libc dependencies, plus strict host C99 compile check on
    `driver/common/litenpu_runner_io.c`.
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

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import compile_onnx_to_package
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


_REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = get_build_dir("verify", "stage2a", "d2a_1")
FIXTURE_ROOT = WORK_ROOT / "fixtures"

_LNFX_MAGIC = 0x58464E4C  # "LNFX" little-endian
_LNFX_VERSION = 1
_HDR_FMT = "<10I"


def _load_liveness_enum(prefix: str) -> dict[str, int]:
    header = Path(get_driver_internal_include_dir()) / "litenpu_liveness.h"
    text = header.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    next_val = 0
    for line in text.splitlines():
        m = re.search(rf"\b({prefix}[A-Z0-9_]+)(?:\s*=\s*([0-9]+))?\s*(?:,|\s|$)", line)
        if not m:
            continue
        if "#define" in line:
            continue
        name = m.group(1)
        if m.group(2) is not None:
            next_val = int(m.group(2))
        if name not in out:
            out[name] = next_val
            next_val += 1
    if not out:
        raise RuntimeError(f"cannot parse {prefix} enum from {header}")
    return out


_REASON_ENUM = _load_liveness_enum("LITENPU_LIVENESS_REASON_")
_ROLE_ENUM = _load_liveness_enum("LITENPU_LIVENESS_ROLE_")
_FLAG_ELIGIBLE = 1 << 0
_FLAG_PLAN_ELIGIBLE = 1 << 1
_FLAG_VIEW_ELIGIBLE = 1 << 2
_FLAG_ARENA_REUSE = 1 << 3
_FLAG_INPUT_READ = 1 << 4
_FLAG_OUTPUT_DEFINED = 1 << 6
_FLAG_PADDED_ROW = 1 << 7
_FLAG_CANONICALIZE = 1 << 8
_FLAG_STATE_INOUT = 1 << 17


def _reason(name: str) -> int:
    key = f"LITENPU_LIVENESS_REASON_{name}"
    if key not in _REASON_ENUM:
        raise KeyError(key)
    return _REASON_ENUM[key]


def _role(name: str) -> int:
    key = f"LITENPU_LIVENESS_ROLE_{name}"
    if key not in _ROLE_ENUM:
        raise KeyError(key)
    return _ROLE_ENUM[key]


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
    src = work / "d2a_1_state_inout_probe.c"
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
            cwd=str(_REPO_ROOT),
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
    out = work / "d2a_1_state_inout_probe"
    proc = subprocess.run(
        [cc, "-O0", "-pthread", *objs, "-lm", "-o", str(out)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Link failed:\n{proc.stdout}{proc.stderr}")
    return out


# Synthetic v6 Plan Fixture Builders ------------------------------------------------------------

def _buffer_slots(sizes: dict[int, int] | None = None) -> tuple[ps.BufferSlot, ...]:
    default_sizes = {
        0: 512,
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
    valid_m: int | None = None,
    valid_n: int | None = None,
    byte_strides: tuple[int, ...] | None = None,
    elem_strides: tuple[int, ...] | None = None,
) -> ps.TensorDesc:
    elem_bytes = 1 if dtype in (int(DType.INT8), int(DType.UINT8)) else 4
    vm = int(rows) if valid_m is None else int(valid_m)
    vn = int(cols) if valid_n is None else int(valid_n)
    bs = (
        (int(row_stride), int(elem_bytes), 0, 0, 0, 0)
        if byte_strides is None
        else tuple(list(byte_strides) + [0] * (6 - len(byte_strides)))
    )
    es = (
        (int(cols), 1, 0, 0, 0, 0)
        if elem_strides is None
        else tuple(list(elem_strides) + [0] * (6 - len(elem_strides)))
    )
    return ps.TensorDesc(
        addr=0,
        offset_bytes=int(offset),
        row_stride_bytes=int(row_stride),
        valid_m=vm,
        valid_n=vn,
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
        elem_strides=es,
        byte_strides=bs,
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
        dtype=int(dtype),
        zp=0,
        ndim=int(ndim),
        arena_offset=int(arena_offset),
        byte_size=int(byte_size),
        row_stride_bytes=int(row_stride),
        scale=1.0,
        shape0=shape4[0],
        shape1=shape4[1],
        shape2=shape4[2],
        shape3=shape4[3],
        name=name,
        layout=int(layout),
        prepack_kind=int(prepack_kind),
        prepack_pad_value=0,
        prepack_flags=0,
    )


@dataclass(frozen=True)
class _StepSpec:
    kind: int
    engine_id: int
    op_type: int
    accesses: tuple[tuple[int, int, int, int], ...]
    layer_flags: int = 1
    template_offset: int = 0
    template_size: int = 0


def _op_record(op_type: int, *, layer_flags: int = 1, dtype: int = int(DType.INT8)) -> pp.OpRecord:
    return pp.OpRecord(
        op_type=int(op_type),
        in_dtype=int(dtype),
        w_dtype=int(DType.INT8),
        out_dtype=int(dtype),
        layer_flags=int(layer_flags),
        clamp_min=-128,
        clamp_max=127,
    )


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
        tuple(_op_record(s.op_type, layer_flags=s.layer_flags) for s in steps)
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
            template_offset=int(spec.template_offset),
            template_size=int(spec.template_size),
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
        0,
        len(buffers_t),
        0,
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


def _build_fixtures(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    read = int(ps.AccessMode.READ)
    write = int(ps.AccessMode.WRITE)
    hw = int(ps.StepKind.COMPUTE_HW)
    cpu = int(ps.StepKind.COMPUTE_CPU)
    quant = int(ps.StepKind.QUANTIZE)
    dequant = int(ps.StepKind.DEQUANTIZE)
    copy_strided = int(ps.StepKind.COPY_STRIDED)
    pad_tail = int(ps.StepKind.PAD_TAIL)
    compact_rows = int(ps.StepKind.COMPACT_ROWS)
    eng_tile = int(ps.EngineId.TILE)
    eng_pw = int(ps.EngineId.POINTWISE)
    eng_cpu = int(ps.EngineId.CPU)
    op_gemm = int(OpType.GEMM)
    op_add = int(OpType.ELEMWISE_ADD)
    im2col_flag = 1 | 4  # LP_LAYER_FLAG_IM2COL_NEEDED = 4

    fx: dict[str, Path] = {}

    # 1. Positive: single valid STATE_INOUT v0 plan (slot 0 in, slot 5 out).
    fx["state_valid_single"] = _write_liveness_fixture(
        root / "state_valid_single.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
                template_offset=0, template_size=64,
            ),
        ),
    )

    # 2. Positive: realistic multi-IO stateful graph (x + state -> y + state).
    fx["state_valid_multi_io"] = _write_liveness_fixture(
        root / "state_valid_multi_io.lnfx",
        io_records=(
            _io_rec("INPUT", arena_offset=0, byte_size=64, name="x"),
            _io_rec("STATE_INOUT", arena_offset=64, byte_size=64, name="state"),
            _io_rec("OUTPUT", arena_offset=0, byte_size=64, name="y"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=0, offset=64, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=64, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
                template_offset=0, template_size=64,
            ),
            _StepSpec(
                kind=hw, engine_id=eng_pw, op_type=op_add,
                accesses=((0, read, 0, 64), (0, read, 64, 64), (5, write, 64, 64)),
                template_offset=64, template_size=64,
            ),
        ),
    )

    # 3. Negative: 2 STATE_INOUT records -> STATE_MULTI.
    fx["state_multi"] = _write_liveness_fixture(
        root / "state_multi.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="s0"),
            _io_rec("STATE_INOUT", arena_offset=64, byte_size=64, name="s1"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
            _tensor_desc(slot=0, offset=64, byte_len=64),
            _tensor_desc(slot=5, offset=64, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=(
                    (0, read, 0, 64), (5, write, 0, 64),
                    (0, read, 64, 64), (5, write, 64, 64),
                ),
            ),
        ),
    )

    # 4. Negative: CPU fallback step present -> STATE_CPU_FALLBACK.
    fx["state_cpu_fallback"] = _write_liveness_fixture(
        root / "state_cpu_fallback.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (4, write, 0, 64)),
                template_offset=0, template_size=64,
            ),
            _StepSpec(
                kind=cpu, engine_id=eng_cpu, op_type=op_add,
                accesses=((4, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 5. Negative: plan QUANTIZE and DEQUANTIZE steps -> STATE_QUANT_STEP.
    for tag, skind in (("state_quant_step", quant), ("state_dequant_step", dequant)):
        fx[tag] = _write_liveness_fixture(
            root / f"{tag}.lnfx",
            io_records=(
                _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
            ),
            tensors=(
                _tensor_desc(slot=0, offset=0, byte_len=64),
                _tensor_desc(slot=5, offset=0, byte_len=64),
            ),
            steps=(
                _StepSpec(
                    kind=skind, engine_id=eng_cpu, op_type=op_add,
                    accesses=((0, read, 0, 64), (4, write, 0, 64)),
                ),
                _StepSpec(
                    kind=hw, engine_id=eng_tile, op_type=op_gemm,
                    accesses=((4, read, 0, 64), (5, write, 0, 64)),
                    template_offset=0, template_size=64,
                ),
            ),
        )

    # 6. Negative: layout/prepass/multi-segment steps -> STATE_LAYOUT_STEP.
    for tag, skind in (
        ("state_layout_copy_strided", copy_strided),
        ("state_layout_pad_tail", pad_tail),
        ("state_layout_compact_rows", compact_rows),
    ):
        fx[tag] = _write_liveness_fixture(
            root / f"{tag}.lnfx",
            io_records=(
                _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
            ),
            tensors=(
                _tensor_desc(slot=0, offset=0, byte_len=64),
                _tensor_desc(slot=5, offset=0, byte_len=64),
            ),
            steps=(
                _StepSpec(
                    kind=skind, engine_id=eng_cpu, op_type=op_add,
                    accesses=((0, read, 0, 64), (4, write, 0, 64)),
                ),
                _StepSpec(
                    kind=hw, engine_id=eng_tile, op_type=op_gemm,
                    accesses=((4, read, 0, 64), (5, write, 0, 64)),
                    template_offset=0, template_size=64,
                ),
            ),
        )

    fx["state_hw_prepass"] = _write_liveness_fixture(
        root / "state_hw_prepass.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
                layer_flags=im2col_flag,
                template_offset=0, template_size=64,
            ),
        ),
    )

    fx["state_multi_segment"] = _write_liveness_fixture(
        root / "state_multi_segment.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (4, write, 0, 64)),
                template_offset=0, template_size=64,
            ),
            _StepSpec(
                kind=hw, engine_id=eng_pw, op_type=op_add,
                accesses=((4, read, 0, 64), (5, write, 0, 64)),
                template_offset=128, template_size=64,  # disjoint gap [64..128)
            ),
        ),
    )

    # 7. Negative: prepack on state record -> STATE_PREPACK.
    fx["state_prepack"] = _write_liveness_fixture(
        root / "state_prepack.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, prepack_kind=1, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 8. Negative: non-RAW layout (NCHW) and packed4 dtype -> STATE_NON_RAW.
    fx["state_non_raw_nchw"] = _write_liveness_fixture(
        root / "state_non_raw_nchw.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, layout=1, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )
    fx["state_packed4"] = _write_liveness_fixture(
        root / "state_packed4.lnfx",
        io_records=(
            _io_rec(
                "STATE_INOUT", dtype=int(DType.INT4), arena_offset=0,
                byte_size=64, shape=(8, 16), row_stride=8, name="state",
            ),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64, dtype=int(DType.INT4), rows=8, cols=16, row_stride=8),
            _tensor_desc(slot=5, offset=0, byte_len=64, dtype=int(DType.INT4), rows=8, cols=16, row_stride=8),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 9. Negative: padded-row and strided RAW -> STATE_NOT_CONTIGUOUS.
    fx["state_padded_row"] = _write_liveness_fixture(
        root / "state_padded_row.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, row_stride=32, shape=(4, 16), name="state"),
        ),
        tensors=(
            _tensor_desc(
                slot=0, offset=0, byte_len=128, rows=4, cols=16, row_stride=32,
                layout_kind=int(ps.LayoutKind.PADDED_ROW),
            ),
            _tensor_desc(
                slot=5, offset=0, byte_len=128, rows=4, cols=16, row_stride=32,
                layout_kind=int(ps.LayoutKind.PADDED_ROW),
            ),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 128), (5, write, 0, 128)),
            ),
        ),
    )
    fx["state_strided_desc"] = _write_liveness_fixture(
        root / "state_strided_desc.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, row_stride=16, shape=(4, 16), name="state"),
        ),
        tensors=(
            _tensor_desc(
                slot=0, offset=0, byte_len=64, rows=4, cols=16, row_stride=16,
                byte_strides=(32, 1),
            ),
            _tensor_desc(
                slot=5, offset=0, byte_len=64, rows=4, cols=16, row_stride=16,
                byte_strides=(32, 1),
            ),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 10. Negative: misaligned offset, misaligned byte_size, zero byte_size -> STATE_ALIGNMENT.
    fx["state_misaligned_offset"] = _write_liveness_fixture(
        root / "state_misaligned_offset.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=16, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=16, byte_len=64),
            _tensor_desc(slot=5, offset=16, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 16, 64), (5, write, 16, 64)),
            ),
        ),
    )
    fx["state_misaligned_size"] = _write_liveness_fixture(
        root / "state_misaligned_size.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=32, shape=(2, 16), row_stride=16, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=32, rows=2, cols=16, row_stride=16),
            _tensor_desc(slot=5, offset=0, byte_len=32, rows=2, cols=16, row_stride=16),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 32), (5, write, 0, 32)),
            ),
        ),
    )
    fx["state_zero_bytes"] = _write_liveness_fixture(
        root / "state_zero_bytes.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=0, shape=(0, 16), row_stride=16, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 11. Negative: wrong buffer slot (ARENA slot 4) -> STATE_SLOT_INVALID.
    fx["state_wrong_slot"] = _write_liveness_fixture(
        root / "state_wrong_slot.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=4, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((4, read, 0, 64), (4, write, 0, 64)),
            ),
        ),
    )

    # 12. Negative: state-in/state-out shape mismatch -> STATE_PAIR_MISMATCH.
    fx["state_pair_shape_mismatch"] = _write_liveness_fixture(
        root / "state_pair_shape_mismatch.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, shape=(4, 16), row_stride=16, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64, rows=4, cols=16, row_stride=16),
            _tensor_desc(slot=5, offset=0, byte_len=64, rows=8, cols=8, row_stride=8),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 13. Negative: state-in overwritten in-place on slot 0 -> STATE_ACCESS_INVALID.
    fx["state_in_overwritten"] = _write_liveness_fixture(
        root / "state_in_overwritten.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
            _StepSpec(
                kind=hw, engine_id=eng_pw, op_type=op_add,
                accesses=((0, write, 0, 64),),
            ),
        ),
    )

    # 14. Negative: state-in never read -> STATE_ACCESS_INVALID.
    fx["state_in_never_read"] = _write_liveness_fixture(
        root / "state_in_never_read.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((5, write, 0, 64),),
            ),
        ),
    )

    # 15. Negative: state-out never written -> OUTPUT_NEVER_WRITTEN.
    fx["state_out_never_written"] = _write_liveness_fixture(
        root / "state_out_never_written.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64),),
            ),
        ),
    )

    # 16. Negative: state-out read before write -> OUTPUT_READ_BEFORE_WRITE.
    fx["state_out_rbw"] = _write_liveness_fixture(
        root / "state_out_rbw.lnfx",
        io_records=(
            _io_rec("STATE_INOUT", arena_offset=0, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, read, 0, 64)),
            ),
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
        ),
    )

    # 17. Negative: state-out aliases normal OUTPUT on slot 5 -> OUTPUT_OVERLAP_CONFLICT.
    fx["state_out_alias_normal_out"] = _write_liveness_fixture(
        root / "state_out_alias_normal_out.lnfx",
        io_records=(
            _io_rec("INPUT", arena_offset=0, byte_size=64, name="x"),
            _io_rec("OUTPUT", arena_offset=64, byte_size=64, name="y"),
            _io_rec("STATE_INOUT", arena_offset=64, byte_size=64, name="state"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=0, offset=64, byte_len=64),
            _tensor_desc(slot=5, offset=64, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (0, read, 64, 64), (5, write, 64, 64)),
            ),
        ),
    )

    # 18. Standard INPUT/OUTPUT regression fixture (with arena reuse on slot 0).
    fx["std_io_arena_reuse"] = _write_liveness_fixture(
        root / "std_io_arena_reuse.lnfx",
        io_records=(
            _io_rec("INPUT", arena_offset=0, byte_size=64, name="in"),
            _io_rec("OUTPUT", arena_offset=0, byte_size=64, name="out"),
        ),
        tensors=(
            _tensor_desc(slot=0, offset=0, byte_len=64),
            _tensor_desc(slot=5, offset=0, byte_len=64),
        ),
        steps=(
            _StepSpec(
                kind=hw, engine_id=eng_tile, op_type=op_gemm,
                accesses=((0, read, 0, 64), (5, write, 0, 64)),
            ),
            _StepSpec(
                kind=hw, engine_id=eng_pw, op_type=op_add,
                accesses=((0, write, 0, 64),),
            ),
        ),
    )

    # 19. Real compiled standard GEMM package for model wrapper parity check.
    cfg = HardwareConfig(features=HWFeature.FULL)
    rng = np.random.default_rng(2026122818)
    b = OnnxQDQGraphBuilder("d2a1_std_gemm", act_dtype=DType.INT8)
    x = b.qdq("X", "in", 0.03, -2)
    y = b.linear(rng, x, "fc", 16, 16, act="relu")
    m = b.finalize("X", (1, 8, 16), y, (1, 8, 16))
    comp = compile_onnx_to_package(m, hw_config=cfg)
    pkg_path = root / "std_gemm_model.pkg.bin"
    pkg_path.write_bytes(comp.pkg_bytes)
    fx["std_gemm_pkg"] = pkg_path

    return fx


_HARNESS_C = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_exec_core.h"
#include "litenpu_liveness.h"

#define P_LNFX_HDR_WORDS   10u
#define P_U32_BYTES        sizeof(uint32_t)
#define P_LNFX_HDR_BYTES   (P_LNFX_HDR_WORDS * P_U32_BYTES)
#define P_LNFX_MAGIC       0x58464E4Cu
#define P_LNFX_VERSION     1u
#define P_ARENA_BYTES      0x10000ULL
#define P_MOCK_URI         "mock://?features=0x1f&onchip_kb=0"
#define P_PHYS_BASE        0x10000000ULL
#define P_PHYS_UNALIGNED   0x10000008ULL

#define P_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return 1; \
        } \
    } while (0)

static uint32_t p_rd32(const uint8_t *p)
{
    return ((uint32_t)p[0]) | (((uint32_t)p[1]) << 8) |
           (((uint32_t)p[2]) << 16) | (((uint32_t)p[3]) << 24);
}

static uint8_t *p_read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;

    *len_out = 0u;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L) {
        (void)fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static int p_load_fixture(
    const char                    *path,
    uint8_t                      **blob_out,
    lp_loaded_package_t           *loaded,
    litenpu_v6_constants_header_t *cmeta)
{
    uint8_t *blob;
    size_t len = 0u;
    uint32_t w[P_LNFX_HDR_WORDS];
    uint32_t i;
    size_t off;
    uint64_t need = P_LNFX_HDR_BYTES;

    blob = p_read_file(path, &len);
    if (blob == NULL || len < P_LNFX_HDR_BYTES) {
        free(blob);
        return LITENPU_ERR_BOUNDS;
    }
    for (i = 0u; i < P_LNFX_HDR_WORDS; ++i) {
        w[i] = p_rd32(blob + (size_t)i * P_U32_BYTES);
    }
    if (w[0] != P_LNFX_MAGIC || w[1] != P_LNFX_VERSION) {
        free(blob);
        return LITENPU_ERR_BAD_PACKAGE;
    }
    need += (uint64_t)w[2] * LP_TENSOR_DESC_BYTES;
    need += (uint64_t)w[3] * LP_STEP_BYTES;
    need += (uint64_t)w[4] * LP_ACCESS_BYTES;
    need += (uint64_t)w[5] * LP_TILE_STAGE_BYTES;
    need += (uint64_t)w[6] * LP_BUFFER_SLOT_BYTES;
    need += (uint64_t)w[7] * P_U32_BYTES;
    need += (uint64_t)w[8];
    if (need != (uint64_t)len) {
        free(blob);
        return LITENPU_ERR_BOUNDS;
    }
    litenpu_drv_memzero(loaded, sizeof(*loaded));
    litenpu_drv_memzero(cmeta, sizeof(*cmeta));
    loaded->pkg = blob;
    loaded->pkg_bytes = (uint32_t)len;
    loaded->tensor_count = w[2];
    loaded->step_count = w[3];
    loaded->access_count = w[4];
    loaded->stage_count = w[5];
    loaded->buffer_count = w[6];
    loaded->waits_count = w[7];
    loaded->constants_bytes = w[8];
    loaded->plan.tensor_count = w[2];
    loaded->plan.step_count = w[3];
    loaded->plan.access_count = w[4];
    loaded->plan.stage_count = w[5];
    loaded->plan.buffer_count = w[6];
    loaded->plan.waits_count = w[7];
    loaded->plan.num_io = w[9];
    loaded->plan.total_arena_bytes = P_ARENA_BYTES;
    loaded->plan.num_inputs = w[9];
    loaded->plan.num_outputs = w[9];

    off = (size_t)P_LNFX_HDR_BYTES;
    loaded->tensors_raw = blob + off;
    off += (size_t)w[2] * LP_TENSOR_DESC_BYTES;
    loaded->steps_raw = blob + off;
    off += (size_t)w[3] * LP_STEP_BYTES;
    loaded->access_raw = blob + off;
    off += (size_t)w[4] * LP_ACCESS_BYTES;
    loaded->stage_raw = blob + off;
    off += (size_t)w[5] * LP_TILE_STAGE_BYTES;
    loaded->buffers_raw = blob + off;
    off += (size_t)w[6] * LP_BUFFER_SLOT_BYTES;
    loaded->waits_raw = blob + off;
    off += (size_t)w[7] * P_U32_BYTES;
    loaded->constants_raw = blob + off;
    *blob_out = blob;
    return litenpu_v6_parse_constants_header(loaded, cmeta);
}

static void p_make_view_req(
    const char                  *scenario,
    const litenpu_v6_io_record_t *rec,
    litenpu_liveness_view_req_t *req)
{
    litenpu_drv_memzero(req, sizeof(*req));
    req->has_view_info = true;
    req->require_ext_phys = true;
    req->allow_padded_canonicalize = false;
    req->required_align_bytes = (uint32_t)LITENPU_ALIGN_BYTES;
    req->view_info.view_dtype = rec->dtype;
    req->view_info.info_dtype = rec->dtype;
    req->view_info.view_layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    req->view_info.info_layout = rec->layout;
    req->view_info.layout_xform = 0u;
    req->view_info.dtype_matches_info = true;
    req->view_info.fp32_boundary_quant = false;
    req->view_info.needs_quant = false;
    req->view_info.packed4 = false;
    req->view_info.is_contiguous = true;
    req->view_info.phys_addr_valid = true;
    req->view_info.has_bo = true;
    req->view_info.elem_bytes = 1u;
    req->view_info.model_byte_size = rec->byte_size;
    req->view_info.bo_offset = 0ULL;
    req->view_info.phys_addr = P_PHYS_BASE;
    req->view_info.view_span_bytes = (uint64_t)rec->byte_size;

    if (strcmp(scenario, "view_quant") == 0) {
        req->view_info.needs_quant = true;
    } else if (strcmp(scenario, "view_xform") == 0) {
        req->view_info.layout_xform = 1u;
    } else if (strcmp(scenario, "view_nchw") == 0) {
        req->view_info.view_layout = (uint8_t)LITENPU_IO_LAYOUT_NCHW;
    } else if (strcmp(scenario, "view_strided") == 0) {
        req->view_info.is_contiguous = false;
    } else if (strcmp(scenario, "view_unaligned_phys") == 0) {
        req->view_info.phys_addr = P_PHYS_UNALIGNED;
    } else if (strcmp(scenario, "view_unaligned_bo_off") == 0) {
        req->view_info.bo_offset = 8ULL;
    } else if (strcmp(scenario, "view_align128") == 0) {
        req->required_align_bytes = 128u;
    }
}

static void p_print_res(const char *tag, int rc, const litenpu_liveness_result_t *r)
{
    printf("%s rc=%d eligible=%d plan=%d view=%d reason_code=%d reason_rc=%d "
           "flags=0x%x dir=%u role=%u slot=%u tensor=%u io_rec=%u in_idx=%u out_idx=%u "
           "in_read=%d out_def=%d reuse=%d alias=%d writers=%u readers=%u | %s\n",
           tag, rc, (int)r->eligible, (int)r->plan_eligible, (int)r->view_eligible,
           r->reason_code, litenpu_liveness_reason_rc(r->reason_code),
           (unsigned)r->flags, (unsigned)r->direction, (unsigned)r->evaluated_role,
           (unsigned)r->buffer_slot, (unsigned)r->tensor_index,
           (unsigned)r->io_record_index, (unsigned)r->input_index,
           (unsigned)r->output_index, (int)r->input_initial_read,
           (int)r->output_fully_defined, (int)r->arena_reuse_disjoint,
           (int)r->alias_overlap, (unsigned)r->writer_steps,
           (unsigned)r->reader_steps, r->reason != NULL ? r->reason : "(null)");
}

static int mode_eval_io_role(int argc, char **argv)
{
    uint8_t *blob = NULL;
    lp_loaded_package_t loaded;
    litenpu_v6_constants_header_t cmeta;
    litenpu_liveness_result_t res;
    litenpu_liveness_view_req_t req;
    const litenpu_liveness_view_req_t *req_ptr = NULL;
    litenpu_liveness_role_t role;
    uint32_t io_idx;
    const char *scenario;
    int rc;

    if (argc != 6) {
        return 2;
    }
    role = (litenpu_liveness_role_t)atoi(argv[3]);
    io_idx = (uint32_t)atoi(argv[4]);
    scenario = argv[5];
    P_CHECK(p_load_fixture(argv[2], &blob, &loaded, &cmeta) == LITENPU_OK, "load fixture");
    if (strcmp(scenario, "plan") != 0) {
        litenpu_v6_io_record_t rec;
        uint32_t io_count = cmeta.io_records_size >> LITENPU_LIVENESS_IO_RECORD_SHIFT;
        uint32_t rec_i = 0u;
        if (role == LITENPU_LIVENESS_ROLE_AUTO && io_idx < io_count) {
            rec_i = io_idx;
        } else {
            uint32_t seen = 0u;
            uint32_t i;
            for (i = 0u; i < io_count; ++i) {
                litenpu_v6_io_record_t tmp;
                if (litenpu_v6_read_io_record(&loaded, &cmeta, i, &tmp) == LITENPU_OK) {
                    bool match = (role == LITENPU_LIVENESS_ROLE_OUTPUT)
                        ? (tmp.direction == (uint8_t)LITENPU_IO_DIR_OUTPUT ||
                           tmp.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT)
                        : (tmp.direction == (uint8_t)LITENPU_IO_DIR_INPUT ||
                           tmp.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT);
                    if (match) {
                        if (seen == io_idx) {
                            rec_i = i;
                            break;
                        }
                        seen += 1u;
                    }
                }
            }
        }
        P_CHECK(litenpu_v6_read_io_record(&loaded, &cmeta, rec_i, &rec) == LITENPU_OK, "read rec");
        p_make_view_req(scenario, &rec, &req);
        req_ptr = &req;
    }
    litenpu_drv_memzero(&res, sizeof(res));
    rc = litenpu_liveness_eval_io_role(&loaded, &cmeta, role, io_idx, req_ptr, &res);
    p_print_res("ROLE", rc, &res);
    free(blob);
    return 0;
}

static int mode_eval_record_role(int argc, char **argv)
{
    uint8_t *blob = NULL;
    lp_loaded_package_t loaded;
    litenpu_v6_constants_header_t cmeta;
    litenpu_liveness_result_t res;
    litenpu_liveness_role_t role;
    uint32_t rec_idx;
    int rc;

    if (argc != 5) {
        return 2;
    }
    rec_idx = (uint32_t)atoi(argv[3]);
    role = (litenpu_liveness_role_t)atoi(argv[4]);
    P_CHECK(p_load_fixture(argv[2], &blob, &loaded, &cmeta) == LITENPU_OK, "load fixture");
    litenpu_drv_memzero(&res, sizeof(res));
    rc = litenpu_liveness_eval_record_role(&loaded, &cmeta, rec_idx, role, NULL, &res);
    p_print_res("REC", rc, &res);
    free(blob);
    return 0;
}

static int mode_eval_legacy(int argc, char **argv)
{
    uint8_t *blob = NULL;
    lp_loaded_package_t loaded;
    litenpu_v6_constants_header_t cmeta;
    litenpu_liveness_result_t res;
    uint8_t is_output;
    uint32_t io_idx;
    int rc;

    if (argc != 5) {
        return 2;
    }
    is_output = (uint8_t)atoi(argv[3]);
    io_idx = (uint32_t)atoi(argv[4]);
    P_CHECK(p_load_fixture(argv[2], &blob, &loaded, &cmeta) == LITENPU_OK, "load fixture");
    litenpu_drv_memzero(&res, sizeof(res));
    rc = litenpu_liveness_eval_io(&loaded, &cmeta, is_output, io_idx, NULL, &res);
    p_print_res("LEGACY", rc, &res);
    free(blob);
    return 0;
}

static int mode_analyze_all(int argc, char **argv)
{
    uint8_t *blob = NULL;
    lp_loaded_package_t loaded;
    litenpu_v6_constants_header_t cmeta;
    litenpu_liveness_result_t results[LP_MAX_IO];
    uint32_t count = 0u;
    uint32_t i;
    int rc;

    if (argc != 3) {
        return 2;
    }
    P_CHECK(p_load_fixture(argv[2], &blob, &loaded, &cmeta) == LITENPU_OK, "load fixture");
    litenpu_drv_memzero(results, sizeof(results));
    rc = litenpu_liveness_analyze_plan(&loaded, &cmeta, NULL, results, (uint32_t)LP_MAX_IO, &count);
    printf("COUNT rc=%d count=%u\n", rc, (unsigned)count);
    for (i = 0u; i < count && i < (uint32_t)LP_MAX_IO; ++i) {
        char tag[16];
        (void)snprintf(tag, sizeof(tag), "ALL_%u", (unsigned)i);
        p_print_res(tag, rc, &results[i]);
    }
    free(blob);
    return 0;
}

static int mode_model_wrapper(int argc, char **argv)
{
    uint8_t *pkg = NULL;
    size_t pkg_len = 0u;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    const litenpu_rt_model_t *rt = NULL;
    litenpu_liveness_result_t r_role, r_plan, r_applied, r_legacy;
    litenpu_io_info_t info;
    litenpu_liveness_view_req_t req;
    litenpu_v6_io_record_t fake_rec;
    int rc;

    if (argc != 3) {
        return 2;
    }
    pkg = p_read_file(argv[2], &pkg_len);
    P_CHECK(pkg != NULL && pkg_len > 0u, "read model pkg");
    P_CHECK(litenpu_open_uri(P_MOCK_URI, NULL, &dev) == LITENPU_OK && dev != NULL, "open mock");
    P_CHECK(litenpu_model_load_buffer(dev, pkg, pkg_len, NULL, &model) == LITENPU_OK && model != NULL,
            "load model");
    rt = litenpu_model_get_rt_model(model);
    P_CHECK(rt != NULL, "rt_model");

    /* Verify input 0 parity across eval_model_io_role, eval_model_io_plan_role+apply, and eval_model_io */
    litenpu_drv_memzero(&info, sizeof(info));
    P_CHECK(litenpu_model_get_input_info(model, 0u, &info) == LITENPU_OK, "in0 info");
    litenpu_drv_memzero(&fake_rec, sizeof(fake_rec));
    fake_rec.dtype = info.dtype;
    fake_rec.layout = info.layout;
    fake_rec.byte_size = info.byte_size;
    p_make_view_req("view_ok", &fake_rec, &req);

    rc = litenpu_liveness_eval_model_io_role(rt, LITENPU_LIVENESS_ROLE_INPUT, 0u, &req, &r_role);
    P_CHECK(rc == LITENPU_OK && r_role.eligible && r_role.evaluated_role == LITENPU_LIVENESS_ROLE_INPUT,
            "model in0 role");
    rc = litenpu_liveness_eval_model_io_plan_role(rt, LITENPU_LIVENESS_ROLE_INPUT, 0u, &r_plan);
    P_CHECK(rc == LITENPU_OK && r_plan.plan_eligible && r_plan.evaluated_role == LITENPU_LIVENESS_ROLE_INPUT,
            "model in0 plan_role");
    rc = litenpu_liveness_apply_view_req(&r_plan, &req, &r_applied);
    P_CHECK(rc == LITENPU_OK && r_applied.eligible && r_applied.reason_code == r_role.reason_code,
            "model in0 apply parity");
    rc = litenpu_liveness_eval_model_io(rt, 0u, 0u, &req, &r_legacy);
    P_CHECK(rc == LITENPU_OK && r_legacy.eligible && r_legacy.reason_code == r_role.reason_code &&
            r_legacy.evaluated_role == r_role.evaluated_role,
            "model in0 legacy parity");

    /* Verify output 0 parity */
    litenpu_drv_memzero(&info, sizeof(info));
    P_CHECK(litenpu_model_get_output_info(model, 0u, &info) == LITENPU_OK, "out0 info");
    fake_rec.dtype = info.dtype;
    fake_rec.layout = info.layout;
    fake_rec.byte_size = info.byte_size;
    p_make_view_req("view_ok", &fake_rec, &req);

    rc = litenpu_liveness_eval_model_io_role(rt, LITENPU_LIVENESS_ROLE_OUTPUT, 0u, &req, &r_role);
    P_CHECK(rc == LITENPU_OK && r_role.eligible && r_role.evaluated_role == LITENPU_LIVENESS_ROLE_OUTPUT,
            "model out0 role");
    rc = litenpu_liveness_eval_model_io_plan_role(rt, LITENPU_LIVENESS_ROLE_OUTPUT, 0u, &r_plan);
    P_CHECK(rc == LITENPU_OK && r_plan.plan_eligible && r_plan.evaluated_role == LITENPU_LIVENESS_ROLE_OUTPUT,
            "model out0 plan_role");
    rc = litenpu_liveness_apply_view_req(&r_plan, &req, &r_applied);
    P_CHECK(rc == LITENPU_OK && r_applied.eligible && r_applied.reason_code == r_role.reason_code,
            "model out0 apply parity");
    rc = litenpu_liveness_eval_model_io(rt, 1u, 0u, &req, &r_legacy);
    P_CHECK(rc == LITENPU_OK && r_legacy.eligible && r_legacy.reason_code == r_role.reason_code &&
            r_legacy.evaluated_role == r_role.evaluated_role,
            "model out0 legacy parity");

    /* Invalid role enum must fail with LITENPU_ERR_INVALID_ARG */
    rc = litenpu_liveness_eval_model_io_role(rt, (litenpu_liveness_role_t)99, 0u, NULL, &r_role);
    P_CHECK(rc == LITENPU_ERR_INVALID_ARG &&
            r_role.reason_code == (int)LITENPU_LIVENESS_REASON_INVALID_ARG,
            "invalid role rejected");

    printf("MODEL_WRAPPER_OK\n");
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        return 2;
    }
    if (strcmp(argv[1], "role") == 0) {
        return mode_eval_io_role(argc, argv);
    }
    if (strcmp(argv[1], "rec") == 0) {
        return mode_eval_record_role(argc, argv);
    }
    if (strcmp(argv[1], "legacy") == 0) {
        return mode_eval_legacy(argc, argv);
    }
    if (strcmp(argv[1], "all") == 0) {
        return mode_analyze_all(argc, argv);
    }
    if (strcmp(argv[1], "model") == 0) {
        return mode_model_wrapper(argc, argv);
    }
    return 2;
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


class TestD2A1StateInoutLiveness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls.probe = _compile_probe(WORK_ROOT, _HARNESS_C)
        cls.fx = _build_fixtures(FIXTURE_ROOT)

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

    def _eval_role(self, fixture: str, role_name: str, io_idx: int, scenario: str = "plan") -> dict[str, str]:
        proc = self._run("role", str(self.fx[fixture]), str(_role(role_name)), str(io_idx), scenario)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("ROLE ")]
        self.assertEqual(len(lines), 1, msg=proc.stdout)
        return _parse_kv_line(lines[0])

    def _eval_rec(self, fixture: str, rec_idx: int, role_name: str) -> dict[str, str]:
        proc = self._run("rec", str(self.fx[fixture]), str(rec_idx), str(_role(role_name)))
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("REC ")]
        self.assertEqual(len(lines), 1, msg=proc.stdout)
        return _parse_kv_line(lines[0])

    def _eval_legacy(self, fixture: str, is_output: int, io_idx: int) -> dict[str, str]:
        proc = self._run("legacy", str(self.fx[fixture]), str(is_output), str(io_idx))
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("LEGACY ")]
        self.assertEqual(len(lines), 1, msg=proc.stdout)
        return _parse_kv_line(lines[0])

    def test_01_valid_single_state_inout_role_aware_positive_and_responsibility_split(self) -> None:
        # Standalone single STATE_INOUT v0 plan passes for BOTH ROLE_INPUT and ROLE_OUTPUT.
        for role_name, expected_slot, expected_tensor in (
            ("INPUT", "0", "0"),
            ("OUTPUT", "5", "1"),
        ):
            r_plan = self._eval_role("state_valid_single", role_name, 0, "plan")
            self.assertEqual(r_plan["rc"], "0", msg=r_plan)
            self.assertEqual(r_plan["eligible"], "1", msg=r_plan)
            self.assertEqual(r_plan["plan"], "1", msg=r_plan)
            self.assertEqual(r_plan["reason_code"], str(_reason("OK")), msg=r_plan)
            self.assertEqual(r_plan["reason"], "direct-IO eligible", msg=r_plan)
            self.assertEqual(r_plan["role"], str(_role(role_name)), msg=r_plan)
            self.assertEqual(r_plan["slot"], expected_slot, msg=r_plan)
            self.assertEqual(r_plan["tensor"], expected_tensor, msg=r_plan)
            self.assertTrue(int(r_plan["flags"], 16) & _FLAG_STATE_INOUT, msg=r_plan)
            self.assertTrue(int(r_plan["flags"], 16) & _FLAG_ELIGIBLE, msg=r_plan)

            # With single-view aligned RAW requirements (same phys_addr for both calls
            # proves liveness does NOT compare caller BO range overlap: ADR-0018 §3).
            r_view = self._eval_role("state_valid_single", role_name, 0, "view_ok")
            self.assertEqual(r_view["rc"], "0", msg=r_view)
            self.assertEqual(r_view["eligible"], "1", msg=r_view)
            self.assertEqual(r_view["view"], "1", msg=r_view)
            self.assertEqual(r_view["reason_code"], str(_reason("OK")), msg=r_view)
            self.assertEqual(r_view["role"], str(_role(role_name)), msg=r_view)
            self.assertEqual(r_view["slot"], expected_slot, msg=r_view)

            # Direct record API and legacy eval_io(is_output) agree identically.
            r_rec = self._eval_rec("state_valid_single", 0, role_name)
            self.assertEqual(r_rec["eligible"], "1", msg=r_rec)
            self.assertEqual(r_rec["slot"], expected_slot, msg=r_rec)
            r_leg = self._eval_legacy("state_valid_single", 1 if role_name == "OUTPUT" else 0, 0)
            self.assertEqual(r_leg["eligible"], "1", msg=r_leg)
            self.assertEqual(r_leg["slot"], expected_slot, msg=r_leg)
            self.assertEqual(r_leg["role"], str(_role(role_name)), msg=r_leg)

        # Realistic multi-IO recurrent plan (x + state -> y + state):
        rx = self._eval_role("state_valid_multi_io", "INPUT", 0, "view_ok")
        rs_in = self._eval_role("state_valid_multi_io", "INPUT", 1, "view_ok")
        ry = self._eval_role("state_valid_multi_io", "OUTPUT", 0, "view_ok")
        rs_out = self._eval_role("state_valid_multi_io", "OUTPUT", 1, "view_ok")
        for tag, r, slot in (("x", rx, "0"), ("s_in", rs_in, "0"), ("y", ry, "5"), ("s_out", rs_out, "5")):
            self.assertEqual(r["eligible"], "1", msg=f"{tag}: {r}")
            self.assertEqual(r["reason_code"], str(_reason("OK")), msg=f"{tag}: {r}")
            self.assertEqual(r["slot"], slot, msg=f"{tag}: {r}")
        self.assertEqual(rs_in["in_read"], "1")
        self.assertEqual(rs_out["out_def"], "1")
        self.assertEqual(rs_in["role"], str(_role("INPUT")))
        self.assertEqual(rs_out["role"], str(_role("OUTPUT")))

    def test_02_role_auto_and_role_mismatch_rejections(self) -> None:
        # STATE_INOUT queried with ROLE_AUTO rejects cleanly with STATE_ROLE_REQUIRED.
        r_auto = self._eval_role("state_valid_single", "AUTO", 0, "plan")
        self.assertEqual(r_auto["rc"], "0")
        self.assertEqual(r_auto["eligible"], "0")
        self.assertEqual(r_auto["plan"], "0")
        self.assertEqual(r_auto["role"], str(_role("AUTO")))
        self.assertEqual(r_auto["reason_code"], str(_reason("STATE_ROLE_REQUIRED")))
        self.assertEqual(r_auto["reason"], "STATE_INOUT requires explicit input or output role")

        r_rec_auto = self._eval_rec("state_valid_single", 0, "AUTO")
        self.assertEqual(r_rec_auto["eligible"], "0")
        self.assertEqual(r_rec_auto["reason_code"], str(_reason("STATE_ROLE_REQUIRED")))

        # analyze_plan enumerates with ROLE_AUTO: standard IOs pass, STATE_INOUT rejects ROLE_REQUIRED.
        proc = self._run("all", str(self.fx["state_valid_multi_io"]))
        lines = {
            ln.split()[0]: _parse_kv_line(ln)
            for ln in proc.stdout.splitlines()
            if ln.startswith("ALL_")
        }
        self.assertEqual(lines["ALL_0"]["eligible"], "1")
        self.assertEqual(lines["ALL_0"]["role"], str(_role("INPUT")))
        self.assertEqual(lines["ALL_1"]["eligible"], "0")
        self.assertEqual(lines["ALL_1"]["reason_code"], str(_reason("STATE_ROLE_REQUIRED")))
        self.assertEqual(lines["ALL_2"]["eligible"], "1")
        self.assertEqual(lines["ALL_2"]["role"], str(_role("OUTPUT")))

        # Explicit role mismatch on standard INPUT / OUTPUT records -> ROLE_MISMATCH.
        r_in_as_out = self._eval_rec("std_io_arena_reuse", 0, "OUTPUT")
        self.assertEqual(r_in_as_out["eligible"], "0")
        self.assertEqual(r_in_as_out["reason_code"], str(_reason("ROLE_MISMATCH")))
        self.assertEqual(r_in_as_out["reason"], "caller liveness role mismatches IO record direction")

        r_out_as_in = self._eval_rec("std_io_arena_reuse", 1, "INPUT")
        self.assertEqual(r_out_as_in["eligible"], "0")
        self.assertEqual(r_out_as_in["reason_code"], str(_reason("ROLE_MISMATCH")))

        # Out-of-range role value -> API error INVALID_ARG.
        proc_bad = self._run("role", str(self.fx["state_valid_single"]), "99", "0", "plan")
        r_bad = _parse_kv_line(proc_bad.stdout.splitlines()[0])
        self.assertNotEqual(r_bad["rc"], "0")
        self.assertEqual(r_bad["eligible"], "0")
        self.assertEqual(r_bad["reason_code"], str(_reason("INVALID_ARG")))

    def test_03_state_inout_plan_and_step_negatives(self) -> None:
        cases = (
            ("state_multi", "STATE_MULTI", "multiple STATE_INOUT records unsupported in v0"),
            ("state_cpu_fallback", "STATE_CPU_FALLBACK",
             "STATE_INOUT requires pure-HW plan without CPU fallback layers"),
            ("state_quant_step", "STATE_QUANT_STEP",
             "STATE_INOUT unsupported with plan quantize/dequantize steps"),
            ("state_dequant_step", "STATE_QUANT_STEP",
             "STATE_INOUT unsupported with plan quantize/dequantize steps"),
            ("state_layout_copy_strided", "STATE_LAYOUT_STEP",
             "STATE_INOUT requires pure-HW single-segment plan without layout/prepass steps"),
            ("state_layout_pad_tail", "STATE_LAYOUT_STEP",
             "STATE_INOUT requires pure-HW single-segment plan without layout/prepass steps"),
            ("state_layout_compact_rows", "STATE_LAYOUT_STEP",
             "STATE_INOUT requires pure-HW single-segment plan without layout/prepass steps"),
            ("state_hw_prepass", "STATE_LAYOUT_STEP",
             "STATE_INOUT requires pure-HW single-segment plan without layout/prepass steps"),
            ("state_multi_segment", "STATE_LAYOUT_STEP",
             "STATE_INOUT requires pure-HW single-segment plan without layout/prepass steps"),
            ("state_prepack", "STATE_PREPACK",
             "STATE_INOUT unsupported with input prepack staging"),
        )
        for fx_name, expected_reason, expected_text in cases:
            for role_name in ("INPUT", "OUTPUT"):
                with self.subTest(fixture=fx_name, role=role_name):
                    r = self._eval_role(fx_name, role_name, 0, "plan")
                    self.assertEqual(r["rc"], "0", msg=r)
                    self.assertEqual(r["eligible"], "0", msg=r)
                    self.assertEqual(r["plan"], "0", msg=r)
                    self.assertEqual(r["reason_code"], str(_reason(expected_reason)), msg=r)
                    self.assertEqual(r["reason"], expected_text, msg=r)
                    self.assertNotEqual(r["reason_rc"], "0", msg=r)

    def test_04_state_inout_layout_alignment_slot_pair_access_and_view_negatives(self) -> None:
        both_role_cases = (
            ("state_non_raw_nchw", "STATE_NON_RAW"),
            ("state_packed4", "STATE_NON_RAW"),
            ("state_padded_row", "STATE_NOT_CONTIGUOUS"),
            ("state_strided_desc", "STATE_NOT_CONTIGUOUS"),
            ("state_misaligned_offset", "STATE_ALIGNMENT"),
            ("state_misaligned_size", "STATE_ALIGNMENT"),
            ("state_zero_bytes", "STATE_ALIGNMENT"),
            ("state_wrong_slot", "STATE_SLOT_INVALID"),
            ("state_pair_shape_mismatch", "STATE_PAIR_MISMATCH"),
        )
        for fx_name, expected_reason in both_role_cases:
            for role_name in ("INPUT", "OUTPUT"):
                with self.subTest(fixture=fx_name, role=role_name):
                    r = self._eval_role(fx_name, role_name, 0, "plan")
                    self.assertEqual(r["rc"], "0", msg=r)
                    self.assertEqual(r["eligible"], "0", msg=r)
                    self.assertEqual(r["plan"], "0", msg=r)
                    self.assertEqual(r["reason_code"], str(_reason(expected_reason)), msg=r)

        # Input-role access negatives: slot 0 overwritten in-place or never read.
        for fx_name in ("state_in_overwritten", "state_in_never_read"):
            r_in = self._eval_role(fx_name, "INPUT", 0, "plan")
            self.assertEqual(r_in["eligible"], "0", msg=r_in)
            self.assertEqual(r_in["reason_code"], str(_reason("STATE_ACCESS_INVALID")), msg=r_in)

        # Output-role def-use negatives: never written and read-before-write.
        r_never = self._eval_role("state_out_never_written", "OUTPUT", 0, "plan")
        self.assertEqual(r_never["eligible"], "0", msg=r_never)
        self.assertEqual(r_never["reason_code"], str(_reason("OUTPUT_NEVER_WRITTEN")), msg=r_never)

        r_rbw = self._eval_role("state_out_rbw", "OUTPUT", 0, "plan")
        self.assertEqual(r_rbw["eligible"], "0", msg=r_rbw)
        self.assertEqual(r_rbw["reason_code"], str(_reason("OUTPUT_READ_BEFORE_WRITE")), msg=r_rbw)

        # Role-aware cross-IO alias: normal OUTPUT on slot 5 aliases STATE_INOUT output on slot 5.
        r_y = self._eval_role("state_out_alias_normal_out", "OUTPUT", 0, "plan")
        self.assertEqual(r_y["eligible"], "0", msg=r_y)
        self.assertEqual(r_y["alias"], "1", msg=r_y)
        self.assertEqual(r_y["reason_code"], str(_reason("OUTPUT_OVERLAP_CONFLICT")), msg=r_y)

        r_s = self._eval_role("state_out_alias_normal_out", "OUTPUT", 1, "plan")
        self.assertEqual(r_s["eligible"], "0", msg=r_s)
        self.assertEqual(r_s["alias"], "1", msg=r_s)
        self.assertEqual(r_s["reason_code"], str(_reason("OUTPUT_OVERLAP_CONFLICT")), msg=r_s)

        # View-level negatives on a valid STATE_INOUT plan.
        view_cases = (
            ("view_quant", "INPUT", "VIEW_NEEDS_QUANT"),
            ("view_quant", "OUTPUT", "VIEW_NEEDS_QUANT"),
            ("view_xform", "INPUT", "VIEW_LAYOUT_XFORM"),
            ("view_xform", "OUTPUT", "VIEW_LAYOUT_XFORM"),
            ("view_nchw", "INPUT", "STATE_NON_RAW"),
            ("view_nchw", "OUTPUT", "STATE_NON_RAW"),
            ("view_strided", "INPUT", "VIEW_NOT_CONTIGUOUS"),
            ("view_strided", "OUTPUT", "VIEW_NOT_CONTIGUOUS"),
            ("view_unaligned_phys", "INPUT", "VIEW_ALIGNMENT"),
            ("view_unaligned_bo_off", "OUTPUT", "VIEW_ALIGNMENT"),
            # Output-role size alignment enforced even though direction==STATE_INOUT:
            ("view_align128", "OUTPUT", "VIEW_SIZE_ALIGNMENT"),
        )
        for scenario, role_name, expected_reason in view_cases:
            with self.subTest(scenario=scenario, role=role_name):
                r = self._eval_role("state_valid_single", role_name, 0, scenario)
                self.assertEqual(r["rc"], "0", msg=r)
                self.assertEqual(r["plan"], "1", msg=r)
                self.assertEqual(r["view"], "0", msg=r)
                self.assertEqual(r["eligible"], "0", msg=r)
                self.assertEqual(r["reason_code"], str(_reason(expected_reason)), msg=r)

    def test_05_standard_io_regression_and_model_wrapper_parity(self) -> None:
        # Standard INPUT with arena reuse still passes (STATE_INOUT read-only rule does not alter INPUT).
        r_in_role = self._eval_role("std_io_arena_reuse", "INPUT", 0, "plan")
        r_in_auto = self._eval_role("std_io_arena_reuse", "AUTO", 0, "plan")
        r_in_leg = self._eval_legacy("std_io_arena_reuse", 0, 0)
        for r in (r_in_role, r_in_auto, r_in_leg):
            self.assertEqual(r["eligible"], "1", msg=r)
            self.assertEqual(r["reason_code"], str(_reason("OK")), msg=r)
            self.assertEqual(r["reuse"], "1", msg=r)
            self.assertEqual(r["role"], str(_role("INPUT")), msg=r)

        r_out_role = self._eval_role("std_io_arena_reuse", "OUTPUT", 0, "plan")
        r_out_auto = self._eval_role("std_io_arena_reuse", "AUTO", 1, "plan")
        r_out_leg = self._eval_legacy("std_io_arena_reuse", 1, 0)
        for r in (r_out_role, r_out_auto, r_out_leg):
            self.assertEqual(r["eligible"], "1", msg=r)
            self.assertEqual(r["reason_code"], str(_reason("OK")), msg=r)
            self.assertEqual(r["out_def"], "1", msg=r)
            self.assertEqual(r["role"], str(_role("OUTPUT")), msg=r)

        # Real loaded v6 model wrapper API parity check.
        proc = self._run("model", str(self.fx["std_gemm_pkg"]))
        self.assertIn("MODEL_WRAPPER_OK", proc.stdout)

    def test_06_rv32_freestanding_and_runner_io_compat_compile(self) -> None:
        env = get_tool_env(include_vivado=False)
        inc_dir = Path(get_driver_include_dir())
        int_dir = Path(get_driver_internal_include_dir())
        com_dir = Path(get_driver_common_dir())
        liveness_c = com_dir / "litenpu_liveness.c"
        runner_io_c = com_dir / "litenpu_runner_io.c"

        # 1. Host strict C99 compile check on both liveness.c and runner_io.c.
        cc = _find_cc()
        for src in (liveness_c, runner_io_c):
            obj = WORK_ROOT / f"host_{src.stem}.o"
            proc = subprocess.run(
                [
                    cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}",
                    "-c", str(src), "-o", str(obj),
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{src.name}:\n{proc.stdout}{proc.stderr}")

        # 2. RV32IM ILP32 freestanding compile check on litenpu_liveness.c.
        rv_cc = shutil.which("riscv64-unknown-elf-gcc", path=env.get("PATH"))
        rv_nm = shutil.which("riscv64-unknown-elf-nm", path=env.get("PATH"))
        rv_size = shutil.which("riscv64-unknown-elf-size", path=env.get("PATH"))
        if rv_cc is None or rv_nm is None or rv_size is None:
            self.fail("riscv64-unknown-elf toolchain required for RV32 freestanding check")

        rv_obj = WORK_ROOT / "rv32_litenpu_liveness.o"
        proc = subprocess.run(
            [
                rv_cc, "-std=c99", "-march=rv32im", "-mabi=ilp32",
                "-ffreestanding", "-fno-builtin", "-O2",
                "-Wall", "-Wextra", "-Werror", "-DLITENPU_FREESTANDING=1",
                f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}",
                "-c", str(liveness_c), "-o", str(rv_obj),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"RV32 compile failed:\n{proc.stdout}{proc.stderr}")

        # Verify zero mutable globals (.data == 0 and .bss == 0).
        sz_proc = subprocess.run(
            [rv_size, str(rv_obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        lines = [ln.strip() for ln in sz_proc.stdout.splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 2, msg=sz_proc.stdout)
        cols = lines[1].split()
        data_bytes = int(cols[1])
        bss_bytes = int(cols[2])
        self.assertEqual(data_bytes, 0, msg=f"mutable .data must be 0:\n{sz_proc.stdout}")
        self.assertEqual(bss_bytes, 0, msg=f"mutable .bss must be 0:\n{sz_proc.stdout}")

        # Verify zero 64-bit div/mod libgcc helpers and zero libc I/O/allocator symbols.
        nm_proc = subprocess.run(
            [rv_nm, str(rv_obj)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        for bad_sym in ("__udivdi3", "__divdi3", "__umoddi3", "__moddi3", "malloc", "free", "printf"):
            self.assertNotIn(bad_sym, nm_proc.stdout, msg=f"forbidden RV32 symbol {bad_sym}")


if __name__ == "__main__":
    unittest.main()
