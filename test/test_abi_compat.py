"""Phase 2/3B/4 ABI/header/capability/v6 package contract tests (Phase 4 clean tree).

Fast host-only tests (no board access):
  * public `litenpu.h` self-contained strict C99/C++17 compile and ABI snapshot;
  * removed public `litenpu_linux_init()` declaration, internal declaration and
    public-header-only static-link auto-registration;
  * internal header self-containment and include-order compositions (v6-only package
    ABI 6, no legacy `LITENPU_PKG_ABI_VERSION_MIN`, no v5 package header/layer/IO
    trailer/layout64 symbols);
  * backend ops v1 vtable contract, profile no-op/enabled semantics, and clean-tree
    rejection of removed legacy URI aliases (`npu_dev://`, `soc://`, `litex://`);
  * v6-only package acceptance (`compile_onnx_to_package`/`build_v6_package_from_onnx`
    -> `parse_package`/`plan_schema`/`GoldenTileEmulator`/compiler CLI/`lp_pkg_load_and_validate_ctx`
    /mock driver) and deterministic clean rejects (`BAD_MAGIC`/`BAD_ABI`/`PKG_TRUNCATED`/
    `CRC_MISMATCH`/`PLAN_COUNT`/`BAD_PLAN`) for legacy v4/v5/unknown ABI and corrupted
    v6 fixtures (no v4/v5 acceptance fixtures remain; E-09 clean-build);
  * A-03 single-source contract generator `--check` and tamper reverse test;
  * public load/admission diagnostic ABI snapshot (`litenpu_load_diag_t`
    layout, `litenpu_model_load_buffer_ex`/`litenpu_model_create_context_ex`/
    `litenpu_model_get_load_diag` declarations, export map and library symbols);
  * P9.S3 shared ABI/HAL/public/generated numeric macro parity (versions/errors/
    feature masks/topology/W15/CMDQ/IRQ/status/flags/geometry) with a strict C99
    probe and mutation-tested parser negative fixtures.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import litenpu.common as common  # noqa: E402
from litenpu.common import (  # noqa: E402
    HWFeature,
    HardwareConfig,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_MAGIC,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import (  # noqa: E402
    GoldenTileEmulator,
    PackageParseError,
    build_metadata_dict,
    compile_onnx_to_package,
    format_c_header,
    parse_package,
)
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import V6PackageError  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.harness.validator_sources import _validator_sources  # noqa: E402


def _find_tool(env_var: str, *names: str) -> str | None:
    candidate = os.environ.get(env_var, "").strip()
    if candidate:
        resolved = shutil.which(candidate)
        return resolved or candidate
    for name in names:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


def _rel_to_repo(path: Path) -> str:
    return os.path.relpath(str(path), str(_REPO_ROOT))


def _portable_assert_macro() -> str:
    return (
        "#if defined(__cplusplus)\n"
        "#define P2_SA(cond, name) static_assert((cond), #name)\n"
        "#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)\n"
        "#define P2_SA(cond, name) _Static_assert((cond), #name)\n"
        "#else\n"
        "#define P2_SA(cond, name) typedef char p2_sa_##name[(cond) ? 1 : -1]\n"
        "#endif\n"
    )


# Deterministic v6 Package Fixture & C Loader Probe Helpers --------------------------------------

def _build_v6_fixture_model() -> onnx.ModelProto:
    """Build a deterministic tiny INT8 QDQ GEMM model for v6 package fixtures."""
    rng = np.random.default_rng(7007)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def qdq(src: str, tag: str, scale: float, zp: int) -> str:
        inits.extend([
            numpy_helper.from_array(np.array(scale, dtype=np.float32), f"{tag}_s"),
            numpy_helper.from_array(np.array(zp, dtype=np.int8), f"{tag}_z"),
        ])
        q, dq = f"{tag}_q", f"{tag}_dq"
        nodes.append(helper.make_node("QuantizeLinear", [src, f"{tag}_s", f"{tag}_z"], [q]))
        nodes.append(helper.make_node("DequantizeLinear", [q, f"{tag}_s", f"{tag}_z"], [dq]))
        return dq

    x_dq = qdq("X", "in", 0.03, -4)
    k_cols, n_cols = 16, 16
    w_fp = (rng.standard_normal((k_cols, n_cols)) * 0.2).astype(np.float32)
    w_sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 100.0, 1e-4).astype(np.float32)
    w_q = np.clip(np.rint(w_fp / w_sc[None, :]), -127, 127).astype(np.int8)
    inits.extend([
        numpy_helper.from_array(np.ascontiguousarray(w_q.T), "w_q"),
        numpy_helper.from_array(w_sc, "w_sc"),
        numpy_helper.from_array(np.zeros((n_cols,), dtype=np.int8), "w_zp"),
        numpy_helper.from_array(np.zeros((n_cols,), dtype=np.float32), "b_fp"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=0))
    nodes.append(helper.make_node("Gemm", [x_dq, "w_dq", "b_fp"], ["mm"], transB=1))
    y_dq = qdq("mm", "out", 0.04, 0)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
    graph = helper.make_graph(
        nodes,
        "abi_v6_fixture_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, k_cols])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, n_cols])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)


def _compile_v6_loader_probe(work: Path, cc: str, env: dict[str, str]) -> Path:
    build_dir = work / "v6_loader_probe_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    inc_dir = _REPO_ROOT / "driver" / "include" / "internal"
    validator_sources = _validator_sources()
    sources = (
        ("litenpu_plan_loader.o", _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"),
        *((f"{src.stem}.o", src) for src in validator_sources),
        ("litenpu_reloc_binding.o", _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
        ("v6_loader_probe.o", _REPO_ROOT / "test" / "c_fixtures" / "v6_loader_probe.c"),
    )
    for obj_name, src in sources:
        proc = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(inc_dir),
             "-c", str(src), "-o", str(build_dir / obj_name)],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"v6 loader probe compile failed for {src.name}:\n{proc.stdout}{proc.stderr}"
            )
    probe_bin = build_dir / "v6_loader_probe"
    link = subprocess.run(
        [cc, str(build_dir / "v6_loader_probe.o"), str(build_dir / "litenpu_plan_loader.o"),
         *[str(build_dir / f"{src.stem}.o") for src in validator_sources],
         str(build_dir / "litenpu_reloc_binding.o"),
         "-o", str(probe_bin)],
        cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    if link.returncode != 0:
        raise AssertionError(f"v6 loader probe link failed:\n{link.stdout}{link.stderr}")
    return probe_bin


def _run_v6_loader_probe(
    probe: Path,
    pkg: bytes,
    *,
    expect_rc: int,
    geometry=None,
    available_features: int = 0,
    cwd: Path,
    env: dict[str, str],
) -> dict[str, str]:
    geom_present = 1 if geometry is not None else 0
    header = struct.pack(
        "<12I3Q",
        len(pkg),
        geom_present,
        int(available_features) & 0xFFFFFFFF,
        int(expect_rc) & 0xFFFFFFFF,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    payload = bytearray(header)
    payload += pkg
    if geometry is not None:
        payload += geometry.pack()
    proc = subprocess.run(
        [str(probe)], input=bytes(payload), cwd=str(cwd), env=env,
        capture_output=True, timeout=120, check=False,
    )
    out_text = proc.stdout.decode("utf-8", "replace")
    err_text = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise AssertionError(
            f"v6 loader probe failed rc={proc.returncode}:\n{out_text}\n{err_text}"
        )
    fields = dict(line.split("=", 1) for line in out_text.splitlines() if "=" in line)
    if fields.get("result") != "PASS":
        raise AssertionError(f"v6 loader probe did not pass:\n{out_text}")
    if int(fields.get("load_rc", "-999")) != int(expect_rc):
        raise AssertionError(
            f"v6 loader probe load_rc mismatch expected={expect_rc} got={fields.get('load_rc')}\n{out_text}"
        )
    if int(fields.get("diag_code", "-999")) != int(expect_rc):
        raise AssertionError(
            f"v6 loader probe diag_code mismatch expected={expect_rc} got={fields.get('diag_code')}\n{out_text}"
        )
    return fields


_ABI_PARITY_HEADER_RELS = {
    "abi": "software/include/litenpu_abi.h",
    "hal": "software/include/litenpu_hal.h",
    "public": "driver/include/litenpu.h",
    "cap_gen": "driver/include/internal/litenpu_capability_gen.h",
    "hw_regs": "driver/include/internal/litenpu_hw_regs.h",
    "plan_gen": "driver/include/internal/litenpu_plan_contract_gen.h",
    "hwd_gen": "driver/include/internal/litenpu_hw_desc_contract_gen.h",
}


def _abi_parity_expected_tables() -> dict[str, dict[str, int]]:
    """Independent expected values for shared ABI/HAL/public/generated numeric macros."""
    errors = {
        "LITENPU_OK": 0,
        "LITENPU_ERR_NULL_PTR": -1,
        "LITENPU_ERR_ALIGNMENT": -2,
        "LITENPU_ERR_BAD_MAGIC": -3,
        "LITENPU_ERR_BAD_ABI": -4,
        "LITENPU_ERR_PKG_TRUNCATED": -5,
        "LITENPU_ERR_CRC_MISMATCH": -6,
        "LITENPU_ERR_ARENA_TOO_SMALL": -7,
        "LITENPU_ERR_HW_CAPS_MISMATCH": -8,
        "LITENPU_ERR_UNSUPPORTED_OP": -9,
        "LITENPU_ERR_UNSUPPORTED_DTYPE": -10,
        "LITENPU_ERR_HAL_DMA": -11,
        "LITENPU_ERR_HAL_CFG": -12,
        "LITENPU_ERR_HAL_TIMEOUT": -13,
        "LITENPU_ERR_BOUNDS": -14,
        "LITENPU_ERR_IO": -15,
        "LITENPU_ERR_JOB_TABLE_FULL": -16,
        "LITENPU_ERR_JOB_NOT_FOUND": -17,
        "LITENPU_ERR_JOB_BUSY": -18,
        "LITENPU_ERR_INVALID_ARG": -19,
        "LITENPU_ERR_NO_MEM": -20,
        "LITENPU_ERR_POOL_EXHAUSTED": -21,
        "LITENPU_ERR_NOT_FOUND": -22,
        "LITENPU_ERR_BUSY": -23,
        "LITENPU_ERR_BACKEND": -24,
        "LITENPU_ERR_CORE_RESET": -25,
        "LITENPU_ERR_BAD_PACKAGE": -26,
        "LITENPU_ERR_BAD_PLAN": -27,
        "LITENPU_ERR_PLAN_COUNT": -28,
    }
    topology = {
        "LITENPU_TOPOLOGY_MEM_LOCAL_BIT": 0x1,
        "LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT": 0x1,
        "LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK": 0x7F,
        "LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT": 0x8,
        "LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK": 0xFF,
        "LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT": 0x10,
        "LITENPU_TOPOLOGY_MAX_RING_ORDER_MASK": 0x1F,
        "LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT": 0x15,
        "LITENPU_TOPOLOGY_ONCHIP_KB_MASK": 0x7FF,
    }
    w15 = {
        "LITENPU_W15_IN_SPACE_SHIFT": 0,
        "LITENPU_W15_WEIGHT_SPACE_SHIFT": 3,
        "LITENPU_W15_EPI_SPACE_SHIFT": 6,
        "LITENPU_W15_OUT_SPACE_SHIFT": 9,
        "LITENPU_W15_IN2_SPACE_SHIFT": 12,
        "LITENPU_W15_LUT_SPACE_SHIFT": 15,
        "LITENPU_W15_SPACE_MASK": 0x7,
        "LITENPU_W15_IRQ_FENCE": 1 << 24,
        "LITENPU_W15_OP_SPACE_ID_SHIFT": 25,
        "LITENPU_W15_DESC_OPCODE_SHIFT": 28,
        "LITENPU_W15_DESC_OPCODE_MASK": 0xF,
    }
    features = {
        "LITENPU_FEAT_CORE_BASE": 0x00,
        "LITENPU_FEAT_POINTWISE": 0x01,
        "LITENPU_FEAT_SPATIAL2D": 0x02,
        "LITENPU_FEAT_TRANSFORMER": 0x04,
        "LITENPU_FEAT_LOWBIT": 0x08,
        "LITENPU_FEAT_CNN": 0x03,
        "LITENPU_FEAT_SEQ_TF": 0x05,
        "LITENPU_FEAT_VIT": 0x07,
        "LITENPU_FEAT_FULL": 0x0F,
    }
    abi = {
        "LITENPU_PKG_MAGIC": 0x4E4E584C,
        "LITENPU_HW_ABI_VERSION": 3,
        "LITENPU_ABI_VERSION": 3,
        "LITENPU_PKG_ABI_VERSION": 6,
        "LITENPU_ALIGN_BYTES": 64,
        "LITENPU_PHYS_ADDR_BITS": 48,
        "LITENPU_DMA_TIMEOUT_DEFAULT": 0x00100000,
        "LITENPU_CMDQ_MIN_RING_ORDER": 5,
        "LITENPU_CMDQ_MAX_RING_ORDER": 16,
        "LITENPU_CMDQ_DEFAULT_RING_ORDER": 10,
        "LITENPU_IRQ_FENCE_DONE": 1 << 0,
        "LITENPU_IRQ_ERR_HALT": 1 << 1,
        **topology,
        **w15,
        "LITENPU_PAD64_MIN_STRIDE": 1024,
        "LITENPU_PAD64_CONFLICT_MOD": 512,
        "LITENPU_PAD64_EXTRA_BYTES": 64,
        "LITENPU_REDUCE_MODE_MEAN": 0,
        "LITENPU_REDUCE_MODE_MAX": 1,
        "LITENPU_REDUCE_MODE_MIN": 2,
        "LITENPU_REDUCE_MODE_SUM": 3,
        "LITENPU_RESIZE_MODE_BILINEAR": 1,
        "LITENPU_RESIZE_COORD_HALF_PIXEL": 0,
        "LITENPU_RESIZE_COORD_ALIGN_CORNERS": 2,
        "LITENPU_RESIZE_COORD_ASYMMETRIC": 4,
        "LITENPU_PAD_MODE_CONSTANT": 0,
        "LITENPU_PAD_MODE_EDGE": 1,
        "LITENPU_PAD_MODE_REFLECT": 2,
        "LITENPU_D2S_FLAG_CRD": 1,
        "LITENPU_D2S_FLAG_S2D": 2,
        **features,
    }
    flags_quant = {
        "LITENPU_FLAG_ACCUM_INIT": 1 << 0,
        "LITENPU_FLAG_ACCUM_OUT": 1 << 1,
        "LITENPU_FLAG_PER_CHANNEL": 1 << 2,
        "LITENPU_FLAG_FUSED_LUT": 1 << 28,
        "LITENPU_FLAG_ASYM_W_ZP": 1 << 29,
        "LITENPU_FLAG_MODIFIER": 1 << 30,
        "LITENPU_FLAG_SPATIAL_IM2COL": 1 << 31,
        "LITENPU_QUANT_REUSE_EPI": 1 << 24,
        "LITENPU_QUANT_SP_CACHE_RESET": 1 << 25,
        "LITENPU_QUANT_TILE_BLOCKED_IN": 1 << 26,
        "LITENPU_QUANT_REUSE_LUT": 1 << 27,
        "LITENPU_QUANT_WIN_SW_HI": 1 << 28,
        "LITENPU_QUANT_WIN_SH_HI": 1 << 29,
        "LITENPU_QUANT_WIN_KW_HI": 1 << 30,
        "LITENPU_QUANT_WIN_KH_HI": 1 << 31,
    }
    hal = {
        **errors,
        "LITENPU_MAX_ENGINES": 8,
        "LITENPU_MAX_TILE_DIM": 64,
        "LITENPU_HW_DESC_BYTES": 64,
        "LITENPU_HW_DESC_WORDS": 16,
        "LITENPU_CMD_RING_DEFAULT_CAP": 2048,
        "LITENPU_CTRL_START": 1 << 0,
        "LITENPU_CTRL_SOFT_RESET": 1 << 1,
        "LITENPU_STATUS_BUSY": 1 << 0,
        "LITENPU_STATUS_DONE": 1 << 1,
        "LITENPU_STATUS_DMA_ERR": 1 << 2,
        "LITENPU_STATUS_CFG_ERR": 1 << 3,
        "LITENPU_STATUS_DMA_TIMEOUT": 1 << 4,
        "LITENPU_CMDQ_CTRL_ABORT": 1 << 0,
        "LITENPU_CMDQ_STATUS_BUSY": 1 << 0,
        "LITENPU_CMDQ_STATUS_IDLE": 1 << 1,
        "LITENPU_CMDQ_STATUS_DONE": 1 << 1,
        "LITENPU_CMDQ_STATUS_ERR": 1 << 2,
        "LITENPU_CMDQ_STATUS_DMA_ERR": 1 << 3,
        "LITENPU_CMDQ_STATUS_CFG_ERR": 1 << 4,
        "LITENPU_CMDQ_STATUS_DMA_TIMEOUT": 1 << 5,
        "LITENPU_CMDQ_STATUS_DEPTH_SHIFT": 8,
        "LITENPU_CMDQ_STATUS_DEPTH_MASK": 0xFF,
        "LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT": 16,
        "LITENPU_CMDQ_STATUS_ONCHIP_KB_MASK": 0xFFFF,
        **flags_quant,
        "LITENPU_SPATIAL_AUX_GLOBAL_POOL": 1 << 0,
        "LITENPU_SPATIAL_AUX_EXCLUDE_PAD": 1 << 1,
        "LITENPU_SPATIAL_AUX_POOL_BYPASS": 1 << 2,
        "LITENPU_SPATIAL_AUX_CACHE_RESET": 1 << 3,
        "LITENPU_LOWBIT_GROUP_ENTRY_BYTES": 2,
        "LITENPU_LOWBIT_GROUP_MAX_MULT": 1023,
        "LITENPU_NORM_AUX_CAUSAL_ROW_INC": 1 << 0,
    }
    public = {
        **errors,
        **features,
        "LITENPU_DRV_VERSION": 0x00050000,
        "LITENPU_MAX_CORES": 8,
        "LITENPU_TENSOR_MAX_DIMS": 6,
        "LITENPU_CONTEXT_DEFAULT_TIMEOUT_MS": 5000,
        "LITENPU_CONTEXT_CFG_RESERVED_PTRS": 4,
        "LITENPU_CONTEXT_CFG_RESERVED_U64S": 4,
        "LITENPU_POLL_DONE": 1,
        "LITENPU_POLL_PENDING": 0,
        "LITENPU_CORE_ANY": 0xFFFFFFFF,
        "LITENPU_SYNC_TO_DEV": 1 << 0,
        "LITENPU_SYNC_FROM_DEV": 1 << 1,
        "LITENPU_BATCH_FLAG_DMA_COHERENT_IO": 1 << 0,
        "LITENPU_BATCH_FLAG_SPREAD": 1 << 1,
        "LITENPU_BATCH_FLAG_GROUP_WAIT": 1 << 2,
        "LITENPU_BO_FLAG_DEVICE_ONLY": 1 << 8,
        "LITENPU_BO_IMPORT_FLAG_WRITE": 1 << 16,
        "LITENPU_BO_ALLOC_CAPS_ABI_VERSION": 1,
        "LITENPU_BO_CAP_HOST_VISIBLE": 1 << 0,
        "LITENPU_BO_CAP_DEVICE_ONLY": 1 << 1,
        "LITENPU_BO_CAP_SUBVIEW": 1 << 2,
        "LITENPU_BO_CAP_BO_RW": 1 << 3,
        "LITENPU_BO_CAP_IMPORT_USERPTR": 1 << 4,
        "LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO": 1 << 5,
        "LITENPU_IO_LAYOUT_RAW": 0,
        "LITENPU_IO_LAYOUT_NCHW": 1,
        "LITENPU_IO_LAYOUT_NCL": 2,
        "LITENPU_IO_LAYOUT_NHWC": 3,
        "LITENPU_IO_LAYOUT_LOGICAL": 4,
        "LITENPU_IO_PREPACK_NONE": 0,
        "LITENPU_IO_PREPACK_CH_PAD_NHWC": 1,
    }
    cap_gen = {
        **features,
        "LITENPU_HW_ABI_VERSION": 3,
        "LITENPU_ABI_VERSION": 3,
        "LITENPU_MAX_CORES": 8,
        "LITENPU_ALIGN_BYTES": 64,
        "LITENPU_PHYS_ADDR_BITS": 48,
        "LITENPU_DMA_TIMEOUT_DEFAULT": 0x00100000,
        "LITENPU_HW_DESC_BYTES": 64,
        "LITENPU_HW_DESC_WORDS": 16,
        "LITENPU_LUT_BYTES": 256,
        "LITENPU_PAD64_MIN_STRIDE": 1024,
        "LITENPU_PAD64_CONFLICT_MOD": 512,
        "LITENPU_PAD64_EXTRA_BYTES": 64,
        "LITENPU_CMDQ_MIN_RING_ORDER": 5,
        "LITENPU_CMDQ_MAX_RING_ORDER": 16,
        "LITENPU_CMDQ_DEFAULT_RING_ORDER": 10,
        "LITENPU_LOWBIT_GROUP_ENTRY_BYTES": 2,
        "LITENPU_LOWBIT_GROUP_MAX_MULT": 1023,
        "LITENPU_WIN_GRP_KT_SHIFT_OFF": 4,
        "LITENPU_WIN_GRP_KT_SHIFT_MASK": 0xF,
        "LITENPU_DEFAULT_NORM_MAX_ROW_BYTES": 4096,
        "LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES": 1024,
        "LITENPU_PKG_MAGIC": 0x4E4E584C,
        "LITENPU_PKG_ABI_VERSION": 6,
        "LITENPU_CHANNEL_EPILOGUE_BYTES": 12,
        "LITENPU_DEFAULT_TILE_M": 16,
        "LITENPU_DEFAULT_TILE_N": 16,
        "LITENPU_DEFAULT_TILE_K": 16,
        "LITENPU_DEFAULT_SIMD_K": 8,
        "LITENPU_DEFAULT_LANES_N": 8,
        "LITENPU_DEFAULT_DMA_BUS_WIDTH": 128,
        "LITENPU_DEFAULT_DMA_BYTES": 16,
        "LITENPU_DEFAULT_NUM_ENGINES": 1,
        "LITENPU_DMA_BUS_WIDTH_MIN": 32,
        "LITENPU_DMA_BUS_WIDTH_MAX": 256,
        "LITENPU_PHYS_ADDR_BITS_MIN": 32,
        "LITENPU_PHYS_ADDR_BITS_MAX": 64,
        "LITENPU_ONCHIP_ARENA_KB_MAX": 65535,
        "LITENPU_CMDQ_FIFO_DEPTH_MIN": 2,
        "LITENPU_CMDQ_FIFO_DEPTH_MAX": 128,
        "LITENPU_CMDQ_MAX_RING_ORDER_LIMIT": 31,
        "LITENPU_NORM_MAX_ROW_BYTES_MIN": 256,
        "LITENPU_NORM_MAX_ROW_BYTES_MAX": 16384,
        "LITENPU_RESIZE_MAX_PIXEL_BYTES_MIN": 256,
        "LITENPU_RESIZE_MAX_PIXEL_BYTES_MAX": 4096,
    }
    hw_regs = {
        **errors,
        **topology,
        **w15,
        **flags_quant,
        **{k: v for k, v in hal.items() if k in (
            "LITENPU_CTRL_START", "LITENPU_CTRL_SOFT_RESET",
            "LITENPU_STATUS_BUSY", "LITENPU_STATUS_DONE", "LITENPU_STATUS_DMA_ERR",
            "LITENPU_STATUS_CFG_ERR", "LITENPU_STATUS_DMA_TIMEOUT",
            "LITENPU_CMDQ_CTRL_ABORT", "LITENPU_CMDQ_STATUS_BUSY",
            "LITENPU_CMDQ_STATUS_IDLE", "LITENPU_CMDQ_STATUS_ERR",
            "LITENPU_CMDQ_STATUS_DMA_ERR", "LITENPU_CMDQ_STATUS_CFG_ERR",
            "LITENPU_CMDQ_STATUS_DMA_TIMEOUT", "LITENPU_CMDQ_STATUS_DEPTH_SHIFT",
            "LITENPU_CMDQ_STATUS_DEPTH_MASK", "LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT",
            "LITENPU_CMDQ_STATUS_ONCHIP_KB_MASK",
            "LITENPU_SPATIAL_AUX_GLOBAL_POOL", "LITENPU_SPATIAL_AUX_EXCLUDE_PAD",
            "LITENPU_SPATIAL_AUX_POOL_BYPASS", "LITENPU_SPATIAL_AUX_CACHE_RESET",
            "LITENPU_NORM_AUX_CAUSAL_ROW_INC",
        )},
        "LITENPU_IRQ_FENCE_DONE": 1 << 0,
        "LITENPU_IRQ_ERR_HALT": 1 << 1,
        "LITENPU_IRQ_ALL_MASK": (1 << 0) | (1 << 1),
        "LITENPU_STATUS_ERR_MASK": (1 << 2) | (1 << 3) | (1 << 4),
        "LITENPU_REG_INFO_HW_INFO": 0xDC,
        "LITENPU_REG_INFO_NPU_CLK_HZ": 0xE0,
        "LITENPU_REG_INFO_SYS_CLK_HZ": 0xE4,
        "LITENPU_REG_INFO_HW_CONFIG_ID": 0xE8,
        "LITENPU_REG_TOTAL_BUSY_CYCLES_LO": 0xEC,
        "LITENPU_REG_TOTAL_BUSY_CYCLES_HI": 0xF0,
        "LITENPU_REG_TOTAL_STALL_CYCLES_LO": 0xF4,
        "LITENPU_REG_TOTAL_STALL_CYCLES_HI": 0xF8,
        "LITENPU_INFO_CLOCKS_VALID": 1 << 0,
        "LITENPU_INFO_MONOTONIC_TELEMETRY": 1 << 1,
        "LITENPU_INFO_CLOCK_DOMAIN_ASYNC": 1 << 2,
        "LITENPU_INFO_CONFIG_ID_VALID": 1 << 3,
        "LITENPU_INFO_ABI_VERSION_SHIFT": 8,
        "LITENPU_INFO_ABI_VERSION_MASK": 0xFF,
        "LITENPU_INFO_ABI_VERSION": 1,
        "LITENPU_INFO_FLAGS_MASK": 0xF,
        "LITENPU_REG_BANK_BYTES": 0xFC,
        "LITENPU_CORE_CSR_STRIDE_DEFAULT": 0x800,
        "LITENPU_CAPS0_DMA_BYTES_SHIFT": 0,
        "LITENPU_CAPS0_LANES_N_SHIFT": 8,
        "LITENPU_CAPS0_SIMD_K_SHIFT": 16,
        "LITENPU_CAPS0_ABI_VERSION_SHIFT": 24,
        "LITENPU_CAPS0_FIELD_MASK": 0xFF,
        "LITENPU_CAPS1_NUM_ENGINES_SHIFT": 0,
        "LITENPU_CAPS1_TILE_K_SHIFT": 8,
        "LITENPU_CAPS1_TILE_N_SHIFT": 16,
        "LITENPU_CAPS1_TILE_M_SHIFT": 24,
        "LITENPU_CAPS1_FIELD_MASK": 0xFF,
    }
    plan_gen = {
        "LP_PKG_V6_MAGIC": 0x4E4E584C,
        "LP_PKG_V6_ABI_VERSION": 6,
        "LP_PKG_ALIGNMENT": 64,
        "LP_HW_TILE_DESC_BYTES": 64,
        "LP_HW_TILE_DESC_WORD_BYTES": 4,
        "LP_HW_TILE_DESC_W15_OFFSET": 60,
        "LP_HW_TILE_DESC_OPCODE_SHIFT": 28,
        "LP_HW_TILE_DESC_OPCODE_MASK": 0xF,
        "LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT": 25,
        "LP_HW_TILE_DESC_OP_SPACE_ID_MASK": 0x7,
        "LP_HW_TILE_DESC_OP_TILE": 0,
        "LP_HW_TILE_DESC_OP_SET_BASE": 1,
        "LP_HW_TILE_DESC_OP_NOP_FENCE": 2,
        "LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET": 4,
        "LP_HW_TILE_DESC_RELOC32_WEIGHT_BASE_OFFSET": 8,
        "LP_HW_TILE_DESC_RELOC32_EPI_BASE_OFFSET": 12,
        "LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET": 16,
        "LP_HW_TILE_DESC_RELOC32_IN2_BASE_OFFSET": 36,
        "LP_HW_TILE_DESC_RELOC32_IN2_STRIDE_OFFSET": 40,
        "LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET": 4,
        "LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID": 6,
        "LP_OP_TYPE_NOP": 0x00,
        "LP_OP_TYPE_GEMM": 0x01,
        "LP_OP_TYPE_PRELU": 0x29,
    }
    hwd_gen = {
        "LP_HWD_BYTES": 64,
        "LP_HWD_FIELD_FLAGS_OFFSET": 0,
        "LP_HWD_FIELD_IN_BASE_OFFSET": 4,
        "LP_HWD_FIELD_WEIGHT_BASE_OFFSET": 8,
        "LP_HWD_FIELD_EPI_BASE_OFFSET": 12,
        "LP_HWD_FIELD_OUT_BASE_OFFSET": 16,
        "LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET": 20,
        "LP_HWD_FIELD_OUT_ROW_STRIDE_OFFSET": 24,
        "LP_HWD_FIELD_K_LEN_OFFSET": 28,
        "LP_HWD_FIELD_QUANT_CFG_OFFSET": 32,
        "LP_HWD_FIELD_IN2_BASE_OFFSET": 36,
        "LP_HWD_FIELD_IN2_STRIDE_OFFSET": 40,
        "LP_HWD_FIELD_SPATIAL_CFG_OFFSET": 44,
        "LP_HWD_FIELD_WINDOW_CFG_OFFSET": 48,
        "LP_HWD_FIELD_PAD_ZP_CFG_OFFSET": 52,
        "LP_HWD_FIELD_TILE_COORD_OFFSET": 56,
        "LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET": 60,
        "LP_HWD_FEAT_CORE_BASE": 0,
        "LP_HWD_FEAT_POINTWISE": 1,
        "LP_HWD_FEAT_SPATIAL2D": 2,
        "LP_HWD_FEAT_TRANSFORMER": 4,
        "LP_HWD_FEAT_LOWBIT": 8,
        "LP_HWD_DESC_OPCODE_TILE": 0,
        "LP_HWD_DESC_OPCODE_OP_SET_BASE": 1,
        "LP_HWD_DESC_OPCODE_OP_NOP_FENCE": 2,
        "LP_HWD_ADDR_SPACE_CFG_OPCODE_SHIFT": 28,
        "LP_HWD_ADDR_SPACE_CFG_OPCODE_MASK": 0xF,
        "LP_HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT": 25,
        "LP_HWD_ADDR_SPACE_CFG_OP_SPACE_ID_MASK": 0x7,
        "LP_HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT": 0,
        "LP_HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_SHIFT": 3,
        "LP_HWD_ADDR_SPACE_CFG_EPI_SPACE_SHIFT": 6,
        "LP_HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT": 9,
        "LP_HWD_ADDR_SPACE_CFG_IN2_SPACE_SHIFT": 12,
        "LP_HWD_ADDR_SPACE_CFG_LUT_SPACE_SHIFT": 15,
        "LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_SHIFT": 24,
        "LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_MASK": 0x1,
        "LP_HWD_WINDOW_CFG_GRP_KT_SH_SHIFT": 4,
        "LP_HWD_WINDOW_CFG_GRP_KT_SH_MASK": 0xF,
    }
    return {
        "abi": abi,
        "hal": hal,
        "public": public,
        "cap_gen": cap_gen,
        "hw_regs": hw_regs,
        "plan_gen": plan_gen,
        "hwd_gen": hwd_gen,
    }


def _abi_hal_macro_parity_errors(header_texts: dict[str, str]) -> list[str]:
    """Pure parsed-header shared numeric macro parity validator (mutation-testable)."""
    from test.test_boot_rom_contract_parity import (  # noqa: WPS433
        _CObject,
        _parse_defines,
        _parse_enums,
    )

    errors: list[str] = []
    local_defs: dict[str, dict[str, str]] = {}
    local_enums: dict[str, dict[str, str]] = {}
    all_defs: dict[str, str] = {}
    all_enums: dict[str, str] = {}
    for tag, text in header_texts.items():
        local_defs[tag] = _parse_defines(text)
        local_enums[tag] = _parse_enums(text)
        all_defs.update(local_defs[tag])
        all_enums.update(local_enums[tag])
    expected = _abi_parity_expected_tables()
    vals: dict[str, dict[str, int]] = {}
    for tag in header_texts:
        ctx = {
            **all_defs,
            **local_defs[tag],
            **all_enums,
            **local_enums[tag],
        }
        try:
            obj = _CObject(ctx)
        except Exception as exc:  # pragma: no cover - defensive parser path
            errors.append(f"{tag}: parse failed: {exc}")
            vals[tag] = {}
            continue
        tag_vals: dict[str, int] = {}
        for name in sorted(set(local_defs[tag]) | set(local_enums[tag])):
            if name in ("LITENPU_ONCHIP_VIRT_BASE", "LITENPU_ONCHIP_VIRT_MASK"):
                continue
            try:
                tag_vals[name] = obj.get(name)
            except Exception:
                # Non-numeric macros (e.g. LITENPU_API attribute helpers) are ignored.
                continue
        vals[tag] = tag_vals

    for tag, expected_map in expected.items():
        if tag not in vals:
            continue
        for name, exp in expected_map.items():
            if name not in vals[tag]:
                errors.append(f"{tag}: missing numeric macro {name}")
                continue
            got = vals[tag][name]
            if got != exp:
                errors.append(f"{tag}:{name}=0x{got:X} expected 0x{exp:X}")
        # Every object-like numeric macro in the ABI/HAL/public headers must be covered.
        if tag in ("abi", "hal", "public"):
            skip = {
                "LITENPU_API",
                "LITENPU_ONCHIP_VIRT_BASE",
                "LITENPU_ONCHIP_VIRT_MASK",
                "LITENPU_ONCHIP_PTR_OFF_MASK",
            }
            unexpected = set(local_defs[tag]) - set(expected_map) - skip
            if unexpected:
                errors.append(f"{tag}: macros missing from expected table: {sorted(unexpected)}")
    # Cross-header same-name parity for every evaluated numeric constant/enum.
    all_names = sorted({name for tag_vals in vals.values() for name in tag_vals})
    for name in all_names:
        seen = {tag: vals[tag][name] for tag in vals if name in vals[tag]}
        if len(set(seen.values())) > 1:
            errors.append(f"cross-header mismatch {name}: {seen}")
    return errors


class TestABICompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "swstack2", "P9", "S3", "test_abi_compat")
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.env = get_tool_env(include_vivado=False)
        cls._driver_builds: dict[str, Path] = {}

    # Helpers --------------------------------------------------------------------------------------

    def _compile(
        self,
        compiler: str,
        std: str,
        language: str,
        src_path: Path,
        out_path: Path,
        include_flags: list[str],
        extra_flags: list[str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [
            compiler,
            f"-std={std}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            *include_flags,
            *(extra_flags or []),
            "-c",
            str(src_path),
            "-o",
            str(out_path),
        ]
        return subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def _compile_and_run_c(
        self,
        cc: str,
        std: str,
        name: str,
        source: str,
        include_flags: list[str],
        extra_flags: list[str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        src = self.work / f"{name}.c"
        exe = self.work / name
        src.write_text(source, encoding="utf-8")
        comp = subprocess.run(
            [
                cc,
                f"-std={std}",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                *include_flags,
                *(extra_flags or []),
                str(src),
                "-o",
                str(exe),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"compile {name} failed:\n{comp.stdout}\n{comp.stderr}")
        return subprocess.run(
            [str(exe)],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def _ensure_driver_build(self, mode: str) -> Path | None:
        if mode in self._driver_builds:
            return self._driver_builds[mode]
        make_bin = shutil.which("make")
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if make_bin is None or cc is None:
            return None
        out_dir = self.work / f"driver_{mode}"
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            make_bin,
            "-C",
            "driver",
            "all",
            f"OUT_DIR={_rel_to_repo(out_dir)}",
            f"CC={cc}",
            f"-j{os.cpu_count() or 4}",
        ]
        if mode == "mock":
            cmd.append("LITENPU_ENABLE_MOCK_BACKEND=1")
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"driver make ({mode}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self._driver_builds[mode] = out_dir
        return out_dir

    # 1. Public header self-contained strict C99 / C++17 compile -----------------------------------

    def test_public_header_self_contained_context_compile(self) -> None:
        """ADR-0007 named Phase 2 check: public opaque `litenpu_context_t` handle compiles standalone."""
        self.test_01_public_header_self_contained_c99_and_cpp17()

    def test_01_public_header_self_contained_c99_and_cpp17(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cc is None and cxx is None:
            self.skipTest("host C/C++ compiler unavailable")
        public_inc = [f"-I{get_driver_include_dir()}"]
        body = (
            '#include "litenpu.h"\n\n'
            "int litenpu_phase2_public_self_contained_probe(void)\n"
            "{\n"
            "    litenpu_tensor_view_t view;\n"
            "    litenpu_context_t *ctx = NULL;\n"
            "    litenpu_device_t *dev = NULL;\n"
            "    litenpu_bo_t *bo = NULL;\n"
            "    litenpu_model_t *model = NULL;\n"
            "    litenpu_session_t *sess = NULL;\n"
            "    litenpu_delegate_t *dlg = NULL;\n"
            "    litenpu_load_diag_t ldiag;\n"
            "    litenpu_tensor_view_init(&view);\n"
            "    litenpu_load_diag_init(&ldiag);\n"
            "    return (ctx == NULL && dev == NULL && bo == NULL && model == NULL &&\n"
            "            sess == NULL && dlg == NULL && view.ndim == 0u &&\n"
            "            ldiag.code == LITENPU_OK &&\n"
            "            ldiag.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&\n"
            "            (int)LITENPU_DRV_VERSION == 0x00050000) ? 0 : 1;\n"
            "}\n"
        )
        if cc is not None:
            src = self.work / "public_header_c99.c"
            obj = self.work / "public_header_c99.o"
            src.write_text(body, encoding="utf-8")
            proc = self._compile(cc, "c99", "c", src, obj, public_inc)
            self.assertEqual(proc.returncode, 0, f"public header C99 compile failed:\n{proc.stderr}")
            self.assertTrue(obj.is_file())
        if cxx is not None:
            self.assertIsNotNone(cxx)
            src = self.work / "public_header_cpp17.cpp"
            obj = self.work / "public_header_cpp17.o"
            src.write_text(body, encoding="utf-8")
            proc = self._compile(cxx, "c++17", "c++", src, obj, public_inc)
            self.assertEqual(proc.returncode, 0, f"public header C++17 compile failed:\n{proc.stderr}")
            self.assertTrue(obj.is_file())
        if cc is None:
            self.skipTest("host C compiler unavailable (C++17 compile passed)")
        if cxx is None:
            self.skipTest("host C++ compiler unavailable (C99 compile passed)")

    # 2. Public ABI snapshot fixture (C99/C11; opaque handle compiles) ------------------------------

    def test_02_public_abi_snapshot_fixture_c99_c11(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        src = _REPO_ROOT / "test" / "c_fixtures" / "phase2_abi_check.c"
        public_inc = [f"-I{get_driver_include_dir()}"]
        objs: dict[str, Path] = {}
        for std in ("c99", "c11"):
            obj = self.work / f"phase2_abi_check_{std}.o"
            proc = self._compile(cc, std, "c", src, obj, public_inc)
            self.assertEqual(
                proc.returncode,
                0,
                f"phase2_abi_check.c ({std}) compile failed:\n{proc.stdout}\n{proc.stderr}",
            )
            self.assertTrue(obj.is_file())
            objs[std] = obj
        # Link/run the C99 fixture object to ensure the opaque-handle function compiles and links.
        main_c = self.work / "phase2_abi_fixture_main.c"
        main_bin = self.work / "phase2_abi_fixture_main"
        main_c.write_text(
            "extern int litenpu_phase2_public_abi_ok(void);\n"
            "int main(void) { return litenpu_phase2_public_abi_ok() == 0x00050000 ? 0 : 1; }\n",
            encoding="utf-8",
        )
        link = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", *public_inc,
             str(main_c), str(objs["c99"]), "-o", str(main_bin)],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(link.returncode, 0, f"fixture link failed:\n{link.stdout}\n{link.stderr}")
        run = subprocess.run(
            [str(main_bin)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(run.returncode, 0, f"fixture run failed:\n{run.stdout}\n{run.stderr}")

    # 3. Public header must not declare litenpu_linux_init; internal header must --------------------

    def test_03_linux_init_hidden_from_public_internal_declares(self) -> None:
        public_text = (_REPO_ROOT / "driver" / "include" / "litenpu.h").read_text(encoding="utf-8")
        self.assertNotIn("litenpu_linux_init", public_text,
                         "public litenpu.h must not declare or mention litenpu_linux_init")
        internal_text = (_REPO_ROOT / "driver" / "include" / "internal" / "litenpu_linux.h").read_text(
            encoding="utf-8"
        )
        self.assertRegex(
            internal_text,
            r"LITENPU_API\s+int\s+litenpu_linux_init\s*\(\s*void\s*\)\s*;",
            "internal litenpu_linux.h must declare LITENPU_API int litenpu_linux_init(void);",
        )
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        # Internal include sees the declaration.
        int_src = self.work / "internal_linux_init_probe.c"
        int_obj = self.work / "internal_linux_init_probe.o"
        int_src.write_text(
            '#include "litenpu_linux.h"\n'
            "int (*litenpu_phase2_linux_init_fn)(void) = litenpu_linux_init;\n",
            encoding="utf-8",
        )
        inc_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
        ]
        proc = self._compile(cc, "c99", "c", int_src, int_obj, inc_flags)
        self.assertEqual(proc.returncode, 0, f"internal litenpu_linux.h probe failed:\n{proc.stderr}")
        # Public-only header cannot resolve the symbol.
        bad_src = self.work / "public_linux_init_forbidden.c"
        bad_obj = self.work / "public_linux_init_forbidden.o"
        bad_src.write_text(
            '#include "litenpu.h"\n'
            "int litenpu_phase2_bad_probe(void) { return litenpu_linux_init(); }\n",
            encoding="utf-8",
        )
        proc = self._compile(cc, "c99", "c", bad_src, bad_obj, [f"-I{get_driver_include_dir()}"])
        self.assertNotEqual(proc.returncode, 0,
                            "public-only include must not compile a call to litenpu_linux_init")
        self.assertIn("litenpu_linux_init", proc.stderr)

    # 4. Production/mock library symbol export + public-only static auto-registration ---------------

    def test_04_library_symbol_export_and_public_static_auto_registration(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        nm_bin = shutil.which("nm")
        if cc is None or nm_bin is None or shutil.which("make") is None:
            self.skipTest("host C compiler / make / nm unavailable")
        self.assertIsNotNone(cc)
        self.assertIsNotNone(nm_bin)
        public_inc = [f"-I{get_driver_include_dir()}"]
        probe_src = self.work / "public_static_auto_reg_probe.c"
        probe_bin = self.work / "public_static_auto_reg_probe"
        probe_src.write_text(
            '#include <stdio.h>\n'
            '#include "litenpu.h"\n\n'
            "int main(void)\n"
            "{\n"
            "    litenpu_device_t *dev = NULL;\n"
            "    int rc;\n"
            "    rc = litenpu_open_uri(\"npu://99\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_INVALID_ARG || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL npu://99 rc=%d\\n\", rc);\n"
            "        return 1;\n"
            "    }\n"
            "    rc = litenpu_open(\"npu://not-a-bdf\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_INVALID_ARG || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL npu bdf rc=%d\\n\", rc);\n"
            "        return 2;\n"
            "    }\n"
            "    rc = litenpu_open_uri(\"npu_dev://0\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_NOT_FOUND || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL legacy npu_dev rc=%d\\n\", rc);\n"
            "        return 6;\n"
            "    }\n"
            "    rc = litenpu_open_uri(\"soc://\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_NOT_FOUND || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL legacy soc rc=%d\\n\", rc);\n"
            "        return 7;\n"
            "    }\n"
            "    rc = litenpu_open_uri(\"litex://\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_NOT_FOUND || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL legacy litex rc=%d\\n\", rc);\n"
            "        return 8;\n"
            "    }\n"
            "#ifdef LITENPU_PROBE_EXPECT_MOCK\n"
            "    rc = litenpu_open(\"mock://\", NULL, &dev);\n"
            "    if (rc != LITENPU_OK || dev == NULL) {\n"
            "        fprintf(stderr, \"FAIL mock open rc=%d\\n\", rc);\n"
            "        return 3;\n"
            "    }\n"
            "    if (litenpu_get_num_cores(dev) == 0u) {\n"
            "        litenpu_close(dev);\n"
            "        fprintf(stderr, \"FAIL mock cores\\n\");\n"
            "        return 4;\n"
            "    }\n"
            "    litenpu_close(dev);\n"
            "    dev = NULL;\n"
            "#else\n"
            "    rc = litenpu_open_uri(\"mock://\", NULL, &dev);\n"
            "    if (rc != LITENPU_ERR_NOT_FOUND || dev != NULL) {\n"
            "        fprintf(stderr, \"FAIL prod mock rejection rc=%d\\n\", rc);\n"
            "        return 5;\n"
            "    }\n"
            "#endif\n"
            "    printf(\"PASS PUBLIC_STATIC_AUTO_REG\\n\");\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        for mode in ("prod", "mock"):
            with self.subTest(mode=mode):
                out = self._ensure_driver_build(mode)
                self.assertIsNotNone(out)
                assert out is not None  # type narrow
                lib_a = out / "liblitenpu.a"
                lib_so = out / "liblitenpu.so"
                self.assertTrue(lib_a.is_file(), f"missing {lib_a}")
                self.assertTrue(lib_so.is_file(), f"missing {lib_so}")

                nm_a = subprocess.run(
                    [nm_bin, "-g", "--defined-only", str(lib_a)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_a.returncode, 0, nm_a.stderr)
                self.assertIn("litenpu_linux_init", nm_a.stdout)
                self.assertIn("litenpu_backend_npu_dev_ops", nm_a.stdout)
                if mode == "mock":
                    self.assertIn("litenpu_backend_mock_ops", nm_a.stdout)
                else:
                    self.assertNotIn("litenpu_backend_mock_ops", nm_a.stdout)

                nm_so = subprocess.run(
                    [nm_bin, "-D", "--defined-only", str(lib_so)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_so.returncode, 0, nm_so.stderr)
                self.assertRegex(nm_so.stdout, r"\blitenpu_linux_init(?:@@|@|\b)")

                bin_path = self.work / f"public_static_auto_reg_probe_{mode}"
                extra = ["-DLITENPU_PROBE_EXPECT_MOCK=1"] if mode == "mock" else []
                comp = subprocess.run(
                    [
                        cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        *public_inc, *extra, str(probe_src), str(lib_a),
                        "-pthread", "-lm", "-o", str(bin_path),
                    ],
                    cwd=str(_REPO_ROOT), env=self.env,
                    capture_output=True, text=True, timeout=60, check=False,
                )
                self.assertEqual(
                    comp.returncode, 0,
                    f"public-only static link ({mode}) failed:\n{comp.stdout}\n{comp.stderr}",
                )
                run = subprocess.run(
                    [str(bin_path)], cwd=str(_REPO_ROOT), env=self.env,
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(
                    run.returncode, 0,
                    f"public-only auto-registration ({mode}) failed:\n{run.stdout}\n{run.stderr}",
                )
                self.assertIn("PASS PUBLIC_STATIC_AUTO_REG", run.stdout)

    # 5. Internal headers self-contained + composition/include-order checks -------------------------

    def test_05_internal_headers_self_contained_and_include_orders(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cc is None and cxx is None:
            self.skipTest("host C/C++ compiler unavailable")

        include_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{_REPO_ROOT / 'software' / 'include'}",
            f"-I{_REPO_ROOT / 'driver' / 'kernel' / 'include'}",
            f"-I{_REPO_ROOT / 'driver' / 'kernel' / 'include' / 'uapi'}",
        ]
        internal_headers = [
            "litenpu_backend.h",
            "litenpu_baremetal.h",
            "litenpu_bo.h",
            "litenpu_capability_gen.h",
            "litenpu_cmd_builder.h",
            "litenpu_context.h",
            "litenpu_driver.h",
            "litenpu_hw_regs.h",
            "litenpu_linux.h",
            "litenpu_package.h",
            "litenpu_plan.h",
            "litenpu_plan_loader.h",
            "litenpu_profile.h",
            "litenpu_reloc.h",
            "litenpu_runner.h",
            "litenpu_scheduler.h",
            "litenpu_session.h",
            "litenpu_types.h",
        ]
        compilers: list[tuple[str, str, str, str]] = []
        if cc is not None:
            compilers.append((cc, "c99", "c", ".c"))
        if cxx is not None:
            compilers.append((cxx, "c++17", "c++", ".cpp"))

        for compiler, std, _lang, ext in compilers:
            for hdr in internal_headers:
                with self.subTest(std=std, header=hdr):
                    src = self.work / f"hdr_{hdr.replace('.', '_')}_{std.replace('+', 'p')}{ext}"
                    obj = src.with_suffix(".o")
                    src.write_text(
                        f'#include "{hdr}"\n'
                        "int litenpu_phase2_header_probe(int x) { return x + (int)sizeof(void *); }\n",
                        encoding="utf-8",
                    )
                    proc = self._compile(compiler, std, _lang, src, obj, include_flags)
                    self.assertEqual(
                        proc.returncode, 0,
                        f"standalone internal header {hdr} ({std}) failed:\n{proc.stderr}",
                    )

        pkg_asserts = (
            "#if defined(LITENPU_PKG_ABI_VERSION_MIN)\n"
            "#error \"legacy LITENPU_PKG_ABI_VERSION_MIN must not be defined\"\n"
            "#endif\n"
            "typedef char p2_pkg_ver[(LITENPU_PKG_ABI_VERSION == 6u) ? 1 : -1];\n"
            "typedef char p2_pkg_magic[(LITENPU_PKG_MAGIC == 0x4E4E584Cu) ? 1 : -1];\n"
            "typedef char p2_pkg_epi[(LITENPU_CHANNEL_EPILOGUE_BYTES == 12u) ? 1 : -1];\n"
        )
        plan_asserts = (
            "#if defined(LITENPU_PKG_ABI_VERSION_MIN)\n"
            "#error \"legacy LITENPU_PKG_ABI_VERSION_MIN must not be defined\"\n"
            "#endif\n"
            "typedef char p2_plan_abi[(LP_PKG_V6_ABI_VERSION == 6u) ? 1 : -1];\n"
            "typedef char p2_plan_magic[(LP_PKG_V6_MAGIC == 0x4E4E584Cu) ? 1 : -1];\n"
            "typedef char p2_plan_hdr[(sizeof(lp_pkg_v6_header_t) == 128) ? 1 : -1];\n"
            "typedef char p2_plan_geom[(sizeof(lp_hw_geometry_t) == 40) ? 1 : -1];\n"
            "typedef char p2_plan_hdr_bytes[(LP_PKG_V6_HEADER_BYTES == 128u) ? 1 : -1];\n"
        )
        hwregs_asserts = (
            "typedef char p2_hwdesc_size[(sizeof(litenpu_hw_tile_desc_t) == 64) ? 1 : -1];\n"
            "typedef char p2_hwabi[(LITENPU_ABI_VERSION == 3u) ? 1 : -1];\n"
            "typedef char p2_feat_cnn[(LITENPU_FEAT_CNN == 0x03u) ? 1 : -1];\n"
        )
        public_asserts = (
            "typedef char p2_context_handle[(sizeof(litenpu_context_t *) == sizeof(void *)) ? 1 : -1];\n"
            "typedef char p2_public_io[(sizeof(litenpu_io_info_t) == 64) ? 1 : -1];\n"
        )
        profile_asserts = "typedef char p2_profile_default[(LITENPU_PROFILE_ENABLED == 0) ? 1 : -1];\n"
        backend_asserts = (
            "typedef char p2_backend_ver[(LITENPU_BACKEND_OPS_ABI_VERSION == 1u) ? 1 : -1];\n"
            "typedef char p2_backend_size[(sizeof(litenpu_backend_ops_t) == "
            "(LITENPU_BACKEND_OPS_PTR_FIELDS * sizeof(void *))) ? 1 : -1];\n"
        )
        hw_info_asserts = (
            "typedef char p2_hw_info_size[(sizeof(litenpu_hw_info_t) == 176u) ? 1 : -1];\n"
            "typedef char p2_hw_info_flags_off[(offsetof(litenpu_hw_info_t, info_flags) == 8u) ? 1 : -1];\n"
            "typedef char p2_hw_info_cfg_off[(offsetof(litenpu_hw_info_t, hw_config_id) == 76u) ? 1 : -1];\n"
            "typedef char p2_hw_info_sys_clk_off[(offsetof(litenpu_hw_info_t, sys_clk_hz) == 88u) ? 1 : -1];\n"
            "typedef char p2_hw_info_mem_total_off[(offsetof(litenpu_hw_info_t, mem_total_bytes) == 128u) ? 1 : -1];\n"
            "typedef char p2_hw_info_reserved_off[(offsetof(litenpu_hw_info_t, reserved) == 136u) ? 1 : -1];\n"
        )
        combined_asserts = pkg_asserts + hwregs_asserts + public_asserts + profile_asserts + backend_asserts
        compositions: list[tuple[str, list[str], str]] = [
            ("pkg_then_abi", ["litenpu_package.h", "litenpu_abi.h"], pkg_asserts),
            ("abi_then_pkg", ["litenpu_abi.h", "litenpu_package.h"], pkg_asserts),
            ("hwregs_then_abi", ["litenpu_hw_regs.h", "litenpu_abi.h"], hwregs_asserts),
            ("abi_then_hwregs", ["litenpu_abi.h", "litenpu_hw_regs.h"], hwregs_asserts),
            ("pkg_then_hwregs", ["litenpu_package.h", "litenpu_hw_regs.h"], pkg_asserts + hwregs_asserts),
            ("hwregs_then_pkg", ["litenpu_hw_regs.h", "litenpu_package.h"], pkg_asserts + hwregs_asserts),
            ("pkg_then_plan", ["litenpu_package.h", "litenpu_plan.h"], pkg_asserts + plan_asserts),
            ("plan_then_pkg", ["litenpu_plan.h", "litenpu_package.h"], pkg_asserts + plan_asserts),
            ("plan_then_loader", ["litenpu_plan.h", "litenpu_plan_loader.h"], plan_asserts),
            ("loader_then_plan", ["litenpu_plan_loader.h", "litenpu_plan.h"], plan_asserts),
            ("pub_then_ctx", ["litenpu.h", "litenpu_context.h"], public_asserts),
            ("ctx_then_pub", ["litenpu_context.h", "litenpu.h"], public_asserts),
            ("pub_then_pkg", ["litenpu.h", "litenpu_package.h"], pkg_asserts + public_asserts),
            ("pkg_then_pub", ["litenpu_package.h", "litenpu.h"], pkg_asserts + public_asserts),
            ("pub_then_profile", ["litenpu.h", "litenpu_profile.h"], public_asserts + profile_asserts),
            ("profile_then_pub", ["litenpu_profile.h", "litenpu.h"], public_asserts + profile_asserts),
            ("pub_then_backend", ["litenpu.h", "litenpu_backend.h"], public_asserts + backend_asserts),
            ("backend_then_pub", ["litenpu_backend.h", "litenpu.h"], public_asserts + backend_asserts),
            ("hw_info_then_bo", ["litenpu_hw_info.h", "litenpu_bo.h"], hw_info_asserts),
            ("bo_then_hw_info", ["litenpu_bo.h", "litenpu_hw_info.h"], hw_info_asserts),
            (
                "combined_public_internal",
                ["litenpu.h", "litenpu_context.h", "litenpu_package.h",
                 "litenpu_profile.h", "litenpu_backend.h"],
                combined_asserts,
            ),
            (
                "combined_internal_public",
                ["litenpu_backend.h", "litenpu_profile.h", "litenpu_package.h",
                 "litenpu_context.h", "litenpu.h"],
                combined_asserts,
            ),
        ]
        for compiler, std, _lang, ext in compilers:
            for tag, headers, asserts in compositions:
                with self.subTest(std=std, composition=tag):
                    src = self.work / f"compose_{tag}_{std.replace('+', 'p')}{ext}"
                    obj = src.with_suffix(".o")
                    src.write_text(
                        "\n".join(f'#include "{h}"' for h in headers) + "\n"
                        + asserts
                        + "int litenpu_phase2_compose_probe(void) { return 0; }\n",
                        encoding="utf-8",
                    )
                    proc = self._compile(compiler, std, _lang, src, obj, include_flags)
                    self.assertEqual(
                        proc.returncode, 0,
                        f"composition {tag} ({std}) failed:\n{proc.stderr}",
                    )

        # Removed v5 package symbols must not be declared by internal/public v6 headers.
        removed_probes = (
            ("litenpu_pkg_header_t", "litenpu_pkg_header_t p2_removed_pkg_header;"),
            ("litenpu_pkg_io_binding_t", "litenpu_pkg_io_binding_t p2_removed_io_binding;"),
            ("litenpu_pkg_layout64", "void p2_removed_layout64(void) { (void)litenpu_pkg_layout64(0, 0, 0, 0); }"),
        )
        for compiler, std, lang, ext in compilers:
            for tag, body in removed_probes:
                with self.subTest(std=std, removed_symbol=tag):
                    src = self.work / f"removed_{tag}_{std.replace('+', 'p')}{ext}"
                    obj = src.with_suffix(".o")
                    src.write_text(
                        '#include "litenpu_package.h"\n'
                        '#include "litenpu_abi.h"\n'
                        + body + "\n",
                        encoding="utf-8",
                    )
                    proc = self._compile(compiler, std, lang, src, obj, include_flags)
                    self.assertNotEqual(
                        proc.returncode, 0,
                        f"removed v5 symbol {tag} unexpectedly compiled ({std})",
                    )

    # 6. Backend ops contract ----------------------------------------------------------------------

    def test_06_backend_ops_abi_version_and_vtable_layout_static_asserts(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cc is None and cxx is None:
            self.skipTest("host C/C++ compiler unavailable")
        header_text = (_REPO_ROOT / "driver" / "include" / "internal" / "litenpu_backend.h").read_text(
            encoding="utf-8"
        )
        self.assertRegex(header_text, r"#define\s+LITENPU_BACKEND_OPS_ABI_VERSION\s+1u\b")
        self.assertRegex(header_text, r"#define\s+LITENPU_BACKEND_OPS_PTR_FIELDS\s+12u\b")
        source = (
            '#include <stddef.h>\n'
            '#include "litenpu_backend.h"\n'
            + _portable_assert_macro()
            + "P2_SA(LITENPU_BACKEND_OPS_ABI_VERSION == 1u, abi_version);\n"
            + "P2_SA(LITENPU_BACKEND_OPS_PTR_FIELDS == 12u, ptr_fields);\n"
            + "P2_SA(sizeof(litenpu_backend_ops_t) == (12u * sizeof(void *)), struct_size);\n"
            + "P2_SA(LITENPU_BACKEND_OPS_STRUCT_SIZE == (uint32_t)sizeof(litenpu_backend_ops_t), macro_size);\n"
            + "int litenpu_phase2_backend_contract_probe(void) { return 0; }\n"
        )
        include_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
        ]
        for compiler, std, lang, ext in (
            ((cc, "c99", "c", ".c") if cc is not None else None),
            ((cxx, "c++17", "c++", ".cpp") if cxx is not None else None),
        ):
            if compiler is None:
                continue
            src = self.work / f"backend_contract_{std.replace('+', 'p')}{ext}"
            obj = src.with_suffix(".o")
            src.write_text(source, encoding="utf-8")
            proc = self._compile(compiler, std, lang, src, obj, include_flags)
            self.assertEqual(proc.returncode, 0, f"backend contract ({std}) failed:\n{proc.stderr}")

    # 7. Profile header semantics ------------------------------------------------------------------

    def test_07_profile_header_disabled_noops_and_enabled_smoke(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        include_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
        ]
        disabled_src = (
            "#include <stdio.h>\n"
            '#include "litenpu_profile.h"\n'
            "#if LITENPU_PROFILE_ENABLED != 0\n"
            '#error "LITENPU_PROFILE_ENABLED must default to 0"\n'
            "#endif\n"
            "typedef char p2_profile_schema[(LITENPU_PROFILE_SCHEMA_VERSION == 1u) ? 1 : -1];\n"
            "typedef char p2_profile_phases[(LITENPU_PROFILE_PHASE_COUNT == 12u) ? 1 : -1];\n"
            "typedef char p2_profile_counters[(LITENPU_PROFILE_COUNTER_COUNT == 16u) ? 1 : -1];\n"
            "static int g_side_effect_calls = 0;\n"
            "static int bump(void) { g_side_effect_calls++; return 1; }\n"
            "int main(void)\n"
            "{\n"
            "    litenpu_profile_counters_t c;\n"
            "    int live = 0;\n"
            "    uint32_t i;\n"
            "    litenpu_profile_init(&c);\n"
            "    LITENPU_PROFILE_MARK(&c, bump());\n"
            "    LITENPU_PROFILE_COUNTER(&c, bump());\n"
            "    LITENPU_PROFILE_ADD(&c, bump(), bump());\n"
            "    if (g_side_effect_calls == -1) { live = bump(); }\n"
            "    LITENPU_PROFILE_MARK(NULL, 0);\n"
            "    LITENPU_PROFILE_COUNTER(NULL, 0);\n"
            "    LITENPU_PROFILE_ADD(NULL, 0, 0);\n"
            "    if (g_side_effect_calls != 0) return 1;\n"
            "    if (live != 0) return 2;\n"
            "    for (i = 0u; i < LITENPU_PROFILE_PHASE_COUNT; ++i) {\n"
            "        if (c.phases[i] != 0ULL) return 3;\n"
            "    }\n"
            "    for (i = 0u; i < LITENPU_PROFILE_COUNTER_COUNT; ++i) {\n"
            "        if (c.counters[i] != 0ULL) return 4;\n"
            "    }\n"
            '    printf("PASS PROFILE_DISABLED\\n");\n'
            "    return 0;\n"
            "}\n"
        )
        run = self._compile_and_run_c(cc, "c99", "profile_disabled_probe", disabled_src, include_flags)
        self.assertEqual(run.returncode, 0, f"disabled profile probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS PROFILE_DISABLED", run.stdout)

        # Disabled hooks must not evaluate arguments / reference symbols in generated code.
        sym_src = self.work / "profile_disabled_symbols.c"
        sym_obj = self.work / "profile_disabled_symbols.o"
        sym_src.write_text(
            '#include "litenpu_profile.h"\n'
            "extern int profile_disabled_arg_symbol(void);\n"
            "void litenpu_phase2_profile_symbol_probe(litenpu_profile_counters_t *c)\n"
            "{\n"
            "    (void)c;\n"
            "    LITENPU_PROFILE_MARK(c, profile_disabled_arg_symbol());\n"
            "    LITENPU_PROFILE_COUNTER(c, profile_disabled_arg_symbol());\n"
            "    LITENPU_PROFILE_ADD(c, profile_disabled_arg_symbol(), profile_disabled_arg_symbol());\n"
            "}\n",
            encoding="utf-8",
        )
        comp = self._compile(cc, "c99", "c", sym_src, sym_obj, include_flags)
        self.assertEqual(comp.returncode, 0, f"disabled profile symbol probe failed:\n{comp.stderr}")
        nm_bin = shutil.which("nm")
        if nm_bin is not None:
            nm = subprocess.run([nm_bin, "-u", str(sym_obj)],
                                capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(nm.returncode, 0, nm.stderr)
            self.assertNotIn("profile_disabled_arg_symbol", nm.stdout)
            self.assertNotIn("litenpu_profile", nm.stdout)

        enabled_src = (
            "#include <stdio.h>\n"
            '#include "litenpu_profile.h"\n'
            "#if LITENPU_PROFILE_ENABLED != 1\n"
            '#error "LITENPU_PROFILE_ENABLED build override not applied"\n'
            "#endif\n"
            "static int bump(void) { return 5; }\n"
            "int main(void)\n"
            "{\n"
            "    litenpu_profile_counters_t c;\n"
            "    litenpu_profile_init(&c);\n"
            "    LITENPU_PROFILE_MARK(&c, LITENPU_PROFILE_PHASE_SESSION_RUN);\n"
            "    LITENPU_PROFILE_MARK(&c, LITENPU_PROFILE_PHASE_SESSION_RUN);\n"
            "    LITENPU_PROFILE_COUNTER(&c, LITENPU_PROFILE_COUNTER_HW_LAYERS);\n"
            "    LITENPU_PROFILE_ADD(&c, LITENPU_PROFILE_COUNTER_SYNC_BYTES, 123);\n"
            "    LITENPU_PROFILE_ADD(&c, LITENPU_PROFILE_COUNTER_SYNC_BYTES, bump());\n"
            "    LITENPU_PROFILE_MARK(NULL, LITENPU_PROFILE_PHASE_SYNC);\n"
            "    LITENPU_PROFILE_COUNTER(NULL, LITENPU_PROFILE_COUNTER_ERRORS);\n"
            "    LITENPU_PROFILE_ADD(NULL, LITENPU_PROFILE_COUNTER_ERRORS, 9);\n"
            "    if (c.phases[LITENPU_PROFILE_PHASE_SESSION_RUN] != 2ULL) return 1;\n"
            "    if (c.counters[LITENPU_PROFILE_COUNTER_HW_LAYERS] != 1ULL) return 2;\n"
            "    if (c.counters[LITENPU_PROFILE_COUNTER_SYNC_BYTES] != 128ULL) return 3;\n"
            "    if (c.counters[LITENPU_PROFILE_COUNTER_ERRORS] != 0ULL) return 4;\n"
            '    printf("PASS PROFILE_ENABLED\\n");\n'
            "    return 0;\n"
            "}\n"
        )
        run = self._compile_and_run_c(
            cc, "c99", "profile_enabled_probe", enabled_src, include_flags,
            extra_flags=["-DLITENPU_PROFILE_ENABLED=1"],
        )
        self.assertEqual(run.returncode, 0, f"enabled profile probe failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS PROFILE_ENABLED", run.stdout)

    # 8. v6-only package acceptance + clean rejects (legacy v4/v5/unknown ABI and corruption) ----

    def test_08_package_abi_v6_only_accept_and_clean_reject(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")

        cfg = HardwareConfig(features=HWFeature.CNN)
        model = _build_v6_fixture_model()
        onnx_path = self.work / "v6_fixture.onnx"
        onnx.save(model, str(onnx_path))
        compiled = compile_onnx_to_package(str(onnx_path), hw_config=cfg)
        alias = pb.build_v6_package_from_onnx(str(onnx_path), hw_config=cfg)
        self.assertEqual(alias.pkg_bytes, compiled.pkg_bytes)
        valid_v6 = bytes(compiled.pkg_bytes)

        self.assertEqual(LITENPU_PKG_ABI_VERSION, 6)
        self.assertEqual(compiled.header.abi_version, 6)
        parsed = parse_package(valid_v6, hw_config=cfg)
        self.assertIsInstance(parsed, ps.ParsedPackage)
        self.assertEqual(parsed.header.magic, LITENPU_PKG_MAGIC)
        self.assertEqual(parsed.header.abi_version, 6)
        self.assertEqual(parsed.header.magic, int(ps.PKG_V6_MAGIC))
        self.assertEqual(parsed.header.abi_version, int(ps.PKG_V6_ABI_VERSION))
        self.assertEqual(parsed.plan_header.schema_version, int(ps.LP_PLAN_SCHEMA_VERSION))
        self.assertEqual(parsed.hw_geometry, ps.hw_geometry_from_hw_config(cfg))
        self.assertEqual(parsed.required_features, int(compiled.header.required_features))
        parsed_schema = ps.parse_v6_package(
            valid_v6,
            expected_hw_geometry=ps.hw_geometry_from_hw_config(cfg),
            feature_mask=int(cfg.feature_mask),
        )
        self.assertEqual(parsed_schema.header, parsed.header)
        self.assertEqual(parsed_schema.plan_header, parsed.plan_header)
        self.assertEqual(compiled.header.num_io_bindings, int(parsed.plan_header.num_io))
        self.assertEqual(parsed.constants[:4], b"LCP2")
        regions = pp.split_constants_regions(parsed.constants)
        io_recs = pp.unpack_v6_io_records(regions["io_records"])
        self.assertEqual(len(io_recs), int(parsed.plan_header.num_io))
        self.assertEqual(
            [rec.name for rec in io_recs],
            [*compiled.graph_ir.input_names, *compiled.graph_ir.output_names],
        )
        self.assertEqual([rec.direction for rec in io_recs], [0, 1])

        # Independent v6 oracle accepts and executes the compiled package.
        emu = GoldenTileEmulator(valid_v6, hw_config=cfg)
        self.assertEqual(emu.header.abi_version, 6)
        self.assertEqual(emu.header.magic, LITENPU_PKG_MAGIC)
        self.assertEqual(len(emu.layers), len(parsed.steps))
        q_in = np.zeros(tuple(compiled.graph_ir.input_nchw_shape), dtype=np.int8)
        self.assertGreaterEqual(np.asarray(emu.run(q_in)).size, 1)

        # Compiler CLI emits the same deterministic v6 package + v6 metadata.
        cli_pkg = self.work / "cli_v6_fixture.pkg.bin"
        cli_meta = self.work / "cli_v6_fixture.json"
        for path in (cli_pkg, cli_meta):
            if path.exists():
                path.unlink()
        cli = subprocess.run(
            [
                sys.executable, "compiler/cli.py",
                "--model", str(onnx_path),
                "--output", str(cli_pkg),
                "--meta-json", str(cli_meta),
                "--quiet",
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(cli.returncode, 0, f"compiler CLI failed:\n{cli.stdout}\n{cli.stderr}")
        self.assertEqual(cli_pkg.read_bytes(), valid_v6)
        self.assertEqual(parse_package(cli_pkg.read_bytes(), hw_config=cfg).header.abi_version, 6)
        meta = json.loads(cli_meta.read_text(encoding="utf-8"))
        self.assertEqual(meta["abi_version"], 6)
        self.assertEqual(meta["pkg_bytes"], len(valid_v6))
        self.assertEqual(meta["schema"], "litenpu_v6_package_metadata_v1")
        self.assertEqual(build_metadata_dict(compiled), compiled.metadata)
        hdr_c = format_c_header(valid_v6, compiled)
        self.assertIn("#define LITENPU_MODEL_PKG_ABI_VERSION  6u", hdr_c)
        self.assertNotIn("LITENPU_PKG_ABI_VERSION_MIN", hdr_c)

        # v6-only ABI predicate + absence of legacy MIN macro/type (C helper probe).
        abi_probe_src = r'''
#include <stdio.h>
#include "litenpu_package.h"
#include "litenpu_abi.h"
#if !defined(LITENPU_PKG_ABI_VERSION) || (LITENPU_PKG_ABI_VERSION != 6u)
#error "LITENPU_PKG_ABI_VERSION must be 6"
#endif
#if defined(LITENPU_PKG_ABI_VERSION_MIN)
#error "LITENPU_PKG_ABI_VERSION_MIN must not be defined"
#endif
int main(void)
{
    if (litenpu_pkg_abi_supported(0u) != 0) return 2;
    if (litenpu_pkg_abi_supported(4u) != 0) return 3;
    if (litenpu_pkg_abi_supported(5u) != 0) return 4;
    if (litenpu_pkg_abi_supported(6u) != 1) return 5;
    if (litenpu_pkg_abi_supported(7u) != 0) return 6;
    if (litenpu_pkg_abi_supported(99u) != 0) return 7;
    printf("PASS ABI_V6_ONLY\n");
    return 0;
}
'''
        abi_run = self._compile_and_run_c(
            cc, "c99", "v6_abi_predicate_probe", abi_probe_src,
            [
                f"-I{get_driver_include_dir()}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{_REPO_ROOT / 'software' / 'include'}",
            ],
        )
        self.assertEqual(abi_run.returncode, 0, f"C ABI predicate probe failed:\n{abi_run.stdout}\n{abi_run.stderr}")
        self.assertIn("PASS ABI_V6_ONLY", abi_run.stdout)
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED"))

        # Build deterministic legacy-ABI + corrupted-v6 negative fixtures (never accepted).
        fixtures: list[tuple[str, bytes, int]] = []
        for abi in (0, 3, 4, 5, 7, 99, 0xFFFFFFFF):
            minimal = struct.pack("<II", LITENPU_PKG_MAGIC, abi)
            fixtures.append((f"legacy_abi_{abi:x}.bin", minimal, int(ps.LP_ERR_BAD_ABI)))
        for abi in (4, 5, 99):
            mutated = bytearray(valid_v6)
            struct.pack_into("<I", mutated, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), abi)
            mutated[-1] ^= 0xFF
            fixtures.append((f"v6_full_mut_abi_{abi}.bin", bytes(mutated), int(ps.LP_ERR_BAD_ABI)))

        bad_magic = bytearray(valid_v6)
        struct.pack_into("<I", bad_magic, 0, 0xDEADBEEF)
        fixtures.append(("bad_magic_full.bin", bytes(bad_magic), int(ps.LP_ERR_BAD_MAGIC)))
        fixtures.append(("bad_magic_min.bin", struct.pack("<II", 0xDEADBEEF, 6), int(ps.LP_ERR_BAD_MAGIC)))

        bad_crc_payload = bytearray(valid_v6)
        bad_crc_payload[-17] ^= 0x5A
        fixtures.append(("bad_crc_payload.bin", bytes(bad_crc_payload), int(ps.LP_ERR_CRC_MISMATCH)))
        bad_crc_header = bytearray(valid_v6)
        old_crc = struct.unpack_from(
            "<I", bad_crc_header, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32)
        )[0]
        struct.pack_into(
            "<I", bad_crc_header, int(ps.LP_PKG_V6_HEADER_OFFSET_PAYLOAD_CRC32),
            old_crc ^ 0xFFFFFFFF,
        )
        fixtures.append(("bad_crc_header.bin", bytes(bad_crc_header), int(ps.LP_ERR_CRC_MISMATCH)))

        for label, blob in (
            ("empty", b""),
            ("short_4", valid_v6[:4]),
            ("short_header_7", valid_v6[:7]),
            ("short_header_8", valid_v6[:8]),
            ("short_header_63", valid_v6[:63]),
            ("short_header_127", valid_v6[:127]),
            ("header_only_128", valid_v6[:128]),
            ("truncated_minus_64", valid_v6[:-64]),
            ("truncated_minus_1", valid_v6[:-1]),
        ):
            fixtures.append((f"truncated_{label}.bin", blob, int(ps.LP_ERR_PKG_TRUNCATED)))

        for count in (0, 2):
            pkg = ps.build_v6_package(parsed.plan, exec_plan_count=count)
            fixtures.append((f"plan_count_{count}.bin", pkg, int(ps.LP_ERR_PLAN_COUNT)))

        t0 = parsed.tensors[0]
        span0 = t0.spans[0]
        bad_tensor_plan = replace(
            parsed.plan,
            tensors=(replace(t0, spans=(replace(span0, byte_len=0xFFFFF),)),) + tuple(parsed.tensors[1:]),
        )
        fixtures.append(("bad_tensor_bounds.bin", ps.build_v6_package(bad_tensor_plan), int(ps.LP_ERR_BAD_PLAN)))

        s0 = parsed.steps[0]
        bad_step_plan = replace(
            parsed.plan,
            steps=(replace(s0, payload_offset=0xFFFFF),) + tuple(parsed.steps[1:]),
        )
        fixtures.append(("bad_step_bounds.bin", ps.build_v6_package(bad_step_plan), int(ps.LP_ERR_BAD_PLAN)))

        # Write deterministic fixture files for C loader/driver end-to-end checks.
        pkg_dir = self.work / "pkg_fixtures"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "valid_v6.bin").write_bytes(valid_v6)
        for name, blob, _ in fixtures:
            (pkg_dir / name).write_bytes(blob)

        # C loader (`lp_pkg_load_and_validate_ctx`) accepts the v6 positive fixture + geometry/features.
        probe = _compile_v6_loader_probe(self.work, cc, self.env)
        valid_fields = _run_v6_loader_probe(
            probe, valid_v6, expect_rc=int(ps.LP_ERR_OK),
            geometry=ps.hw_geometry_from_hw_config(cfg),
            available_features=int(cfg.feature_mask),
            cwd=_REPO_ROOT, env=self.env,
        )
        self.assertEqual(valid_fields["load_rc"], "0")
        self.assertEqual(valid_fields["diag_code"], "0")

        code_names = {int(v): str(k) for k, v in ps.ERROR_CODES.items()}
        for name, blob, expected_code in fixtures:
            with self.subTest(fixture=name):
                # parse_package rejects deterministically with exact numeric code/name.
                with self.assertRaises(PackageParseError) as cm:
                    parse_package(blob)
                err = cm.exception
                self.assertIsInstance(err, ValueError)
                self.assertIsInstance(err, ps.PlanValidationError)
                self.assertEqual(err.code, int(expected_code))
                self.assertEqual(err.code_name, code_names[int(expected_code)])
                with self.assertRaises(PackageParseError) as cm2:
                    parse_package(blob)
                self.assertEqual((cm2.exception.code, str(cm2.exception)), (err.code, str(err)))

                # plan_schema parser rejects deterministically with same numeric code.
                with self.assertRaises(ps.PlanValidationError) as cm_schema:
                    ps.parse_v6_package(blob)
                self.assertEqual(cm_schema.exception.code, int(expected_code))
                self.assertEqual(cm_schema.exception.code, err.code)

                # Clean-room oracle rejects independently with same numeric code.
                with self.assertRaises(V6PackageError) as cm_emu:
                    GoldenTileEmulator(blob)
                self.assertEqual(cm_emu.exception.code, int(expected_code))
                self.assertIsInstance(cm_emu.exception, ValueError)

                # C loader/validator returns the same deterministic code.
                c_fields = _run_v6_loader_probe(
                    probe, blob, expect_rc=int(expected_code),
                    cwd=_REPO_ROOT, env=self.env,
                )
                self.assertEqual(int(c_fields["load_rc"]), int(expected_code))
                self.assertEqual(int(c_fields["diag_code"]), int(expected_code))

                # BAD_ABI specifically reports the rejected ABI before payload parsing.
                if int(expected_code) == int(ps.LP_ERR_BAD_ABI):
                    self.assertEqual(err.code_name, "BAD_ABI")
                    self.assertIn("ABI version", str(err))

        # C driver model loader end-to-end accept/reject via public-only mock static library.
        make_bin = shutil.which("make")
        if make_bin is None:
            self.skipTest("make unavailable for C driver package fixture check")
        out_dir = self._ensure_driver_build("mock")
        self.assertIsNotNone(out_dir)
        assert out_dir is not None
        driver_probe_src = self.work / "c_driver_pkg_fixture_probe.c"
        driver_probe_bin = self.work / "c_driver_pkg_fixture_probe"
        expected_layers = len(parsed.steps)
        driver_probe_src.write_text(
            r'''#include <stdio.h>
#include <stdlib.h>
#include "litenpu.h"

static int expect_load(litenpu_device_t *dev, const char *path, int expected,
                       unsigned expected_layers)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    unsigned char *buf = NULL;
    size_t n = 0u;
    litenpu_model_t *model = NULL;
    int rc;

    if (fp == NULL) { fprintf(stderr, "FAIL open %s\n", path); return 1; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return 2; }
    sz = ftell(fp);
    if (sz < 0) { fclose(fp); return 3; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return 4; }
    n = (size_t)sz;
    buf = (unsigned char *)malloc(n > 0u ? n : 1u);
    if (buf == NULL) { fclose(fp); return 5; }
    if (n > 0u && fread(buf, 1u, n, fp) != n) { free(buf); fclose(fp); return 6; }
    fclose(fp);
    rc = litenpu_model_load_buffer(dev, buf, n, NULL, &model);
    free(buf);
    if (rc != expected) {
        fprintf(stderr, "FAIL %s expected=%d got=%d\n", path, expected, rc);
        if (model != NULL) litenpu_model_destroy(model);
        return 7;
    }
    if (expected == LITENPU_OK) {
        litenpu_model_info_t info;
        if (model == NULL) return 8;
        if (litenpu_model_get_info(model, &info) != LITENPU_OK ||
            info.num_layers != expected_layers) {
            fprintf(stderr, "FAIL %s layers=%u expected=%u\n", path,
                    (unsigned)info.num_layers, expected_layers);
            litenpu_model_destroy(model);
            return 9;
        }
        litenpu_model_destroy(model);
    } else if (model != NULL) {
        litenpu_model_destroy(model);
        return 10;
    }
    return 0;
}

int main(int argc, char **argv)
{
    litenpu_device_t *dev = NULL;
    int i;
    int rc = 0;
    if (argc < 4 || ((argc - 1) % 3) != 0) return 64;
    if (litenpu_open("mock://?onchip_kb=0", NULL, &dev) != LITENPU_OK || dev == NULL) return 65;
    for (i = 1; i + 2 < argc; i += 3) {
        rc |= expect_load(dev, argv[i], atoi(argv[i + 1]),
                          (unsigned)strtoul(argv[i + 2], NULL, 0));
    }
    litenpu_close(dev);
    if (rc == 0) printf("PASS C_DRIVER_V6_PKG_FIXTURES\n");
    return (rc == 0) ? 0 : 1;
}
''',
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                f"-I{get_driver_include_dir()}", str(driver_probe_src),
                str(out_dir / "liblitenpu.a"), "-pthread", "-lm", "-o", str(driver_probe_bin),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            comp.returncode, 0,
            f"C driver fixture probe compile failed:\n{comp.stdout}\n{comp.stderr}",
        )
        args = [str(driver_probe_bin), str(pkg_dir / "valid_v6.bin"), "0", str(expected_layers)]
        for name, _blob, expected_code in fixtures:
            args.extend([str(pkg_dir / name), str(int(expected_code)), "0"])
        run = subprocess.run(
            args, cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"C driver fixture probe failed:\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("PASS C_DRIVER_V6_PKG_FIXTURES", run.stdout)

    # 9. A-03 contract generator --check + tamper reverse gate -------------------------------------

    def test_09_contract_generator_check_and_tamper_gate(self) -> None:
        from tools import gen_contracts as gc  # noqa: WPS433

        env = get_tool_env(include_vivado=False)
        self.assertEqual(len(gc.GENERATED_RELS), 11)
        gen_rels = [
            "compiler/_contract_gen.py",
            "driver/include/internal/litenpu_capability_gen.h",
            "driver/kernel/include/uapi/litenpu_contract_gen.h",
            "adapters/onnxruntime/_ep_context_gen.py",
            "adapters/onnxruntime/_ep_context_gen.h",
        ]
        repo_before = {rel: hashlib.sha256((_REPO_ROOT / rel).read_bytes()).hexdigest() for rel in gen_rels}
        check = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check"],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            check.returncode, 0,
            f"gen_contracts.py --check failed:\nSTDOUT:\n{check.stdout}\nSTDERR:\n{check.stderr}",
        )
        self.assertIn("Contract check OK", check.stdout)

        base = get_build_dir("refactor", "swstack2", "P9", "S3", "test_abi_compat", "contract_tamper")
        shutil.rmtree(base, ignore_errors=True)
        root = base / "root"
        out = base / "out"
        (root / "spec").mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            _REPO_ROOT / "spec" / "capability_geometry.json",
            root / "spec" / "capability_geometry.json",
        )
        rel_root = _rel_to_repo(root)
        rel_out = _rel_to_repo(out)
        write = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--write",
                "--root", rel_root, "--output-dir", rel_out,
            ],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            write.returncode, 0,
            f"gen_contracts.py --write fixture failed:\n{write.stdout}\n{write.stderr}",
        )
        for rel in gen_rels:
            generated = out / rel
            self.assertTrue(generated.is_file(), f"generator did not write {rel}")
            self.assertEqual(
                generated.read_bytes(), (_REPO_ROOT / rel).read_bytes(),
                f"generated fixture differs from committed {rel}",
            )
        check_fixture = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--check",
                "--root", rel_root, "--output-dir", rel_out,
            ],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(check_fixture.returncode, 0, check_fixture.stderr)
        for rel in gen_rels:
            with self.subTest(tampered=rel):
                generated = out / rel
                original = generated.read_text(encoding="utf-8")
                marker = "\n# tampered\n" if rel.endswith(".py") else "\n/* tampered */\n"
                generated.write_text(original + marker, encoding="utf-8")
                tampered = subprocess.run(
                    [
                        sys.executable, "tools/gen_contracts.py", "--check",
                        "--root", rel_root, "--output-dir", rel_out,
                    ],
                    cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertNotEqual(
                    tampered.returncode, 0,
                    f"gen_contracts.py --check accepted tampered {rel}:\n{tampered.stdout}\n{tampered.stderr}",
                )
                self.assertIn(f"STALE {rel}", tampered.stderr)
                generated.write_text(original, encoding="utf-8")
        # Missing generated artifact must also be reported stale.
        missing = out / gen_rels[0]
        original = missing.read_text(encoding="utf-8")
        missing.unlink()
        absent = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--check",
                "--root", rel_root, "--output-dir", rel_out,
            ],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertNotEqual(absent.returncode, 0)
        self.assertIn(f"STALE {gen_rels[0]}", absent.stderr)
        missing.write_text(original, encoding="utf-8")
        # Repository generated artifacts must remain untouched by the fixture tamper test.
        repo_after = {rel: hashlib.sha256((_REPO_ROOT / rel).read_bytes()).hexdigest() for rel in gen_rels}
        self.assertEqual(repo_before, repo_after)

        # Cross-language constants: spec -> generated Python -> C/UAPI/public headers.
        spec = json.loads(
            (_REPO_ROOT / "spec" / "capability_geometry.json").read_text(encoding="utf-8")
        )
        from litenpu.compiler import _contract_gen  # noqa: WPS433

        self.assertEqual(_contract_gen.PKG_MAGIC, spec["abi"]["pkg_magic"])
        self.assertEqual(_contract_gen.PKG_ABI_VERSION, spec["abi"]["pkg_abi_version"])
        self.assertEqual(spec["abi"]["pkg_abi_version"], 6)
        self.assertEqual(_contract_gen.PKG_ABI_VERSION, 6)
        self.assertEqual(_contract_gen.PKG_ABI_VERSION, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(_contract_gen.PKG_MAGIC, LITENPU_PKG_MAGIC)
        self.assertEqual(LITENPU_PKG_ABI_VERSION, 6)
        self.assertFalse(hasattr(_contract_gen, "PKG_ABI_VERSION_MIN"))
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN"))
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED"))
        self.assertNotIn("pkg_abi_version_min", spec["abi"])
        spec_text = (_REPO_ROOT / "spec" / "capability_geometry.json").read_text(encoding="utf-8")
        self.assertNotIn("pkg_abi_version_min", spec_text)
        cap_text = (_REPO_ROOT / "driver/include/internal/litenpu_capability_gen.h").read_text(
            encoding="utf-8"
        )
        uapi_text = (_REPO_ROOT / "driver/kernel/include/uapi/litenpu_contract_gen.h").read_text(
            encoding="utf-8"
        )
        public_text = (_REPO_ROOT / "driver/include/litenpu.h").read_text(encoding="utf-8")
        abi_text = (_REPO_ROOT / "software/include/litenpu_abi.h").read_text(encoding="utf-8")
        for rel in gen_rels:
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("PKG_ABI_VERSION_MIN", text, f"legacy MIN symbol in {rel}")
        self.assertNotIn("LITENPU_PKG_ABI_VERSION_MIN", abi_text)
        self.assertRegex(abi_text, r"#define\s+LITENPU_PKG_ABI_VERSION\s+6u\b")
        self.assertRegex(cap_text, rf"#define\s+LITENPU_PKG_ABI_VERSION\s+{int(spec['abi']['pkg_abi_version'])}u\b")
        self.assertRegex(cap_text, rf"#define\s+LITENPU_PKG_MAGIC\s+0x{int(spec['abi']['pkg_magic']):08X}u\b")
        self.assertRegex(uapi_text, rf"#define\s+NPU_CONTRACT_HW_ABI_VERSION\s+{int(spec['abi']['hw_abi_version'])}u\b")
        self.assertRegex(public_text, rf"#define\s+LITENPU_MAX_CORES\s+{int(spec['abi']['max_cores'])}u\b")
        for name, val in spec["features"]["bits"].items():
            self.assertIn(f"LITENPU_FEAT_{name}", cap_text)
            self.assertIn(f"NPU_CONTRACT_FEAT_{name}", uapi_text)
            self.assertIn(f"LITENPU_FEAT_{name}", public_text)
            self.assertEqual(int(_contract_gen.FEATURE_BITS[name]), int(val))

    # 10. Public load/admission diagnostic ABI snapshot + export/map contract ---------------------

    def test_10_public_load_diag_abi_snapshot_exports_and_map(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        public_inc = [f"-I{get_driver_include_dir()}"]
        source = (
            '#include <stddef.h>\n'
            '#include "litenpu.h"\n'
            + _portable_assert_macro()
            + "P2_SA(sizeof(litenpu_load_diag_t) == 64u, load_diag_size);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, code) == 0u, diag_code);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, cause) == 4u, diag_cause);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, section_id) == 8u, diag_section);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, reserved0) == 10u, diag_reserved0);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, step_index) == 12u, diag_step);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, tile_index) == 16u, diag_tile);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, field_offset) == 20u, diag_field);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, expected) == 24u, diag_expected);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, actual) == 32u, diag_actual);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, required_bytes) == 40u, diag_req);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, available_bytes) == 48u, diag_avail);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, required_onchip_bytes) == 56u, diag_req_oc);\n"
            + "P2_SA(offsetof(litenpu_load_diag_t, available_onchip_bytes) == 60u, diag_avail_oc);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_NONE == 0, cause_none);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM == 4, cause_dev_oom);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM == 5, cause_oc_oom);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED == 6, cause_pool);\n"
            + "P2_SA((int)LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL == 7, cause_arena);\n"
            + "P2_SA(sizeof(litenpu_parallel_item_t) == 40u, parallel_item_size);\n"
            + "P2_SA(offsetof(litenpu_parallel_item_t, ctx) == 0u, parallel_item_ctx);\n"
            + "P2_SA(offsetof(litenpu_parallel_item_t, inputs) == 8u, parallel_item_inputs);\n"
            + "P2_SA(offsetof(litenpu_parallel_item_t, num_in) == 16u, parallel_item_num_in);\n"
            + "P2_SA(offsetof(litenpu_parallel_item_t, outputs) == 24u, parallel_item_outputs);\n"
            + "P2_SA(offsetof(litenpu_parallel_item_t, num_out) == 32u, parallel_item_num_out);\n"
            + "int litenpu_phase5_load_diag_abi_probe(void)\n"
            + "{\n"
            + "    void (*init_fn)(litenpu_load_diag_t *) = litenpu_load_diag_init;\n"
            + "    const char *(*name_fn)(litenpu_load_diag_cause_t) = litenpu_load_diag_cause_name;\n"
            + "    int (*load_fn)(litenpu_device_t *, const void *, size_t,\n"
            + "                   const litenpu_model_cfg_t *, litenpu_model_t **,\n"
            + "                   litenpu_load_diag_t *) = litenpu_model_load_buffer_ex;\n"
            + "    int (*shared_fn)(litenpu_device_t *, const void *, size_t,\n"
            + "                     const litenpu_model_cfg_t *, const litenpu_model_t *,\n"
            + "                     litenpu_model_t **, litenpu_load_diag_t *) =\n"
            + "        litenpu_model_load_buffer_shared;\n"
            + "    int (*get_fn)(const litenpu_model_t *, litenpu_load_diag_t *) =\n"
            + "        litenpu_model_get_load_diag;\n"
            + "    int (*ctx_fn)(const litenpu_model_t *, const litenpu_context_cfg_t *,\n"
            + "                  litenpu_context_t **, litenpu_load_diag_t *) =\n"
            + "        litenpu_model_create_context_ex;\n"
            + "    int (*pg_fn)(const litenpu_parallel_item_t *, uint32_t, uint32_t,\n"
            + "                 litenpu_run_stats_t *) = litenpu_run_parallel_group;\n"
            + "    litenpu_load_diag_t d;\n"
            + "    litenpu_load_diag_init(&d);\n"
            + "    return (init_fn != NULL && name_fn != NULL && load_fn != NULL &&\n"
            + "            shared_fn != NULL && get_fn != NULL && ctx_fn != NULL &&\n"
            + "            pg_fn != NULL &&\n"
            + "            d.code == LITENPU_OK && d.cause == LITENPU_LOAD_DIAG_CAUSE_NONE &&\n"
            + "            name_fn(LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM) != NULL) ? 0 : 1;\n"
            + "}\n"
        )
        src = self.work / "public_load_diag_abi_probe.c"
        obj = self.work / "public_load_diag_abi_probe.o"
        src.write_text(source, encoding="utf-8")
        for std in ("c99", "c11"):
            proc = self._compile(cc, std, "c", src, obj, public_inc)
            self.assertEqual(
                proc.returncode, 0,
                f"public load diag ABI probe ({std}) failed:\n{proc.stdout}\n{proc.stderr}",
            )
            self.assertTrue(obj.is_file())

        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cxx is not None:
            cxx_src = self.work / "public_load_diag_abi_probe.cpp"
            cxx_obj = self.work / "public_load_diag_abi_probe_cpp17.o"
            cxx_src.write_text(source, encoding="utf-8")
            proc = self._compile(cxx, "c++17", "c++", cxx_src, cxx_obj, public_inc)
            self.assertEqual(
                proc.returncode, 0,
                f"public load diag ABI probe (c++17) failed:\n{proc.stdout}\n{proc.stderr}",
            )

        # Version-script export map snapshot: all new public symbols must be global.
        new_symbols = (
            "litenpu_load_diag_init",
            "litenpu_load_diag_cause_name",
            "litenpu_model_load_buffer_ex",
            "litenpu_model_load_buffer_shared",
            "litenpu_model_get_load_diag",
            "litenpu_model_create_context_ex",
            "litenpu_run_parallel_group",
        )
        map_text = (_REPO_ROOT / "driver" / "liblitenpu.map").read_text(encoding="utf-8")
        for sym in new_symbols:
            self.assertRegex(map_text, rf"(?m)^\s*{re.escape(sym)};\s*$",
                             f"missing {sym} in driver/liblitenpu.map")
        public_text = (_REPO_ROOT / "driver" / "include" / "litenpu.h").read_text(encoding="utf-8")
        for sym in new_symbols:
            self.assertRegex(
                public_text,
                rf"LITENPU_API\s+[^;]*\b{re.escape(sym)}\s*\(",
                f"public litenpu.h missing LITENPU_API declaration for {sym}",
            )

        # Reject any accidental internal diagnostic type leak in the public header.
        self.assertNotIn("lp_load_diag_t", public_text)
        self.assertNotIn("litenpu_runtime_diag_t", public_text)

        # Built prod/mock static + shared libraries must export the new symbols.
        nm_bin = shutil.which("nm")
        if nm_bin is None or shutil.which("make") is None:
            self.skipTest("nm/make unavailable for library export snapshot")
        assert nm_bin is not None
        for mode in ("prod", "mock"):
            with self.subTest(mode=mode):
                out = self._ensure_driver_build(mode)
                self.assertIsNotNone(out)
                assert out is not None
                nm_a = subprocess.run(
                    [nm_bin, "-g", "--defined-only", str(out / "liblitenpu.a")],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_a.returncode, 0, nm_a.stderr)
                nm_so = subprocess.run(
                    [nm_bin, "-D", "--defined-only", str(out / "liblitenpu.so")],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_so.returncode, 0, nm_so.stderr)
                for sym in new_symbols:
                    self.assertIn(sym, nm_a.stdout, f"{sym} missing from {mode} liblitenpu.a")
                    self.assertRegex(
                        nm_so.stdout,
                        rf"\b{re.escape(sym)}(?:@@|@|\b)",
                        f"{sym} not exported from {mode} liblitenpu.so",
                    )

        # Public-only compile+link+run against the production static library.
        out = self._ensure_driver_build("prod")
        self.assertIsNotNone(out)
        assert out is not None
        link_src = self.work / "public_load_diag_link_probe.c"
        link_bin = self.work / "public_load_diag_link_probe"
        link_src.write_text(
            '#include <stdio.h>\n'
            '#include "litenpu.h"\n'
            "int main(void)\n"
            "{\n"
            "    litenpu_load_diag_t d;\n"
            "    litenpu_load_diag_init(&d);\n"
            "    if (d.code != LITENPU_OK || d.cause != LITENPU_LOAD_DIAG_CAUSE_NONE) return 1;\n"
            "    if (litenpu_load_diag_cause_name(LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM) == NULL) return 2;\n"
            "    printf(\"PASS PUBLIC_LOAD_DIAG_LINK\\n\");\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                *public_inc, str(link_src), str(out / "liblitenpu.a"),
                "-pthread", "-lm", "-o", str(link_bin),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            comp.returncode, 0,
            f"public load diag link probe failed:\n{comp.stdout}\n{comp.stderr}",
        )
        run = subprocess.run(
            [str(link_bin)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(run.returncode, 0, f"link probe run failed:\n{run.stdout}\n{run.stderr}")
        self.assertIn("PASS PUBLIC_LOAD_DIAG_LINK", run.stdout)

    # 11. Shared ABI/HAL/public/generated numeric macro parity + mutation negatives ---------------

    def test_11_software_abi_hal_numeric_macro_parity_c99_and_tamper(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        header_texts = {
            tag: (_REPO_ROOT / rel).read_text(encoding="utf-8")
            for tag, rel in _ABI_PARITY_HEADER_RELS.items()
        }
        errors = _abi_hal_macro_parity_errors(header_texts)
        self.assertEqual(errors, [], "\n".join(errors))

        # Common.HWFeature parity with every generated/capability/public/ABI mirror.
        tables = _abi_parity_expected_tables()
        feat_expected = {
            "CORE_BASE": 0x00,
            "POINTWISE": 0x01,
            "SPATIAL2D": 0x02,
            "TRANSFORMER": 0x04,
            "LOWBIT": 0x08,
            "CNN": 0x03,
            "SEQ_TF": 0x05,
            "VIT": 0x07,
            "FULL": 0x0F,
        }
        for name, expected in feat_expected.items():
            self.assertEqual(int(getattr(HWFeature, name)), expected)
            self.assertEqual(tables["abi"][f"LITENPU_FEAT_{name}"], expected)
            self.assertEqual(tables["public"][f"LITENPU_FEAT_{name}"], expected)
            self.assertEqual(tables["cap_gen"][f"LITENPU_FEAT_{name}"], expected)
        self.assertEqual(int(HWFeature.parse("CNN")), 0x03)
        self.assertEqual(int(HWFeature.parse("SEQ_TF")), 0x05)
        self.assertEqual(int(HWFeature.parse("VIT")), 0x07)
        self.assertEqual(int(HWFeature.parse("FULL")), 0x0F)
        self.assertEqual(HWFeature.format_expr(0x03), "CNN")
        self.assertEqual(HWFeature.format_expr(0x05), "SEQ_TF")
        self.assertEqual(HWFeature.format_expr(0x07), "VIT")
        self.assertEqual(HWFeature.format_expr(0x0F), "FULL")

        # Strict C99 compile of every header together + independent static assertions for all
        # expected shared macros (missing/changed macro fails compile).
        include_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{_REPO_ROOT / 'software' / 'include'}",
        ]
        all_expected: dict[str, int] = {}
        for tag in ("abi", "hal", "public", "cap_gen", "hw_regs", "plan_gen", "hwd_gen"):
            all_expected.update(tables[tag])
        lines = [
            "#include <stdint.h>",
            "#include <stddef.h>",
            '#include "litenpu.h"',
            '#include "litenpu_abi.h"',
            '#include "litenpu_hal.h"',
            '#include "litenpu_hw_regs.h"',
            '#include "litenpu_capability_gen.h"',
            '#include "litenpu_plan_contract_gen.h"',
            '#include "litenpu_hw_desc_contract_gen.h"',
            "#define LP_P9S3_SA(cond, name) typedef char p9s3_sa_##name[(cond) ? 1 : -1]",
        ]
        for idx, (name, value) in enumerate(sorted(all_expected.items())):
            lines.append(
                f"LP_P9S3_SA((int64_t)({name}) == (int64_t){value}, m_{idx});"
            )
        lines.extend([
            "LP_P9S3_SA(sizeof(litenpu_channel_epilogue_t) == LITENPU_CHANNEL_EPILOGUE_BYTES, epi_bytes);",
            "LP_P9S3_SA(LITENPU_HW_DESC_BYTES == LP_HWD_BYTES, hwd_bytes);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_BYTES == LP_HWD_BYTES, plan_hwd_bytes);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_W15_OFFSET == LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET, w15_off);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_OPCODE_SHIFT == LP_HWD_ADDR_SPACE_CFG_OPCODE_SHIFT, desc_shift);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT == LP_HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT, opspace_shift);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_OP_SET_BASE == LP_HWD_DESC_OPCODE_OP_SET_BASE, set_base);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_OP_NOP_FENCE == LP_HWD_DESC_OPCODE_OP_NOP_FENCE, nop_fence);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET == LP_HWD_FIELD_IN_BASE_OFFSET, r_in_base);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_RELOC32_WEIGHT_BASE_OFFSET == LP_HWD_FIELD_WEIGHT_BASE_OFFSET, r_w_base);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_RELOC32_EPI_BASE_OFFSET == LP_HWD_FIELD_EPI_BASE_OFFSET, r_epi_base);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET == LP_HWD_FIELD_OUT_BASE_OFFSET, r_out_base);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_RELOC32_IN2_BASE_OFFSET == LP_HWD_FIELD_IN2_BASE_OFFSET, r_in2_base);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_RELOC32_IN2_STRIDE_OFFSET == LP_HWD_FIELD_IN2_STRIDE_OFFSET, r_in2_stride);",
            "LP_P9S3_SA(LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET == LP_HWD_FIELD_IN_BASE_OFFSET, r_set_base);",
            "LP_P9S3_SA(LITENPU_WINDOW_GRP_KT_SHIFT(5) == (5u << LITENPU_WIN_GRP_KT_SHIFT_OFF), grp_shift);",
            "LP_P9S3_SA(LITENPU_WINDOW_GET_GRP_KT_SHIFT(LITENPU_WINDOW_GRP_KT_SHIFT(5)) == 5u, grp_get);",
            "LP_P9S3_SA(LITENPU_CMDQ_STATUS_DONE == LITENPU_CMDQ_STATUS_IDLE, cmdq_done_alias);",
            "LP_P9S3_SA(LITENPU_DESC_OP_SET_BASE == LP_HWD_DESC_OPCODE_OP_SET_BASE, c_set_base);",
            "LP_P9S3_SA(LITENPU_DESC_OP_NOP_FENCE == LP_HWD_DESC_OPCODE_OP_NOP_FENCE, c_nop_fence);",
            "LP_P9S3_SA(LITENPU_OP_SET_BASE == (uint8_t)LITENPU_DESC_OP_SET_BASE, c_op_set_base);",
            "LP_P9S3_SA(LITENPU_OP_NOP_FENCE == (uint8_t)LITENPU_DESC_OP_NOP_FENCE, c_op_nop_fence);",
            "LP_P9S3_SA(LITENPU_ONCHIP_PTR_OFF_MASK == 0x0FFFFFFFUL, ptr_off_mask);",
            "#if UINTPTR_MAX > 0xFFFFFFFFUL",
            "LP_P9S3_SA(LITENPU_ONCHIP_VIRT_BASE == (uintptr_t)0x4F4E434880000000ULL, onchip_base);",
            "LP_P9S3_SA(LITENPU_ONCHIP_VIRT_MASK == (uintptr_t)0xFFFFFFFFF0000000ULL, onchip_mask);",
            "#else",
            "LP_P9S3_SA(LITENPU_ONCHIP_VIRT_BASE == (uintptr_t)0xE0000000UL, onchip_base);",
            "LP_P9S3_SA(LITENPU_ONCHIP_VIRT_MASK == (uintptr_t)0xF0000000UL, onchip_mask);",
            "#endif",
            "int main(void)",
            "{",
            "    return (litenpu_is_onchip_ptr(litenpu_onchip_ptr_from_off(0x1234u)) != 0) ? 0 : 1;",
            "}",
        ])
        probe_src = self.work / "software_abi_macro_parity.c"
        probe_bin = self.work / "software_abi_macro_parity"
        probe_src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        comp = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
                *include_flags, str(probe_src), "-o", str(probe_bin),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            comp.returncode, 0,
            f"shared ABI/HAL macro parity probe compile failed:\n{comp.stdout}\n{comp.stderr}",
        )
        run = subprocess.run(
            [str(probe_bin)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(run.returncode, 0, f"macro parity probe run failed:\n{run.stdout}\n{run.stderr}")

        # Pure negative fixtures: altered value / missing macro / cross-header drift must fail.
        def mutate_sub(tag: str, pattern: str, repl: str) -> dict[str, str]:
            mutated = dict(header_texts)
            new_text, count = re.subn(pattern, repl, mutated[tag], count=1)
            self.assertEqual(count, 1, f"{tag}: mutation pattern not found: {pattern}")
            self.assertNotEqual(new_text, header_texts[tag])
            mutated[tag] = new_text
            return mutated

        self.assertNotEqual(
            _abi_hal_macro_parity_errors(mutate_sub(
                "hal", r"#define LITENPU_ERR_BAD_ABI\s+\(-4\)",
                "#define LITENPU_ERR_BAD_ABI           (-5)",
            )),
            [],
        )
        self.assertNotEqual(
            _abi_hal_macro_parity_errors(mutate_sub(
                "hal", r"#define LITENPU_STATUS_BUSY\s+\(1u << 0\)",
                "#define LITENPU_STATUS_BUSY          (1u << 1)",
            )),
            [],
        )
        self.assertNotEqual(
            _abi_hal_macro_parity_errors(mutate_sub(
                "public", r"#define LITENPU_MAX_CORES\s+8u",
                "#define LITENPU_MAX_CORES             9u",
            )),
            [],
        )
        self.assertNotEqual(
            _abi_hal_macro_parity_errors(mutate_sub(
                "cap_gen", r"#define LITENPU_FEAT_LOWBIT\s+\(1u << 3\)",
                "#define LITENPU_FEAT_LOWBIT (1u << 4)",
            )),
            [],
        )
        self.assertNotEqual(
            _abi_hal_macro_parity_errors(mutate_sub(
                "plan_gen", r"#define LP_HW_TILE_DESC_OPCODE_SHIFT\s+28u",
                "#define LP_HW_TILE_DESC_OPCODE_SHIFT 27u",
            )),
            [],
        )
        self.assertNotEqual(
            _abi_hal_macro_parity_errors(mutate_sub(
                "hwd_gen", r"#define LP_HWD_BYTES\s+64u",
                "#define LP_HWD_BYTES 63u",
            )),
            [],
        )
        # Deleting a required macro must also fail (not silently skipped).
        deleted = dict(header_texts)
        deleted["hal"] = re.sub(
            r"#define\s+LITENPU_ERR_PLAN_COUNT\s+\(-28\)\n?", "", deleted["hal"], count=1
        )
        self.assertNotEqual(deleted["hal"], header_texts["hal"])
        self.assertNotEqual(_abi_hal_macro_parity_errors(deleted), [])

    # 12. Public hardware info header/API ABI snapshot (C99/C++17/RV32 + exports) -----------------

    def test_12_public_hw_info_header_apis_and_legacy_struct_sizes(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        cxx = _find_tool("CXX", "g++", "c++", "clang++")
        if cc is None and cxx is None:
            self.skipTest("host C/C++ compiler unavailable")
        public_inc = [f"-I{get_driver_include_dir()}"]
        hw_offsets = {
            "abi_version": 0, "struct_size": 4, "info_flags": 8,
            "num_cores": 12, "hw_abi_version": 16, "drv_version": 20,
            "tile_m": 24, "tile_n": 28, "tile_k": 32, "simd_k": 36,
            "lanes_n": 40, "dma_bytes": 44, "feature_mask": 48,
            "feature_mask_any": 52, "dtype_mask": 56, "cmdq_fifo_depth": 60,
            "max_ring_order": 64, "mem_is_device_local": 68,
            "phys_addr_bits": 72, "hw_config_id": 76, "reserved0": 80,
            "sys_clk_hz": 88, "npu_clk_hz": 96, "vram_bytes": 104,
            "onchip_per_core_bytes": 112, "onchip_total_bytes": 120,
            "mem_total_bytes": 128, "reserved": 136,
        }
        hw_asserts = [
            "LITENPU_HW_INFO_ABI_VERSION == 1u",
            "LITENPU_HW_INFO_FLAG_CLOCKS_VALID == (1u << 0)",
            "LITENPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY == (1u << 1)",
            "LITENPU_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC == (1u << 2)",
            "LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID == (1u << 3)",
            "LITENPU_HW_INFO_FLAG_MASK == 0xFu",
            "sizeof(litenpu_hw_info_t) == 176u",
            "sizeof(litenpu_device_info_t) == 112u",
            "sizeof(litenpu_monitor_info_t) == 168u",
        ] + [
            f"offsetof(litenpu_hw_info_t, {field}) == {off}u"
            for field, off in sorted(hw_offsets.items())
        ]
        body = (
            "#include <stddef.h>\n"
            '#include "litenpu_hw_info.h"\n'
            '#include "litenpu.h"\n'
            '#include "litenpu_monitor.h"\n'
            + _portable_assert_macro()
            + "".join(f"P2_SA({cond}, hw_{i});\n" for i, cond in enumerate(hw_asserts))
            + "int litenpu_hw_info_header_probe(void)\n"
            + "{\n"
            + "    int (*get_hw_fn)(litenpu_device_t *, litenpu_hw_info_t *) =\n"
            + "        litenpu_get_hw_info;\n"
            + "    int (*mon_fn)(litenpu_monitor_t *, litenpu_hw_info_t *) =\n"
            + "        litenpu_monitor_get_hw_info;\n"
            + "    litenpu_hw_info_t hi;\n"
            + "    hi.abi_version = LITENPU_HW_INFO_ABI_VERSION;\n"
            + "    return (get_hw_fn != NULL && mon_fn != NULL &&\n"
            + "            hi.abi_version == 1u) ? 0 : 1;\n"
            + "}\n"
        )
        compilers = []
        if cc is not None:
            compilers.append((cc, "c99", "c", ".c"))
        if cxx is not None:
            compilers.append((cxx, "c++17", "c++", ".cpp"))
        for compiler, std, lang, ext in compilers:
            for via in ("hw_info", "litenpu", "monitor"):
                src = self.work / f"public_hw_info_{via}_{std.replace('+', 'p')}{ext}"
                obj = src.with_suffix(".o")
                if via == "monitor":
                    mon_asserts = [
                        cond for cond in hw_asserts
                        if not cond.startswith("sizeof(litenpu_device_info_t)")
                    ]
                    text = (
                        '#include <stddef.h>\n#include "litenpu_monitor.h"\n'
                        + _portable_assert_macro()
                        + "".join(f"P2_SA({cond}, mon_{i});\n" for i, cond in enumerate(mon_asserts))
                        + "int litenpu_hw_info_monitor_probe(void)\n"
                        + "{\n"
                        + "    int (*mon_fn)(litenpu_monitor_t *, litenpu_hw_info_t *) =\n"
                        + "        litenpu_monitor_get_hw_info;\n"
                        + "    return (mon_fn != NULL && sizeof(litenpu_hw_info_t) == 176u) ? 0 : 1;\n"
                        + "}\n"
                    )
                else:
                    include_lines = (
                        '#include "litenpu_hw_info.h"\n#include "litenpu.h"\n'
                        if via == "hw_info" else '#include "litenpu.h"\n'
                    )
                    text = body.replace(
                        '#include "litenpu_hw_info.h"\n#include "litenpu.h"\n#include "litenpu_monitor.h"\n',
                        include_lines,
                    )
                src.write_text(text, encoding="utf-8")
                proc = self._compile(compiler, std, lang, src, obj, public_inc)
                self.assertEqual(
                    proc.returncode, 0,
                    f"hw_info header probe ({std}/{via}) failed:\n{proc.stdout}\n{proc.stderr}",
                )

        # Public export map + declarations.
        map_text = (_REPO_ROOT / "driver" / "liblitenpu.map").read_text(encoding="utf-8")
        public_text = (_REPO_ROOT / "driver" / "include" / "litenpu.h").read_text(encoding="utf-8")
        monitor_text = (_REPO_ROOT / "driver" / "include" / "litenpu_monitor.h").read_text(
            encoding="utf-8"
        )
        self.assertIn('#include "litenpu_hw_info.h"', public_text)
        self.assertIn('#include "litenpu_hw_info.h"', monitor_text)
        for sym in ("litenpu_get_hw_info", "litenpu_monitor_get_hw_info"):
            self.assertRegex(map_text, rf"(?m)^\s*{re.escape(sym)};\s*$")
        self.assertRegex(public_text, r"LITENPU_API\s+int\s+litenpu_get_hw_info\s*\(")
        self.assertRegex(
            monitor_text,
            r"LITENPU_API\s+int\s+litenpu_monitor_get_hw_info\s*\(",
        )

        # RV32 ILP32 compile check with freestanding headers.
        rv_cc = shutil.which("riscv64-unknown-elf-gcc")
        if rv_cc is None:
            self.fail("riscv64-unknown-elf-gcc is required for RV32 hw_info check (no silent skip)")
        rv_inc = self.work / "rv32_hw_info_inc"
        rv_inc.mkdir(parents=True, exist_ok=True)
        (rv_inc / "stdint.h").write_text(
            "#ifndef _RV32_STDINT_H\n#define _RV32_STDINT_H\n"
            "typedef __INT8_TYPE__ int8_t; typedef __UINT8_TYPE__ uint8_t;\n"
            "typedef __INT16_TYPE__ int16_t; typedef __UINT16_TYPE__ uint16_t;\n"
            "typedef __INT32_TYPE__ int32_t; typedef __UINT32_TYPE__ uint32_t;\n"
            "typedef __INT64_TYPE__ int64_t; typedef __UINT64_TYPE__ uint64_t;\n"
            "#endif\n",
            encoding="utf-8",
        )
        (rv_inc / "stddef.h").write_text(
            "#ifndef _RV32_STDDEF_H\n#define _RV32_STDDEF_H\n"
            "typedef __SIZE_TYPE__ size_t;\n"
            "#define NULL ((void *)0)\n"
            "#define offsetof(t, m) __builtin_offsetof(t, m)\n"
            "#endif\n",
            encoding="utf-8",
        )
        (rv_inc / "stdbool.h").write_text(
            "#ifndef _RV32_STDBOOL_H\n#define _RV32_STDBOOL_H\n"
            "#define bool _Bool\n#define true 1\n#define false 0\n"
            "#endif\n",
            encoding="utf-8",
        )
        rv_src = self.work / "public_hw_info_rv32.c"
        rv_obj = self.work / "public_hw_info_rv32.o"
        rv_src.write_text(
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            '#include "litenpu_hw_info.h"\n'
            '#include "litenpu.h"\n'
            + _portable_assert_macro()
            + f"P2_SA(sizeof(litenpu_hw_info_t) == 176u, rv_size);\n"
            + f"P2_SA(offsetof(litenpu_hw_info_t, sys_clk_hz) == 88u, rv_sys);\n"
            + f"P2_SA(offsetof(litenpu_hw_info_t, npu_clk_hz) == 96u, rv_npu);\n"
            + f"P2_SA(offsetof(litenpu_hw_info_t, onchip_per_core_bytes) == 112u, rv_oc);\n"
            + "int litenpu_hw_info_rv32_probe(void) { return 0; }\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                rv_cc, "-march=rv32im", "-mabi=ilp32", "-ffreestanding",
                "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                f"-I{rv_inc}", f"-I{get_driver_include_dir()}",
                "-c", str(rv_src), "-o", str(rv_obj),
            ],
            cwd=str(_REPO_ROOT), env=self.env, capture_output=True, text=True,
            timeout=60, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"RV32 hw_info header compile failed:\n{proc.stdout}\n{proc.stderr}",
        )

    # 13. Public LITENPU_1.1 BO API exports (`nm -D`), map parity & runtime semantics -------------

    def test_13_public_bo_v1_1_abi_exports_and_runtime_semantics(self) -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        nm_bin = shutil.which("nm")
        if cc is None or nm_bin is None or shutil.which("make") is None:
            self.skipTest("host C compiler / make / nm unavailable")
        assert cc is not None
        assert nm_bin is not None

        # 1. Exact version-script map snapshot: 65 symbols in LITENPU_1.0, 6 in LITENPU_1.1.
        map_text = (_REPO_ROOT / "driver" / "liblitenpu.map").read_text(encoding="utf-8")
        m_v10 = re.search(
            r"LITENPU_1\.0\s*\{\s*global:(.*?)local:", map_text, flags=re.S
        )
        m_v11 = re.search(
            r"LITENPU_1\.1\s*\{\s*global:(.*?)\}\s*LITENPU_1\.0\s*;", map_text, flags=re.S
        )
        self.assertIsNotNone(m_v10, "LITENPU_1.0 block missing in driver/liblitenpu.map")
        self.assertIsNotNone(m_v11, "LITENPU_1.1 block missing in driver/liblitenpu.map")
        assert m_v10 is not None and m_v11 is not None
        map_v10_syms = sorted(re.findall(r"\b(litenpu_[A-Za-z0-9_]+)\s*;", m_v10.group(1)))
        map_v11_syms = sorted(re.findall(r"\b(litenpu_[A-Za-z0-9_]+)\s*;", m_v11.group(1)))
        expected_v11_syms = sorted([
            "litenpu_bo_alloc_ex",
            "litenpu_bo_subview",
            "litenpu_bo_write",
            "litenpu_bo_read",
            "litenpu_bo_alloc_caps",
            "litenpu_bo_import_userptr",
        ])
        self.assertEqual(len(map_v10_syms), 65, f"LITENPU_1.0 map count changed: {map_v10_syms}")
        self.assertEqual(map_v11_syms, expected_v11_syms)
        self.assertEqual(set(map_v10_syms) & set(map_v11_syms), set())

        # 2. Dynamic symbol export verification via `nm -D --defined-only` on fresh liblitenpu.so.
        for mode in ("prod", "mock"):
            with self.subTest(nm_mode=mode):
                out = self._ensure_driver_build(mode)
                self.assertIsNotNone(out)
                assert out is not None
                nm_so = subprocess.run(
                    [nm_bin, "-D", "--defined-only", str(out / "liblitenpu.so")],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(nm_so.returncode, 0, nm_so.stderr)
                so_v10: list[str] = []
                so_v11: list[str] = []
                for line in nm_so.stdout.splitlines():
                    parts = line.split()
                    if len(parts) < 3 or parts[1] != "T":
                        continue
                    sym = parts[2]
                    if sym.endswith("@@LITENPU_1.0"):
                        so_v10.append(sym[:-len("@@LITENPU_1.0")])
                    elif sym.endswith("@@LITENPU_1.1"):
                        so_v11.append(sym[:-len("@@LITENPU_1.1")])
                self.assertEqual(sorted(so_v10), map_v10_syms,
                                 f"{mode} liblitenpu.so @@LITENPU_1.0 mismatch")
                self.assertEqual(sorted(so_v11), expected_v11_syms,
                                 f"{mode} liblitenpu.so @@LITENPU_1.1 mismatch")

        # 3. Public-only C99/C++17 function signature & layout probe + shared-lib runtime tests.
        public_inc = [f"-I{get_driver_include_dir()}"]
        out_mock = self._ensure_driver_build("mock")
        self.assertIsNotNone(out_mock)
        assert out_mock is not None
        pub_probe_src = self.work / "bo_v1_1_public_runtime_probe.c"
        pub_probe_bin = self.work / "bo_v1_1_public_runtime_probe"
        pub_probe_src.write_text(
            r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "litenpu.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); return 1; } \
} while (0)

static int verify_public_signatures(void)
{
    int (*fn_alloc_ex)(litenpu_device_t *, litenpu_bo_usage_t, uint64_t, uint64_t,
                       uint32_t, litenpu_bo_t **) = litenpu_bo_alloc_ex;
    int (*fn_subview)(litenpu_device_t *, litenpu_bo_t *, uint64_t, uint64_t,
                      litenpu_bo_t **) = litenpu_bo_subview;
    int (*fn_write)(litenpu_device_t *, litenpu_bo_t *, uint64_t, const void *,
                    uint64_t) = litenpu_bo_write;
    int (*fn_read)(litenpu_device_t *, litenpu_bo_t *, uint64_t, void *,
                   uint64_t) = litenpu_bo_read;
    int (*fn_caps)(litenpu_device_t *, litenpu_bo_alloc_caps_t *) = litenpu_bo_alloc_caps;
    int (*fn_uptr)(litenpu_device_t *, litenpu_bo_usage_t, void *, uint64_t,
                   uint32_t, litenpu_bo_t **) = litenpu_bo_import_userptr;
    CHECK(fn_alloc_ex != NULL && fn_subview != NULL && fn_write != NULL &&
          fn_read != NULL && fn_caps != NULL && fn_uptr != NULL, "fn ptrs");
    return 0;
}

static int test_mock_device_local(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_bo_alloc_caps_t caps;
    litenpu_bo_t *bo_dev = NULL;
    litenpu_bo_t *sub_dev = NULL;
    litenpu_bo_t *bo_hv = NULL;
    litenpu_bo_t *sub_hv = NULL;
    litenpu_bo_t *bo_bad = NULL;
    uint8_t src[512];
    uint8_t dst[512];
    uint8_t aligned_buf[256] __attribute__((aligned(64)));
    size_t i;

    CHECK(litenpu_open("mock://?mem_local=1", NULL, &dev) == LITENPU_OK && dev != NULL,
          "open mock mem_local=1");

    /* alloc_caps validation & values */
    CHECK(litenpu_bo_alloc_caps(NULL, &caps) == LITENPU_ERR_NULL_PTR, "caps null dev");
    CHECK(litenpu_bo_alloc_caps(dev, NULL) == LITENPU_ERR_NULL_PTR, "caps null out");
    memset(&caps, 0xA5, sizeof(caps));
    CHECK(litenpu_bo_alloc_caps(dev, &caps) == LITENPU_OK, "caps ok");
    CHECK(caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION, "caps abi");
    CHECK(caps.struct_size == sizeof(litenpu_bo_alloc_caps_t), "caps size");
    CHECK((caps.caps & (LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_DEVICE_ONLY |
                        LITENPU_BO_CAP_SUBVIEW | LITENPU_BO_CAP_BO_RW)) ==
          (LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_DEVICE_ONLY |
           LITENPU_BO_CAP_SUBVIEW | LITENPU_BO_CAP_BO_RW), "caps bits local=1");
    CHECK((caps.caps & LITENPU_BO_CAP_IMPORT_USERPTR) == 0u, "no userptr on local=1");
    CHECK(caps.supported_alloc_flags == LITENPU_BO_FLAG_DEVICE_ONLY, "alloc flags");
    CHECK(caps.supported_import_flags == 0u, "import flags local=1");
    CHECK(caps.mem_is_device_local == 1u, "mem_is_device_local=1");
    CHECK(caps.reserved[0] == 0ULL && caps.reserved[1] == 0ULL && caps.reserved[2] == 0ULL,
          "caps reserved zero");

    /* Unknown / mixed alloc_ex flags rejected */
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 256u, 64u, 1u, &bo_bad) ==
          LITENPU_ERR_INVALID_ARG && bo_bad == NULL, "unknown flag bit0");
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 256u, 64u,
                              LITENPU_BO_FLAG_DEVICE_ONLY | 1u, &bo_bad) ==
          LITENPU_ERR_INVALID_ARG && bo_bad == NULL, "mixed flags");
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 256u, 64u,
                              LITENPU_BO_IMPORT_FLAG_WRITE, &bo_bad) ==
          LITENPU_ERR_INVALID_ARG && bo_bad == NULL, "import flag in alloc_ex");
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 0u, 64u, 0u, &bo_bad) ==
          LITENPU_ERR_INVALID_ARG, "zero size");
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 256u, 48u, 0u, &bo_bad) ==
          LITENPU_ERR_ALIGNMENT, "non-pow2 align");

    /* DEVICE_ONLY BO allocation, NULL host_ptr, sync UNSUPPORTED_OP, subview & rw roundtrip */
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_SCRATCH, 512u, 64u,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &bo_dev) == LITENPU_OK &&
          bo_dev != NULL, "alloc device_only");
    CHECK(litenpu_bo_host_ptr(bo_dev) == NULL, "device_only host_ptr NULL");
    CHECK(litenpu_bo_size(bo_dev) == 512u, "device_only size");
    CHECK(litenpu_bo_sync(dev, bo_dev, LITENPU_SYNC_TO_DEV) == LITENPU_ERR_UNSUPPORTED_OP,
          "device_only sync TO_DEV unsupported");
    CHECK(litenpu_bo_sync(dev, bo_dev, LITENPU_SYNC_FROM_DEV) == LITENPU_ERR_UNSUPPORTED_OP,
          "device_only sync FROM_DEV unsupported");
    CHECK(litenpu_bo_sync_range(dev, bo_dev, 0u, 0u, LITENPU_SYNC_TO_DEV) ==
          LITENPU_ERR_UNSUPPORTED_OP, "device_only sync_range zero-len unsupported");

    for (i = 0u; i < sizeof(src); ++i) {
        src[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    }
    /* Negative write/read checks */
    CHECK(litenpu_bo_write(NULL, bo_dev, 0u, src, 64u) == LITENPU_ERR_NULL_PTR, "w null dev");
    CHECK(litenpu_bo_write(dev, NULL, 0u, src, 64u) == LITENPU_ERR_NULL_PTR, "w null bo");
    CHECK(litenpu_bo_write(dev, bo_dev, 0u, NULL, 64u) == LITENPU_ERR_NULL_PTR, "w null src");
    CHECK(litenpu_bo_write(dev, bo_dev, 0u, src, 0u) == LITENPU_ERR_INVALID_ARG, "w size 0");
    CHECK(litenpu_bo_write(dev, bo_dev, 512u, src, 1u) == LITENPU_ERR_BOUNDS, "w oob off");
    CHECK(litenpu_bo_write(dev, bo_dev, 500u, src, 16u) == LITENPU_ERR_BOUNDS, "w oob span");
    CHECK(litenpu_bo_write(dev, bo_dev, (~(uint64_t)0ULL) - 3ULL, src, 8u) ==
          LITENPU_ERR_BOUNDS, "w u64 overflow");
    CHECK(litenpu_bo_read(dev, bo_dev, 0u, NULL, 64u) == LITENPU_ERR_NULL_PTR, "r null dst");
    CHECK(litenpu_bo_read(dev, bo_dev, 0u, dst, 0u) == LITENPU_ERR_INVALID_ARG, "r size 0");
    CHECK(litenpu_bo_read(dev, bo_dev, (~(uint64_t)0ULL) - 3ULL, dst, 8u) ==
          LITENPU_ERR_BOUNDS, "r u64 overflow");

    /* Full + partial unaligned roundtrip on DEVICE_ONLY */
    CHECK(litenpu_bo_write(dev, bo_dev, 0u, src, 512u) == LITENPU_OK, "dev write full");
    memset(dst, 0, sizeof(dst));
    CHECK(litenpu_bo_read(dev, bo_dev, 7u, dst, 37u) == LITENPU_OK, "dev read partial");
    CHECK(memcmp(dst, src + 7u, 37u) == 0, "dev read partial match");

    /* Subview of DEVICE_ONLY BO + free BUSY + subview offset folding */
    CHECK(litenpu_bo_subview(dev, bo_dev, 32u, 64u, &sub_dev) == LITENPU_ERR_ALIGNMENT,
          "subview bad align");
    CHECK(litenpu_bo_subview(dev, bo_dev, 64u, 0u, &sub_dev) == LITENPU_ERR_INVALID_ARG,
          "subview zero size");
    CHECK(litenpu_bo_subview(dev, bo_dev, 448u, 128u, &sub_dev) == LITENPU_ERR_BOUNDS,
          "subview oob");
    CHECK(litenpu_bo_subview(dev, bo_dev, 128u, 192u, &sub_dev) == LITENPU_OK &&
          sub_dev != NULL, "subview device_only ok");
    CHECK(litenpu_bo_host_ptr(sub_dev) == NULL, "subview device_only host_ptr NULL");
    CHECK(litenpu_bo_size(sub_dev) == 192u, "subview size");
    CHECK(litenpu_bo_sync(dev, sub_dev, LITENPU_SYNC_FROM_DEV) == LITENPU_ERR_UNSUPPORTED_OP,
          "subview device_only sync unsupported");
    CHECK(litenpu_bo_free(dev, bo_dev) == LITENPU_ERR_BUSY, "root free BUSY while subview live");

    for (i = 0u; i < 41u; ++i) {
        src[i] = (uint8_t)(0xC0u ^ (uint8_t)i);
    }
    CHECK(litenpu_bo_write(dev, sub_dev, 11u, src, 41u) == LITENPU_OK, "subview dev write");
    memset(dst, 0, sizeof(dst));
    CHECK(litenpu_bo_read(dev, bo_dev, 128u + 11u, dst, 41u) == LITENPU_OK, "root read subview");
    CHECK(memcmp(dst, src, 41u) == 0, "subview dev offset folding match");
    CHECK(litenpu_bo_read(dev, sub_dev, 180u, dst, 16u) == LITENPU_ERR_BOUNDS,
          "subview read oob");

    CHECK(litenpu_bo_free(dev, sub_dev) == LITENPU_OK, "free sub_dev");
    CHECK(litenpu_bo_free(dev, bo_dev) == LITENPU_OK, "free bo_dev");

    /* HOST_VISIBLE BO roundtrip + subview on discrete VRAM (mem_local=1) */
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, 384u, 0u, 0u, &bo_hv) == LITENPU_OK &&
          bo_hv != NULL && litenpu_bo_host_ptr(bo_hv) != NULL, "alloc hv");
    CHECK(litenpu_bo_subview(dev, bo_hv, 64u, 128u, &sub_hv) == LITENPU_OK &&
          sub_hv != NULL && litenpu_bo_host_ptr(sub_hv) ==
          ((uint8_t *)litenpu_bo_host_ptr(bo_hv) + 64u), "subview hv");
    CHECK(litenpu_bo_write(dev, sub_hv, 5u, src, 33u) == LITENPU_OK, "hv subview write");
    memset(dst, 0, sizeof(dst));
    CHECK(litenpu_bo_read(dev, bo_hv, 64u + 5u, dst, 33u) == LITENPU_OK, "hv root read");
    CHECK(memcmp(dst, src, 33u) == 0, "hv subview roundtrip match");
    CHECK(litenpu_bo_free(dev, bo_hv) == LITENPU_ERR_BUSY, "hv root free BUSY");
    CHECK(litenpu_bo_free(dev, sub_hv) == LITENPU_OK, "hv sub free");
    CHECK(litenpu_bo_free(dev, bo_hv) == LITENPU_OK, "hv root free");

    /* USERPTR rejected on discrete VRAM (mem_local=1) */
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, aligned_buf, 128u, 0u, &bo_bad) ==
          LITENPU_ERR_UNSUPPORTED_OP && bo_bad == NULL, "userptr rejected on local=1");

    litenpu_close(dev);
    return 0;
}

static int test_mock_shared_userptr(void)
{
    litenpu_device_t *dev = NULL;
    litenpu_bo_alloc_caps_t caps;
    litenpu_bo_t *bo_ro = NULL;
    litenpu_bo_t *bo_rw = NULL;
    litenpu_bo_t *sub_rw = NULL;
    litenpu_bo_t *bo_bad = NULL;
    uint8_t user_buf[256] __attribute__((aligned(64)));
    uint8_t check_buf[256];
    size_t i;

    CHECK(litenpu_open("mock://?mem_local=0", NULL, &dev) == LITENPU_OK && dev != NULL,
          "open mock mem_local=0");
    CHECK(litenpu_bo_alloc_caps(dev, &caps) == LITENPU_OK, "caps local=0");
    CHECK((caps.caps & LITENPU_BO_CAP_IMPORT_USERPTR) != 0u, "userptr cap local=0");
    CHECK(caps.supported_import_flags == LITENPU_BO_IMPORT_FLAG_WRITE, "import flags local=0");
    CHECK(caps.userptr_align_bytes == 64u, "userptr align");
    CHECK(caps.mem_is_device_local == 0u, "mem_is_device_local=0");

    /* Negative import_userptr args */
    CHECK(litenpu_bo_import_userptr(NULL, LITENPU_BO_INPUT, user_buf, 128u, 0u, &bo_bad) ==
          LITENPU_ERR_NULL_PTR, "uptr null dev");
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, NULL, 128u, 0u, &bo_bad) ==
          LITENPU_ERR_NULL_PTR, "uptr null ptr");
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, user_buf, 128u, 0u, NULL) ==
          LITENPU_ERR_NULL_PTR, "uptr null out");
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, user_buf, 0u, 0u, &bo_bad) ==
          LITENPU_ERR_INVALID_ARG, "uptr size 0");
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, user_buf + 8u, 128u, 0u, &bo_bad) ==
          LITENPU_ERR_ALIGNMENT, "uptr bad align");
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, user_buf, 128u, 1u, &bo_bad) ==
          LITENPU_ERR_INVALID_ARG, "uptr bad flag bit0");
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, user_buf, 128u,
                                    LITENPU_BO_FLAG_DEVICE_ONLY, &bo_bad) ==
          LITENPU_ERR_INVALID_ARG, "uptr alloc flag rejected");

    /* Read-only USERPTR import */
    for (i = 0u; i < sizeof(user_buf); ++i) {
        user_buf[i] = (uint8_t)(i ^ 0x5Au);
    }
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, user_buf, 256u, 0u, &bo_ro) ==
          LITENPU_OK && bo_ro != NULL, "uptr ro import");
    CHECK(litenpu_bo_host_ptr(bo_ro) == user_buf, "uptr ro host_ptr");
    CHECK(litenpu_bo_size(bo_ro) == 256u, "uptr ro size");
    memset(check_buf, 0, sizeof(check_buf));
    CHECK(litenpu_bo_read(dev, bo_ro, 13u, check_buf, 40u) == LITENPU_OK, "uptr ro read");
    CHECK(memcmp(check_buf, user_buf + 13u, 40u) == 0, "uptr ro read match");
    CHECK(litenpu_bo_write(dev, bo_ro, 0u, check_buf, 16u) == LITENPU_ERR_UNSUPPORTED_OP,
          "uptr ro write rejected");
    CHECK(litenpu_bo_free(dev, bo_ro) == LITENPU_OK, "uptr ro free");

    /* Read-write USERPTR import + subview + free BUSY */
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_OUTPUT, user_buf, 256u,
                                    LITENPU_BO_IMPORT_FLAG_WRITE, &bo_rw) ==
          LITENPU_OK && bo_rw != NULL, "uptr rw import");
    CHECK(litenpu_bo_subview(dev, bo_rw, 64u, 128u, &sub_rw) == LITENPU_OK &&
          sub_rw != NULL, "uptr rw subview");
    CHECK(litenpu_bo_free(dev, bo_rw) == LITENPU_ERR_BUSY, "uptr rw root BUSY");
    for (i = 0u; i < 24u; ++i) {
        check_buf[i] = (uint8_t)(0xA0u + i);
    }
    CHECK(litenpu_bo_write(dev, sub_rw, 3u, check_buf, 24u) == LITENPU_OK, "uptr rw sub write");
    CHECK(memcmp(user_buf + 64u + 3u, check_buf, 24u) == 0, "uptr rw zero-copy match");
    CHECK(litenpu_bo_free(dev, sub_rw) == LITENPU_OK, "uptr rw sub free");
    CHECK(litenpu_bo_free(dev, bo_rw) == LITENPU_OK, "uptr rw root free");

    litenpu_close(dev);
    return 0;
}

int main(void)
{
    if (verify_public_signatures() != 0) return 1;
    if (test_mock_device_local() != 0) return 2;
    if (test_mock_shared_userptr() != 0) return 3;
    printf("PASS BO_V1_1_PUBLIC_RUNTIME\n");
    return 0;
}
''',
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                *public_inc, str(pub_probe_src),
                f"-L{out_mock}", f"-Wl,-rpath,{out_mock}", "-llitenpu",
                "-pthread", "-lm", "-o", str(pub_probe_bin),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            comp.returncode, 0,
            f"BO v1.1 public shared-lib probe compile failed:\n{comp.stdout}\n{comp.stderr}",
        )
        run = subprocess.run(
            [str(pub_probe_bin)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            run.returncode, 0,
            f"BO v1.1 public shared-lib probe failed:\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("PASS BO_V1_1_PUBLIC_RUNTIME", run.stdout)

        # 4. Internal legacy-fallback & custom mem_ext dispatch/teardown/getter probe.
        int_probe_src = self.work / "bo_v1_1_internal_dispatch_probe.c"
        int_probe_bin = self.work / "bo_v1_1_internal_dispatch_probe"
        int_probe_src.write_text(
            r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "litenpu_internal.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); return 1; } \
} while (0)

typedef struct {
    uint32_t alloc64_calls;
    uint32_t free64_calls;
    uint32_t sync64_calls;
    uint32_t alloc_ex_calls;
    uint32_t free_ex_calls;
    uint32_t write_calls;
    uint32_t read_calls;
    litenpu_mem_kind_t last_free_ex_kind;
    void *last_free_ex_handle;
    litenpu_dev_addr_t last_free64_dev_addr;
    int bad_caps_mode;
    int bad_devonly_host_ptr;
    uint8_t dev_store[1024];
    uint8_t host_store[1024];
} fake_bctx_t;

static uint32_t fake_num_cores(void *bctx) { (void)bctx; return 1u; }
static int fake_topo(void *bctx, uint32_t core_id, litenpu_core_caps_t *out)
{
    (void)bctx;
    memset(out, 0, sizeof(*out));
    out->core_id = core_id;
    out->abi_version = (uint8_t)LITENPU_HW_ABI_VERSION;
    out->simd_k = 8u; out->lanes_n = 8u; out->dma_bytes = 16u;
    out->tile_m = 16u; out->tile_n = 16u; out->tile_k = 16u;
    out->num_engines = 1u;
    out->feature_mask = LITENPU_FEAT_FULL;
    out->dtype_mask = 0xFFu;
    out->mem_is_device_local = 1u;
    out->phys_addr_bits = 48u;
    out->cmdq_fifo_depth = 32u;
    out->max_ring_order = 10u;
    out->onchip_kb = 64u;
    out->onchip_bytes = 65536ULL;
    out->vram_bytes = 16ULL * 1024ULL * 1024ULL;
    return LITENPU_OK;
}
static uint32_t fake_reg_r(void *bctx, uint32_t c, uint32_t off)
{
    (void)bctx; (void)c;
    if (off == LITENPU_REG_CMDQ_STATUS) return LITENPU_CMDQ_STATUS_IDLE;
    return 0u;
}
static void fake_reg_w(void *bctx, uint32_t c, uint32_t off, uint32_t val)
{ (void)bctx; (void)c; (void)off; (void)val; }
static int fake_alloc64(void *bctx, uint64_t sz, uint64_t align,
                        litenpu_dev_addr_t *da, void **hp)
{
    fake_bctx_t *f = (fake_bctx_t *)bctx;
    (void)align;
    f->alloc64_calls++;
    *da = 0x100000ULL + (uint64_t)f->alloc64_calls * 0x10000ULL;
    *hp = calloc(1u, (size_t)sz);
    return (*hp != NULL) ? LITENPU_OK : LITENPU_ERR_NO_MEM;
}
static void fake_free64(void *bctx, litenpu_dev_addr_t da, void *hp, uint64_t sz)
{
    fake_bctx_t *f = (fake_bctx_t *)bctx;
    (void)sz;
    f->free64_calls++;
    f->last_free64_dev_addr = da;
    free(hp);
}
static int fake_sync64(void *bctx, litenpu_dev_addr_t da, void *hp, uint64_t sz, uint32_t dir)
{
    fake_bctx_t *f = (fake_bctx_t *)bctx;
    (void)da; (void)hp; (void)sz; (void)dir;
    f->sync64_calls++;
    return LITENPU_OK;
}
static uint64_t fake_now_us(void *bctx) { (void)bctx; return 1000ULL; }

static int fake_ext_caps(void *bctx, litenpu_bo_alloc_caps_t *out)
{
    fake_bctx_t *f = (fake_bctx_t *)bctx;
    litenpu_bo_alloc_caps_init_legacy(out, 1u, 16ULL * 1024ULL * 1024ULL);
    out->caps |= LITENPU_BO_CAP_DEVICE_ONLY | LITENPU_BO_CAP_BO_RW;
    out->supported_alloc_flags = LITENPU_BO_FLAG_DEVICE_ONLY;
    if (f->bad_caps_mode == 1) out->abi_version = 99u;
    if (f->bad_caps_mode == 2) out->struct_size = 32u;
    return LITENPU_OK;
}
static int fake_ext_alloc(void *bctx, uint64_t sz, uint64_t align, uint32_t usage,
                          uint32_t flags, litenpu_mem_kind_t *kind_out,
                          litenpu_dev_addr_t *da, void **hp, void **hdl)
{
    fake_bctx_t *f = (fake_bctx_t *)bctx;
    (void)align; (void)usage;
    f->alloc_ex_calls++;
    if ((flags & LITENPU_BO_FLAG_DEVICE_ONLY) != 0u) {
        *kind_out = LITENPU_MEM_KIND_DEVICE_ONLY;
        *da = 0x200000ULL;
        *hp = f->bad_devonly_host_ptr ? (void *)f->host_store : NULL;
        *hdl = (void *)(uintptr_t)(0x100u + f->alloc_ex_calls);
        return LITENPU_OK;
    }
    *kind_out = LITENPU_MEM_KIND_HOST_VISIBLE;
    *da = 0x300000ULL + (uint64_t)f->alloc_ex_calls * 0x10000ULL;
    *hp = calloc(1u, (size_t)sz);
    *hdl = *hp;
    return (*hp != NULL) ? LITENPU_OK : LITENPU_ERR_NO_MEM;
}
static void fake_ext_free(void *bctx, void *hdl, litenpu_mem_kind_t kind)
{
    fake_bctx_t *f = (fake_bctx_t *)bctx;
    f->free_ex_calls++;
    f->last_free_ex_kind = kind;
    f->last_free_ex_handle = hdl;
    if (kind == LITENPU_MEM_KIND_HOST_VISIBLE && hdl != NULL) {
        free(hdl);
    }
}
static int fake_ext_write(void *bctx, void *hdl, uint64_t off, const void *src, uint64_t sz)
{
    fake_bctx_t *f = (fake_bctx_t *)bctx;
    (void)hdl;
    f->write_calls++;
    if (off + sz > sizeof(f->dev_store)) return LITENPU_ERR_BOUNDS;
    memcpy(f->dev_store + off, src, (size_t)sz);
    return LITENPU_OK;
}
static int fake_ext_read(void *bctx, void *hdl, uint64_t off, void *dst, uint64_t sz)
{
    fake_bctx_t *f = (fake_bctx_t *)bctx;
    (void)hdl;
    f->read_calls++;
    if (off + sz > sizeof(f->dev_store)) return LITENPU_ERR_BOUNDS;
    memcpy(dst, f->dev_store + off, (size_t)sz);
    return LITENPU_OK;
}

int main(void)
{
    static const litenpu_backend_ops_t legacy_ops = {
        "fake_legacy", NULL, NULL, fake_num_cores, fake_topo,
        fake_reg_r, fake_reg_w, fake_alloc64, fake_free64,
        fake_sync64, NULL, fake_now_us
    };
    static const litenpu_backend_ops_t ext_ops = {
        "fake_ext", NULL, NULL, fake_num_cores, fake_topo,
        fake_reg_r, fake_reg_w, fake_alloc64, fake_free64,
        fake_sync64, NULL, fake_now_us
    };
    static const litenpu_backend_mem_ext_ops_t fake_mem_ext = {
        LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
        LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
        LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_DEVICE_ONLY |
            LITENPU_BO_CAP_SUBVIEW | LITENPU_BO_CAP_BO_RW,
        0u,
        fake_ext_caps, fake_ext_alloc, fake_ext_free,
        fake_ext_write, fake_ext_read, NULL, NULL, NULL
    };
    fake_bctx_t fb;
    litenpu_device_t *dev = NULL;
    litenpu_bo_alloc_caps_t caps;
    litenpu_bo_t *bo = NULL, *sub = NULL, *oc = NULL, *imp_ext = NULL, *bad = NULL;
    uint8_t aligned_user_buf[256] __attribute__((aligned(64)));
    uint8_t pat[64], out[64];
    uint32_t a_before, f_before;
    size_t i;

    memset(aligned_user_buf, 0, sizeof(aligned_user_buf));
    for (i = 0u; i < sizeof(pat); ++i) pat[i] = (uint8_t)(0x33u + i);

    /* Part 1: Legacy backend without mem_ext */
    memset(&fb, 0, sizeof(fb));
    CHECK(litenpu_open_with_backend(&legacy_ops, &fb, false, NULL, &dev) == LITENPU_OK,
          "open legacy backend");
    CHECK(litenpu_bo_alloc_caps(dev, &caps) == LITENPU_OK, "legacy alloc_caps");
    CHECK(caps.caps == (LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_SUBVIEW),
          "legacy caps bits");
    CHECK(caps.supported_alloc_flags == 0u && caps.supported_import_flags == 0u,
          "legacy flags zero");

    a_before = fb.alloc64_calls;
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 256u, 64u,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &bad) == LITENPU_ERR_UNSUPPORTED_OP,
          "legacy device_only unsupported");
    CHECK(fb.alloc64_calls == a_before && bad == NULL, "no fallback to host_visible");
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, aligned_user_buf + 8u, 128u, 0u,
                                    &bad) == LITENPU_ERR_ALIGNMENT,
          "legacy import_userptr unaligned rejected");
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, aligned_user_buf, 128u, 0u,
                                    &bad) == LITENPU_ERR_UNSUPPORTED_OP,
          "legacy import_userptr unsupported");

    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 256u, 64u, 0u, &bo) == LITENPU_OK &&
          bo != NULL, "legacy alloc_ex flags=0");
    CHECK(litenpu_bo_memory_kind(bo) == LITENPU_MEM_KIND_HOST_VISIBLE, "legacy kind");
    CHECK(litenpu_bo_alloc_flags(bo) == 0u, "legacy alloc_flags");
    CHECK(!litenpu_bo_is_device_only(bo) && !litenpu_bo_is_imported(bo), "legacy predicates");
    CHECK(litenpu_bo_mem_handle(bo) == NULL, "legacy mem_handle NULL");

    /* Pin -> bo_write/bo_read BUSY; unpin -> roundtrip + subview */
    CHECK(litenpu_bo_pin(dev, bo) == LITENPU_OK, "pin bo");
    CHECK(litenpu_bo_write(dev, bo, 0u, pat, 16u) == LITENPU_ERR_BUSY, "pinned write BUSY");
    CHECK(litenpu_bo_read(dev, bo, 0u, out, 16u) == LITENPU_ERR_BUSY, "pinned read BUSY");
    CHECK(litenpu_bo_unpin(dev, bo) == LITENPU_OK, "unpin bo");

    CHECK(litenpu_bo_subview(dev, bo, 64u, 128u, &sub) == LITENPU_OK, "legacy subview");
    CHECK(litenpu_bo_write(dev, sub, 5u, pat, 32u) == LITENPU_OK, "legacy sub write");
    memset(out, 0, sizeof(out));
    CHECK(litenpu_bo_read(dev, bo, 64u + 5u, out, 32u) == LITENPU_OK, "legacy root read");
    CHECK(memcmp(out, pat, 32u) == 0, "legacy subview match");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_ERR_BUSY, "legacy root BUSY");
    f_before = fb.free64_calls;
    CHECK(litenpu_bo_free(dev, sub) == LITENPU_OK, "legacy sub free");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "legacy root free");
    CHECK(fb.free64_calls == f_before + 1u, "legacy mem_free64 called once");

    /* ONCHIP + import_external getters */
    CHECK(litenpu_onchip_alloc(dev, 0u, 128u, &oc) == LITENPU_OK, "onchip alloc");
    CHECK(litenpu_bo_memory_kind(oc) == LITENPU_MEM_KIND_ONCHIP, "onchip kind");
    CHECK(litenpu_bo_write(dev, oc, 0u, pat, 16u) == LITENPU_ERR_UNSUPPORTED_OP,
          "onchip write unsupported");
    CHECK(litenpu_bo_free(dev, oc) == LITENPU_OK, "onchip free");

    CHECK(litenpu_bo_import_external(dev, LITENPU_BO_RAW, 0x400000ULL, fb.host_store,
                                     128u, &imp_ext) == LITENPU_OK, "import_external");
    CHECK(litenpu_bo_is_imported(imp_ext) && !litenpu_bo_is_device_only(imp_ext),
          "import_external getters");
    f_before = fb.free64_calls;
    CHECK(litenpu_bo_free(dev, imp_ext) == LITENPU_OK && fb.free64_calls == f_before,
          "import_external metadata-only free");
    litenpu_close(dev);
    dev = NULL;

    /* Part 2: Explicit mem_ext registration, mem_free_ex dispatch & bad-backend guards */
    memset(&fb, 0, sizeof(fb));
    CHECK(litenpu_backend_mem_ext_register_explicit(&ext_ops, &fake_mem_ext) == LITENPU_OK,
          "register explicit mem_ext");
    CHECK(litenpu_open_with_backend(&ext_ops, &fb, false, NULL, &dev) == LITENPU_OK,
          "open ext backend");

    /* Bad get_alloc_caps abi_version / struct_size rejected with BAD_ABI */
    fb.bad_caps_mode = 1;
    CHECK(litenpu_bo_alloc_caps(dev, &caps) == LITENPU_ERR_BAD_ABI && caps.abi_version == 0u,
          "bad caps abi_version");
    fb.bad_caps_mode = 2;
    CHECK(litenpu_bo_alloc_caps(dev, &caps) == LITENPU_ERR_BAD_ABI && caps.struct_size == 0u,
          "bad caps struct_size");
    fb.bad_caps_mode = 0;

    /* Buggy backend returning non-NULL host_ptr for DEVICE_ONLY rejected + cleaned up */
    fb.bad_devonly_host_ptr = 1;
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 128u, 64u,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &bad) == LITENPU_ERR_BACKEND &&
          bad == NULL && fb.free_ex_calls == 1u, "buggy devonly host_ptr rejected");
    fb.bad_devonly_host_ptr = 0;

    /* Valid DEVICE_ONLY alloc -> getters -> write/read -> free uses mem_free_ex NOT mem_free64 */
    f_before = fb.free64_calls;
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 256u, 64u,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &bo) == LITENPU_OK && bo != NULL,
          "ext devonly alloc");
    CHECK(litenpu_bo_memory_kind(bo) == LITENPU_MEM_KIND_DEVICE_ONLY, "devonly kind");
    CHECK(litenpu_bo_alloc_flags(bo) == LITENPU_BO_FLAG_DEVICE_ONLY, "devonly flags");
    CHECK(litenpu_bo_is_device_only(bo) && !litenpu_bo_is_imported(bo), "devonly predicates");
    CHECK(litenpu_bo_mem_handle(bo) != NULL, "devonly handle non-NULL");
    CHECK(litenpu_bo_subview(dev, bo, 64u, 128u, &sub) == LITENPU_OK, "ext devonly subview");
    CHECK(litenpu_bo_is_device_only(sub) &&
          litenpu_bo_alloc_flags(sub) == LITENPU_BO_FLAG_DEVICE_ONLY &&
          litenpu_bo_mem_handle(sub) == litenpu_bo_mem_handle(bo), "subview getters");
    CHECK(litenpu_bo_write(dev, sub, 8u, pat, 24u) == LITENPU_OK && fb.write_calls == 1u,
          "ext devonly write");
    memset(out, 0, sizeof(out));
    CHECK(litenpu_bo_read(dev, sub, 8u, out, 24u) == LITENPU_OK && fb.read_calls == 1u &&
          memcmp(out, pat, 24u) == 0, "ext devonly read");
    CHECK(litenpu_bo_free(dev, sub) == LITENPU_OK, "ext sub free");
    CHECK(litenpu_bo_free(dev, bo) == LITENPU_OK, "ext devonly free");
    CHECK(fb.free64_calls == f_before, "mem_free64 NEVER called for devonly");
    CHECK(fb.free_ex_calls == 2u && fb.last_free_ex_kind == LITENPU_MEM_KIND_DEVICE_ONLY,
          "mem_free_ex called for devonly");

    /* Leaked DEVICE_ONLY BO cleaned up via mem_free_ex on litenpu_close() */
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_RAW, 128u, 64u,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &bo) == LITENPU_OK,
          "alloc leak devonly");
    {
        void *leaked_hdl = litenpu_bo_mem_handle(bo);
        litenpu_dev_addr_t leaked_da = litenpu_bo_dev_addr(bo);
        litenpu_close(dev);
        CHECK(fb.last_free64_dev_addr != leaked_da,
              "close never calls mem_free64 for devonly");
        CHECK(fb.free_ex_calls == 3u &&
              fb.last_free_ex_kind == LITENPU_MEM_KIND_DEVICE_ONLY &&
              fb.last_free_ex_handle == leaked_hdl,
              "close calls mem_free_ex for leaked devonly");
    }
    CHECK(litenpu_backend_mem_ext_unregister_explicit(&ext_ops) == LITENPU_OK,
          "unregister explicit mem_ext");

    printf("PASS BO_V1_1_INTERNAL_DISPATCH\n");
    return 0;
}
''',
            encoding="utf-8",
        )
        comp_int = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                f"-I{get_driver_include_dir()}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{_REPO_ROOT / 'driver' / 'common'}",
                str(int_probe_src), str(out_mock / "liblitenpu.a"),
                "-pthread", "-lm", "-o", str(int_probe_bin),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(
            comp_int.returncode, 0,
            f"BO v1.1 internal dispatch probe compile failed:\n{comp_int.stdout}\n{comp_int.stderr}",
        )
        run_int = subprocess.run(
            [str(int_probe_bin)], cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(
            run_int.returncode, 0,
            f"BO v1.1 internal dispatch probe failed:\n{run_int.stdout}\n{run_int.stderr}",
        )
        self.assertIn("PASS BO_V1_1_INTERNAL_DISPATCH", run_int.stdout)


if __name__ == "__main__":
    unittest.main()
