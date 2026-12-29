#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF1 WP L2.2b unit tests: v6 Plan Emitter/Builder/Payload/Packer/CLI ONCHIP Staging + C99 Validator.

Verifies ADR-0026 / Plan §3.7.2 L2.2b end-to-end across:
  1. Real ONNX QDQ models compiled via ``packer.compile_onnx_to_package``,
     ``plan_builder.compile_onnx_to_v6_package``, and ``compiler/cli.py``:
     - M=32 single GEMM (both OpType.SLICE and OpType.CONCAT COPY_2D staging, plus
       legacy ``onchip_io_staging='off'`` 100% backward compatibility).
     - M=32 1-to-N fan-out ``gate_proj + up_proj`` sharing 1 staged ONCHIP root via
       strictly 1 single 64B ``DMA_2D_OP/COPY_2D`` descriptor.
     - M=32 ``COPY_IN`` + ``COPY_OUT`` staging (``INPUT(3)->ONCHIP(7)`` and
       ``ONCHIP(7)->OUTPUT(4)``) with rewritten consumer/producer reading/writing space 7.
     - M=32 capacity overflow deterministic DDR fallback (0 staging descriptors).
     - M=1 ``TensorDMA`` ``rd_target_match`` gated to DDR under ``auto`` + opt-in
       ``force_m1`` staging.
     - Mixed slot 4 ONCHIP + slot 6 DDR arena sibling model (including RW-3.1 internal
       tile-blocked layer flags preserved without ``LayoutKind.TILED_BLOCKED (2)``).
  2. Real freestanding C99 ``litenpu_plan_validator`` (all 5 canonical owner modules via
     ``test.harness.validator_sources._validator_sources()`` + ``litenpu_plan_loader.c`` +
     ``litenpu_reloc_binding.c``, compiled with ``-std=c99 -Wall -Wextra -Werror``):
     - Full-config descriptor & package validation (``LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG``),
       admission check, and width-32 relocation application with slot 4 bound to
       ``LP_HWD_SPACE_ONCHIP (7)`` and slot 6 bound to ``LP_HWD_SPACE_ARENA (2)``.
  3. Structural & negative contract assertions:
     - Exact 1:1 ``lp_step_t <-> lp_op_record_t``, 0 v6 wire changes, 0 ``OP_SET_BASE`` on
       ONCHIP space 7, 0 ``LayoutKind.TILED_BLOCKED (2)``, external ``V6IoRecord``s strictly
       slot 0 / slot 5 ``IO_LAYOUT_RAW``.
     - Clean-build capability mismatches (``onchip_arena_bytes == 0``, insufficient
       on-chip capacity, missing ``POINTWISE``), ``op_set_base`` rejection, external host
       tile-blocked view rejection, ``LayoutKind.TILED_BLOCKED`` rejection, and ``>1``
       scatter ``COPY_2D`` rejection.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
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

from litenpu.common import (  # noqa: E402
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_LAYOUT_RAW,
    LAYER_SPACE_IN_ONCHIP,
    LAYER_SPACE_OUT_ONCHIP,
    AddrSpaceID,
    DMAOpSubMode,
    DType,
    DescOpcode,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.compiler import cli as compiler_cli  # noqa: E402
from litenpu.compiler import packer  # noqa: E402
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_emitter as pe  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph  # noqa: E402
from litenpu.compiler.layout_normalize import (  # noqa: E402
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_ARENA_DDR,
    BUFFER_SLOT_COUNT,
    BUFFER_SLOT_INPUT,
    BUFFER_SLOT_OUTPUT,
    LayoutNormalizeError,
    layout_normalize_full,
)
from litenpu.compiler.lowering import lower_graph_ir  # noqa: E402
from litenpu.compiler.passes.activation_placement import (  # noqa: E402
    ActivationPlacementPolicy,
    StagingStepOpChoice,
    plan_activation_placement,
)
from test.harness.validator_sources import _validator_sources  # noqa: E402


_BUILD_DIR = Path(get_build_dir("verify", "pf1", "l2_2b_onchip_staging_emitter"))
_INCLUDE_DIR = _REPO_ROOT / "driver" / "include" / "internal"
_LOADER_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c"
_BINDING_SRC = _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"

_C_VALIDATOR_PROBE_SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_plan_loader.h"

#define PROBE_MAX_PKG_BYTES (64u * 1024u * 1024u)
#define PROBE_HDR_BYTES 64u
#define PROBE_BIND_BYTES 24u

static uint32_t rd16(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t rd64(const uint8_t *p)
{
    return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32);
}

static int read_exact(void *dst, size_t len)
{
    if (len == 0u) {
        return 1;
    }
    return fread(dst, 1u, len, stdin) == len;
}

int main(void)
{
    uint8_t hdr[PROBE_HDR_BYTES];
    uint32_t pkg_len;
    uint32_t geom_present;
    uint32_t available_features;
    uint32_t dtype_mask;
    uint32_t val_flags;
    uint32_t admission_check;
    uint32_t binding_count;
    uint32_t apply_check;
    uint64_t onchip_bytes;
    uint64_t mem_total;
    uint64_t mem_free;
    uint64_t onchip_cap;
    uint8_t *pkg = NULL;
    lp_hw_geometry_t geom;
    lp_plan_validation_context_t ctx;
    lp_loaded_package_t loaded;
    lp_load_diag_t diag;
    lp_load_diag_t adm_diag;
    lp_load_diag_t apply_diag;
    lp_slot_binding_t *bindings = NULL;
    uint8_t *tpl_copy = NULL;
    int load_rc = 0;
    int adm_rc = 0;
    int apply_rc = 0;
    uint32_t i;

    if (!read_exact(hdr, sizeof(hdr))) {
        return 2;
    }
    pkg_len            = rd32(hdr + 0);
    geom_present       = rd32(hdr + 4);
    available_features = rd32(hdr + 8);
    dtype_mask         = rd32(hdr + 12);
    val_flags          = rd32(hdr + 16);
    admission_check    = rd32(hdr + 20);
    binding_count      = rd32(hdr + 24);
    apply_check        = rd32(hdr + 28);
    onchip_bytes       = rd64(hdr + 32);
    mem_total          = rd64(hdr + 40);
    mem_free           = rd64(hdr + 48);
    onchip_cap         = rd64(hdr + 56);

    if (pkg_len > PROBE_MAX_PKG_BYTES || binding_count > LP_MAX_BUFFERS ||
        geom_present > 1u || admission_check > 1u || apply_check > 1u) {
        return 2;
    }

    pkg = (uint8_t *)malloc(pkg_len > 0u ? (size_t)pkg_len : 1u);
    if (pkg == NULL || !read_exact(pkg, (size_t)pkg_len)) {
        free(pkg);
        return 2;
    }

    memset(&geom, 0, sizeof(geom));
    if (geom_present != 0u) {
        uint8_t gbuf[LP_HW_GEOMETRY_BYTES];
        if (!read_exact(gbuf, sizeof(gbuf)) ||
            lp_load_unpack_geometry(gbuf, &geom) != LITENPU_OK) {
            free(pkg);
            return 2;
        }
    }

    if (binding_count > 0u) {
        uint8_t *braw = (uint8_t *)malloc((size_t)binding_count * PROBE_BIND_BYTES);
        bindings = (lp_slot_binding_t *)calloc(binding_count, sizeof(*bindings));
        if (braw == NULL || bindings == NULL ||
            !read_exact(braw, (size_t)binding_count * PROBE_BIND_BYTES)) {
            free(braw);
            free(bindings);
            free(pkg);
            return 2;
        }
        for (i = 0u; i < binding_count; ++i) {
            const uint8_t *bp = braw + (size_t)i * PROBE_BIND_BYTES;
            bindings[i].valid = bp[0];
            bindings[i].space_id = bp[1];
            bindings[i].reserved = (uint16_t)rd16(bp + 2);
            bindings[i].base_addr64 = rd64(bp + 8);
            bindings[i].window_offset = rd64(bp + 16);
        }
        free(braw);
    }

    memset(&ctx, 0, sizeof(ctx));
    memset(&loaded, 0, sizeof(loaded));
    memset(&diag, 0, sizeof(diag));
    memset(&adm_diag, 0, sizeof(adm_diag));
    memset(&apply_diag, 0, sizeof(apply_diag));

    ctx.available_features = available_features;
    ctx.dtype_mask = dtype_mask;
    ctx.onchip_bytes = onchip_bytes;
    ctx.hw_geometry = geom;
    ctx.flags = 0u;
    if ((val_flags & 1u) != 0u) {
        ctx.flags |= LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG;
    }
    if ((val_flags & 2u) != 0u || geom_present == 0u) {
        ctx.flags |= LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH;
    }

    load_rc = lp_pkg_load_and_validate_ctx(pkg, pkg_len, &ctx, &loaded, &diag);
    printf("load_rc=%d\n", load_rc);
    printf("diag_code=%d\n", diag.code);
    printf("diag_section=%u\n", (unsigned)diag.section_id);
    printf("diag_step=%u\n", (unsigned)diag.step_index);
    printf("diag_tile=%u\n", (unsigned)diag.tile_index);
    printf("diag_field=%u\n", (unsigned)diag.field_offset);
    printf("diag_expected=%llu\n", (unsigned long long)diag.expected);
    printf("diag_actual=%llu\n", (unsigned long long)diag.actual);
    printf("step_count=%u\n", (unsigned)loaded.step_count);
    printf("buffer_count=%u\n", (unsigned)loaded.buffer_count);
    printf("template_count=%u\n",
           (unsigned)(loaded.templates_bytes / (uint32_t)LP_HW_TILE_DESC_BYTES));
    printf("reloc_count=%u\n", (unsigned)loaded.reloc_count);
    printf("onchip_required_bytes=%llu\n",
           (unsigned long long)loaded.onchip_required_bytes);

    if (admission_check != 0u && load_rc == LITENPU_OK) {
        adm_rc = lp_pkg_check_admission(&loaded, mem_total, mem_free,
                                        onchip_cap, &adm_diag);
        printf("admission_rc=%d\n", adm_rc);
        printf("admission_diag_code=%d\n", adm_diag.code);
        printf("admission_required_onchip=%u\n",
               (unsigned)adm_diag.required_onchip_bytes);
        printf("admission_available_onchip=%u\n",
               (unsigned)adm_diag.available_onchip_bytes);
    }

    if (apply_check != 0u && load_rc == LITENPU_OK &&
        loaded.templates_bytes > 0u) {
        tpl_copy = (uint8_t *)malloc((size_t)loaded.templates_bytes);
        if (tpl_copy == NULL) {
            free(bindings);
            free(pkg);
            return 2;
        }
        memcpy(tpl_copy, loaded.templates_raw, (size_t)loaded.templates_bytes);
        apply_rc = lp_binding_apply_relocs(
            tpl_copy, loaded.templates_bytes, &loaded,
            bindings, binding_count, &apply_diag);
        printf("apply_rc=%d\n", apply_rc);
        printf("apply_diag_code=%d\n", apply_diag.code);
        if (apply_rc == LITENPU_OK) {
            uint32_t tcount = loaded.templates_bytes / (uint32_t)LP_HW_TILE_DESC_BYTES;
            for (i = 0u; i < tcount; ++i) {
                const uint8_t *d = tpl_copy + (size_t)i * (size_t)LP_HW_TILE_DESC_BYTES;
                if (i < 8u) {
                    printf("patched_%u=%u,%u,%u,%u,%u\n",
                           (unsigned)i,
                           (unsigned)rd32(d + 4),
                           (unsigned)rd32(d + 8),
                           (unsigned)rd32(d + 12),
                           (unsigned)rd32(d + 16),
                           (unsigned)rd32(d + 60));
                }
            }
        }
        free(tpl_copy);
    }

    free(bindings);
    free(pkg);
    return 0;
}
"""


# C99 Validator Compilation & Invocation Helpers ---------------------------------------------------

def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not gcc:
            raise AssertionError("Host C99 compiler (gcc/cc/clang) is required.")
        argv = [gcc]
    elif shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
        raise AssertionError(f"Configured CC {argv[0]!r} not found.")
    return argv


def _compile_c99_validator_probe() -> Path:
    cc = _find_cc()
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    probe_c = _BUILD_DIR / "l2_2b_validator_probe.c"
    probe_bin = _BUILD_DIR / "l2_2b_validator_probe"
    probe_c.write_text(_C_VALIDATOR_PROBE_SRC, encoding="utf-8")

    cflags = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(_INCLUDE_DIR)]
    validator_sources = _validator_sources(_REPO_ROOT)
    compile_steps = (
        (_BUILD_DIR / "litenpu_plan_loader.o", _LOADER_SRC),
        *((_BUILD_DIR / f"{src.stem}.o", src) for src in validator_sources),
        (_BUILD_DIR / "litenpu_reloc_binding.o", _BINDING_SRC),
        (_BUILD_DIR / "l2_2b_validator_probe.o", probe_c),
    )
    for obj, src in compile_steps:
        cmd = [*cc, *cflags, "-c", str(src), "-o", str(obj)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            raise AssertionError(
                f"C99 compile failed for {src.name} (-Wall -Wextra -Werror):\n"
                f"{proc.stdout}{proc.stderr}"
            )
    link_cmd = [*cc, *[str(obj) for obj, _ in compile_steps], "-o", str(probe_bin)]
    proc = subprocess.run(link_cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"C99 validator probe link failed:\n{proc.stdout}{proc.stderr}")
    return probe_bin


def _slot_bindings_for_parsed(
    parsed: ps.ParsedPackage,
    *,
    slot4_onchip: bool,
) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    canonical = (
        int(AddrSpaceID.INPUT),
        int(AddrSpaceID.WEIGHTS),
        int(AddrSpaceID.LUT),
        int(AddrSpaceID.AUX_KV),
        int(AddrSpaceID.ONCHIP if slot4_onchip else AddrSpaceID.ARENA),
        int(AddrSpaceID.OUTPUT),
        int(AddrSpaceID.ARENA),
    )
    for slot in range(len(parsed.buffers)):
        sp = canonical[slot] if slot < len(canonical) else int(AddrSpaceID.ARENA)
        if sp == int(AddrSpaceID.ONCHIP):
            base64 = 0
            window = 0x0000  # Raw ONCHIP offset window base
        else:
            base64 = 0x100000000 + slot * 0x01000000
            window = 0x00100000 + slot * 0x00100000
        out.append((1, sp, base64, window))
    return out


def _pack_bindings(bindings: list[tuple[int, int, int, int]]) -> bytes:
    buf = bytearray()
    for valid, space_id, base64, window in bindings:
        buf += struct.pack(
            "<BBHIQQ",
            int(valid) & 0xFF,
            int(space_id) & 0xFF,
            0,
            0,
            int(base64) & 0xFFFFFFFFFFFFFFFF,
            int(window) & 0xFFFFFFFFFFFFFFFF,
        )
    return bytes(buf)


def _run_c99_validator(
    probe_bin: Path,
    pkg_bytes: bytes,
    hw_config: HardwareConfig,
    *,
    parsed: ps.ParsedPackage | None = None,
    slot4_onchip: bool = False,
    expected_hw_geometry: ps.HwGeometry | None = None,
    ignore_geometry_match: bool = False,
    check_desc_config: bool = True,
    available_features: int | None = None,
    onchip_bytes_override: int | None = None,
    admission_check: bool = True,
    onchip_cap: int | None = None,
    apply_check: bool = True,
) -> dict[str, str]:
    geom = (
        expected_hw_geometry
        if expected_hw_geometry is not None
        else ps.hw_geometry_from_hw_config(hw_config)
    )
    val_flags = 0
    if check_desc_config:
        val_flags |= 1  # C probe maps bit 0 -> LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG
    if ignore_geometry_match:
        val_flags |= 2  # C probe maps bit 1 -> LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH
    feats = int(hw_config.feature_mask) if available_features is None else int(available_features)
    oc_bytes = (
        int(hw_config.onchip_arena_bytes)
        if onchip_bytes_override is None
        else int(onchip_bytes_override)
    )
    oc_cap = oc_bytes if onchip_cap is None else int(onchip_cap)
    bindings = (
        _slot_bindings_for_parsed(parsed, slot4_onchip=slot4_onchip)
        if (apply_check and parsed is not None)
        else []
    )
    hdr = struct.pack(
        "<8I4Q",
        len(pkg_bytes),
        1,  # Always send hw_geometry so CHECK_DESC_CONFIG has full tile/DMA geometry
        feats & 0xFFFFFFFF,
        int(hw_config.dtype_mask) & 0xFFFFFFFF,
        val_flags,
        1 if admission_check else 0,
        len(bindings),
        1 if (apply_check and bindings) else 0,
        oc_bytes,
        1024 * 1024 * 1024,  # 1 GiB mem_total
        512 * 1024 * 1024,   # 512 MiB mem_free
        oc_cap,
    )
    payload = bytearray(hdr)
    payload += pkg_bytes
    payload += geom.pack()
    payload += _pack_bindings(bindings)
    proc = subprocess.run(
        [str(probe_bin)],
        input=bytes(payload),
        capture_output=True,
        timeout=120,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", "replace")
    stderr = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        raise AssertionError(f"C99 validator probe crashed (rc={proc.returncode}):\n{stdout}\n{stderr}")
    return dict(line.split("=", 1) for line in stdout.splitlines() if "=" in line)


# Real ONNX QDQ Model Builders ---------------------------------------------------------------------

def _hw_xcku5p_128k(
    *,
    features: HWFeature = HWFeature.FULL,
    onchip_bytes: int = 128 * 1024,
    tile_m: int = 32,
    tile_n: int = 32,
    tile_k: int = 32,
    dma_bus_width: int = 256,
) -> HardwareConfig:
    return HardwareConfig(
        features=features,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        simd_k=16,
        lanes_n=8,
        dma_bus_width=dma_bus_width,
        onchip_arena_bytes=onchip_bytes,
    )


def _scalar_init(name: str, val: float | int, np_dtype: np.dtype) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(val, dtype=np_dtype), name=name)


def _qdq_gemm_weight(k: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(-32, 33, size=(int(k), int(n)), dtype=np.int8)


def _build_single_gemm_onnx(
    m_rows: int,
    k_cols: int,
    n_cols: int,
    *,
    name: str = "single_gemm_qdq",
    seed: int = 11,
) -> onnx.ModelProto:
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(_qdq_gemm_weight(k_cols, n_cols, seed), name="W_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"], name="dq_x"),
        helper.make_node("DequantizeLinear", ["W_q", "s_w", "zp_0"], ["W_dq"], name="dq_w"),
        helper.make_node("MatMul", ["X_dq", "W_dq"], ["Y_fp"], name="proj"),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"], name="q_y"),
    ]
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, k_cols])],
        [helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, n_cols])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_fanout_gate_up_onnx(
    m_rows: int = 32,
    k_cols: int = 3584,
    n_cols: int = 64,
    *,
    seed: int = 21,
) -> onnx.ModelProto:
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(_qdq_gemm_weight(k_cols, n_cols, seed), name="W_gate_q"),
        numpy_helper.from_array(_qdq_gemm_weight(k_cols, n_cols, seed + 1), name="W_up_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"], name="dq_x"),
        helper.make_node("DequantizeLinear", ["W_gate_q", "s_w", "zp_0"], ["W_gate_dq"], name="dq_wg"),
        helper.make_node("DequantizeLinear", ["W_up_q", "s_w", "zp_0"], ["W_up_dq"], name="dq_wu"),
        helper.make_node("MatMul", ["X_dq", "W_gate_dq"], ["G_fp"], name="gate_proj"),
        helper.make_node("QuantizeLinear", ["G_fp", "s_act", "zp_0"], ["G"], name="q_g"),
        helper.make_node("MatMul", ["X_dq", "W_up_dq"], ["U_fp"], name="up_proj"),
        helper.make_node("QuantizeLinear", ["U_fp", "s_act", "zp_0"], ["U"], name="q_u"),
    ]
    graph = helper.make_graph(
        nodes,
        "qwen_ffn_fanout_qdq",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, k_cols])],
        [
            helper.make_tensor_value_info("G", TensorProto.INT8, [m_rows, n_cols]),
            helper.make_tensor_value_info("U", TensorProto.INT8, [m_rows, n_cols]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_copy_in_out_reuse_onnx(
    m_rows: int = 32,
    cols: int = 256,
    *,
    seed: int = 31,
) -> onnx.ModelProto:
    """Two-GEMM graph where Y is BOTH a graph output and consumed by gemm1 (triggers COPY_IN + COPY_OUT)."""
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(_qdq_gemm_weight(cols, cols, seed), name="W0_q"),
        numpy_helper.from_array(_qdq_gemm_weight(cols, cols, seed + 1), name="W1_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"], name="dq_x"),
        helper.make_node("DequantizeLinear", ["W0_q", "s_w", "zp_0"], ["W0_dq"], name="dq_w0"),
        helper.make_node("MatMul", ["X_dq", "W0_dq"], ["Y_fp"], name="gemm0"),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"], name="q_y"),
        helper.make_node("DequantizeLinear", ["Y", "s_act", "zp_0"], ["Y_dq"], name="dq_y"),
        helper.make_node("DequantizeLinear", ["W1_q", "s_w", "zp_0"], ["W1_dq"], name="dq_w1"),
        helper.make_node("MatMul", ["Y_dq", "W1_dq"], ["Z_fp"], name="gemm1"),
        helper.make_node("QuantizeLinear", ["Z_fp", "s_act", "zp_0"], ["Z"], name="q_z"),
    ]
    graph = helper.make_graph(
        nodes,
        "copy_in_out_reuse_qdq",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, cols])],
        [
            helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, cols]),
            helper.make_tensor_value_info("Z", TensorProto.INT8, [m_rows, cols]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_mixed_slot4_slot6_onnx(
    m_rows: int = 32,
    small_c: int = 256,
    large_c: int = 5120,
    *,
    seed: int = 41,
) -> onnx.ModelProto:
    """3-GEMM chain: X[32,256] -> H_onchip[32,256] (ONCHIP slot 4) -> H_ddr[32,5120] (DDR slot 6) -> Y[32,256]."""
    inits = [
        _scalar_init("s_act", 0.05, np.float32),
        _scalar_init("s_w", 0.02, np.float32),
        _scalar_init("zp_0", 0, np.int8),
        numpy_helper.from_array(_qdq_gemm_weight(small_c, small_c, seed), name="W0_q"),
        numpy_helper.from_array(_qdq_gemm_weight(small_c, large_c, seed + 1), name="W1_q"),
        numpy_helper.from_array(_qdq_gemm_weight(large_c, small_c, seed + 2), name="W2_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"], name="dq_x"),
        helper.make_node("DequantizeLinear", ["W0_q", "s_w", "zp_0"], ["W0_dq"], name="dq_w0"),
        helper.make_node("MatMul", ["X_dq", "W0_dq"], ["H0_fp"], name="l0"),
        helper.make_node("QuantizeLinear", ["H0_fp", "s_act", "zp_0"], ["H_onchip"], name="q_h0"),
        helper.make_node("DequantizeLinear", ["H_onchip", "s_act", "zp_0"], ["H0_dq"], name="dq_h0"),
        helper.make_node("DequantizeLinear", ["W1_q", "s_w", "zp_0"], ["W1_dq"], name="dq_w1"),
        helper.make_node("MatMul", ["H0_dq", "W1_dq"], ["H1_fp"], name="l1"),
        helper.make_node("QuantizeLinear", ["H1_fp", "s_act", "zp_0"], ["H_ddr"], name="q_h1"),
        helper.make_node("DequantizeLinear", ["H_ddr", "s_act", "zp_0"], ["H1_dq"], name="dq_h1"),
        helper.make_node("DequantizeLinear", ["W2_q", "s_w", "zp_0"], ["W2_dq"], name="dq_w2"),
        helper.make_node("MatMul", ["H1_dq", "W2_dq"], ["Y_fp"], name="l2"),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"], name="q_y"),
    ]
    graph = helper.make_graph(
        nodes,
        "mixed_slot4_slot6_qdq",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, small_c])],
        [helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, small_c])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


# Descriptor Inspection Helpers --------------------------------------------------------------------

def _step_descriptors(parsed: ps.ParsedPackage, step_index: int) -> list[HWTileDesc]:
    step = parsed.steps[step_index]
    raw = parsed.templates[step.template_offset : step.template_offset + step.template_size]
    return [
        HWTileDesc.unpack(raw[off : off + 64])
        for off in range(0, len(raw), 64)
    ]


def _step_relocs(parsed: ps.ParsedPackage, step_index: int) -> list[ps.Reloc]:
    step = parsed.steps[step_index]
    lo = int(step.template_offset)
    hi = lo + int(step.template_size)
    return [r for r in parsed.relocs if lo <= int(r.template_byte_offset) < hi]


def _decode_desc_fields(desc: HWTileDesc) -> dict[str, int]:
    flags_bf = hwd.unpack_field_word("flags", int(desc.flags))
    win_bf = hwd.unpack_field_word("window_cfg", int(desc.window_cfg))
    sp_bf = hwd.unpack_field_word("spatial_cfg", int(desc.spatial_cfg))
    as_bf = hwd.unpack_field_word("addr_space_cfg", int(desc.addr_space_cfg))
    return {
        "op_mode": int(flags_bf["op_mode"]),
        "dma_submode": int(win_bf["aux"]),
        "stream_rows": int(sp_bf["lo16"]),
        "k_len": int(desc.k_len),
        "in_row_stride": int(desc.in_row_stride),
        "out_row_stride": int(desc.out_row_stride),
        "opcode": int(as_bf["opcode"]),
        "in_space": int(as_bf["in_space"]),
        "weight_space": int(as_bf["weight_space"]),
        "epi_space": int(as_bf["epi_space"]),
        "out_space": int(as_bf["out_space"]),
        "in2_space": int(as_bf["in2_space"]),
        "lut_space": int(as_bf["lut_space"]),
    }


def _assert_v6_package_contract(
    tc: unittest.TestCase,
    probe_bin: Path,
    pkg_bytes: bytes,
    parsed: ps.ParsedPackage,
    hw_config: HardwareConfig,
    *,
    slot4_onchip: bool,
    expected_copy2d_descriptors: int,
) -> dict[str, str]:
    """Assert structural v6 invariants, Python full-config evaluator, and real C99 validator."""
    # 1. Exact 1:1 lp_step_t <-> lp_op_record_t and external V6IoRecord RAW invariants.
    ch = pp.unpack_constants_header(parsed.constants)
    tc.assertEqual(int(ch.record_count), len(parsed.steps))
    tc.assertEqual(int(ch.op_records_size), len(parsed.steps) * pp.OP_RECORD_BYTES)
    io_records = pp.unpack_v6_io_records(
        parsed.constants[ch.io_records_offset : ch.io_records_offset + ch.io_records_size],
        count=int(parsed.plan_header.num_io),
    )
    for io_rec in io_records:
        tc.assertEqual(int(io_rec.layout), int(IO_LAYOUT_RAW))
        tc.assertIn(int(io_rec.direction), (int(IO_DIR_INPUT), int(IO_DIR_OUTPUT)))

    # 2. Zero LayoutKind.TILED_BLOCKED (2), zero ONCHIP external tensors.
    for t in parsed.tensors:
        tc.assertNotEqual(int(t.layout_kind), int(ps.LayoutKind.TILED_BLOCKED))

    # 3. Every 64B template: zero OP_SET_BASE, exact COPY_2D count, Python HWD full-config OK.
    copy2d_count = 0
    hwd_inputs = {
        "tile_m": int(hw_config.tile_m),
        "tile_n": int(hw_config.tile_n),
        "tile_k": int(hw_config.tile_k),
        "simd_k": int(hw_config.simd_k),
        "lanes_n": int(hw_config.lanes_n),
        "dma_bytes": int(hw_config.dma_bus_width) // 8,
        "feature_mask": int(hw_config.feature_mask),
        "dtype_mask": int(hw_config.dtype_mask),
        "onchip_bytes": int(hw_config.onchip_arena_bytes),
        "check_config": True,
    }
    tc.assertEqual(len(parsed.templates) % 64, 0)
    for off in range(0, len(parsed.templates), 64):
        raw_desc = parsed.templates[off : off + 64]
        desc = HWTileDesc.unpack(raw_desc)
        info = _decode_desc_fields(desc)
        tc.assertEqual(info["opcode"], int(DescOpcode.TILE))
        if (
            info["op_mode"] == int(HWOpMode.DMA_2D_OP)
            and info["dma_submode"] == int(DMAOpSubMode.COPY_2D)
        ):
            copy2d_count += 1
        res = hwd.evaluate_descriptor(raw_desc, **hwd_inputs)
        tc.assertTrue(
            res.ok,
            f"Python HWD evaluator rejected descriptor {off // 64}: "
            f"error={res.error} id={res.error_id} op={res.selected_op_mode}",
        )
    tc.assertEqual(copy2d_count, expected_copy2d_descriptors)

    # Zero width-64 OP_SET_BASE relocs on ONCHIP plans.
    for rel in parsed.relocs:
        tc.assertEqual(int(rel.width), int(ps.RelocWidth.W32))
        tc.assertEqual(int(rel.kind), int(ps.RelocKind.BASE_PLUS_OFFSET))

    # 4. Real C99 litenpu_plan_validator + loader + reloc_binding verification (0 errors!).
    c_out = _run_c99_validator(
        probe_bin,
        pkg_bytes,
        hw_config,
        parsed=parsed,
        slot4_onchip=slot4_onchip,
        check_desc_config=True,
        admission_check=True,
        apply_check=True,
    )
    tc.assertEqual(int(c_out["load_rc"]), int(ps.LP_ERR_OK), f"C99 validator failed: {c_out}")
    tc.assertEqual(int(c_out["diag_code"]), int(ps.LP_ERR_OK), f"C99 validator diag: {c_out}")
    tc.assertEqual(int(c_out["admission_rc"]), int(ps.LP_ERR_OK), f"C99 admission failed: {c_out}")
    tc.assertEqual(int(c_out["apply_rc"]), int(ps.LP_ERR_OK), f"C99 reloc apply failed: {c_out}")
    tc.assertEqual(int(c_out["step_count"]), len(parsed.steps))
    tc.assertEqual(int(c_out["buffer_count"]), len(parsed.buffers))
    tc.assertEqual(int(c_out["reloc_count"]), len(parsed.relocs))
    return c_out


# Test Suite ---------------------------------------------------------------------------------------

class TestL22bOnchipStagingEmitter(unittest.TestCase):
    probe_bin: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe_bin = _compile_c99_validator_probe()

    # 1. Single M=32 GEMM (SLICE + CONCAT + legacy backward compat + determinism) ------------------

    def test_01_m32_single_gemm_slice_and_concat_copy_in_c99_validated(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_single_gemm_onnx(32, 3584, 64, name="m32_single_gemm", seed=101)

        # Legacy default (`onchip_io_staging='off'` / omitted) emits 0 staging steps.
        legacy = packer.compile_onnx_to_package(model, hw_config=hw)
        self.assertEqual(len(legacy.parsed_package.steps), 1)
        self.assertEqual(legacy.normalized_layout.staging_step_indices, ())
        self.assertFalse(legacy.metadata["onchip_staging"]["enabled"])
        _assert_v6_package_contract(
            self, self.probe_bin, legacy.pkg_bytes, legacy.parsed_package, hw,
            slot4_onchip=False, expected_copy2d_descriptors=0,
        )

        # Opt-in `onchip_io_staging='auto'` emits 1 COPY_2D (OpType.SLICE) + rewritten GEMM.
        compiled = packer.compile_onnx_to_package(
            model, hw_config=hw, onchip_io_staging="auto", strict_hw=True,
        )
        compiled_repeat = packer.compile_onnx_to_package(
            model, hw_config=hw, onchip_io_staging="auto", strict_hw=True,
        )
        self.assertEqual(compiled.pkg_bytes, compiled_repeat.pkg_bytes)

        parsed = compiled.parsed_package
        self.assertEqual(len(parsed.steps), 2)
        self.assertEqual(int(parsed.plan_header.total_onchip_bytes), 32 * 3584)
        self.assertTrue(bool(parsed.required_features & int(HWFeature.POINTWISE)))
        self.assertEqual(compiled.metadata["onchip_staging"]["staging_step_count"], 1)
        self.assertEqual(compiled.metadata["onchip_staging"]["copy_in_count"], 1)
        self.assertEqual(compiled.metadata["onchip_staging"]["copy_out_count"], 0)
        self.assertTrue(compiled.metadata["onchip_staging"]["slot4_onchip"])
        self.assertEqual(compiled.metadata["buffers"][BUFFER_SLOT_ARENA]["space_id"], int(AddrSpaceID.ONCHIP))
        self.assertEqual(compiled.metadata["buffer_space_ids"][BUFFER_SLOT_ARENA], int(AddrSpaceID.ONCHIP))

        _assert_v6_package_contract(
            self, self.probe_bin, compiled.pkg_bytes, parsed, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
        )

        # Step 0: strictly 1 single 64B DMA_2D_OP/COPY_2D descriptor, INPUT(3)->ONCHIP(7).
        copy_descs = _step_descriptors(parsed, 0)
        self.assertEqual(len(copy_descs), 1)
        cd = _decode_desc_fields(copy_descs[0])
        self.assertEqual(cd["op_mode"], int(HWOpMode.DMA_2D_OP))
        self.assertEqual(cd["dma_submode"], int(DMAOpSubMode.COPY_2D))
        self.assertEqual(cd["stream_rows"], 32)
        self.assertEqual(cd["k_len"], 3584)
        self.assertEqual(cd["in_row_stride"], 3584)
        self.assertEqual(cd["out_row_stride"], 3584)
        self.assertEqual(cd["in_space"], int(AddrSpaceID.INPUT))
        self.assertEqual(cd["out_space"], int(AddrSpaceID.ONCHIP))
        copy_relocs = _step_relocs(parsed, 0)
        self.assertEqual(len(copy_relocs), 2)
        rel_by_intra = {int(r.template_byte_offset) % 64: r for r in copy_relocs}
        self.assertEqual(int(rel_by_intra[pp.HW_TILE_DESC_OFFSET_IN_BASE].bo_slot), BUFFER_SLOT_INPUT)
        self.assertEqual(int(rel_by_intra[pp.HW_TILE_DESC_OFFSET_OUT_BASE].bo_slot), BUFFER_SLOT_ARENA)

        # Step 1: rewritten pure-HW GEMM reads AddrSpaceID.ONCHIP (7) from slot 4!
        gemm_descs = _step_descriptors(parsed, 1)
        self.assertGreater(len(gemm_descs), 0)
        for gdesc in gemm_descs:
            gd = _decode_desc_fields(gdesc)
            self.assertEqual(gd["op_mode"], int(HWOpMode.GEMM))
            self.assertEqual(gd["in_space"], int(AddrSpaceID.ONCHIP))
            self.assertEqual(gd["weight_space"], int(AddrSpaceID.WEIGHTS))
            self.assertEqual(gd["out_space"], int(AddrSpaceID.OUTPUT))
        gemm_in_relocs = [
            r for r in _step_relocs(parsed, 1)
            if int(r.template_byte_offset) % 64 == pp.HW_TILE_DESC_OFFSET_IN_BASE
        ]
        self.assertEqual(len(gemm_in_relocs), len(gemm_descs))
        self.assertTrue(all(int(r.bo_slot) == BUFFER_SLOT_ARENA for r in gemm_in_relocs))

        # OpType.CONCAT staging choice also emits the exact same single COPY_2D descriptor.
        concat_res = pb.compile_onnx_to_v6_package(
            model,
            hw_config=hw,
            placement_policy=ActivationPlacementPolicy(staging_copy_op=StagingStepOpChoice.CONCAT),
        )
        self.assertEqual(concat_res.normalized_layout.steps[0].op_type, int(OpType.CONCAT))
        self.assertEqual(concat_res.parsed.templates, parsed.templates)
        _assert_v6_package_contract(
            self, self.probe_bin, concat_res.pkg_bytes, concat_res.parsed, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
        )

    # 2. M=32 1-to-N Fan-Out (`gate_proj + up_proj` sharing 1 staged ONCHIP root) ------------------

    def test_02_m32_fanout_gate_up_proj_single_copy2d_descriptor_c99_validated(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_fanout_gate_up_onnx(32, 3584, 64, seed=202)
        compiled = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        parsed = compiled.parsed_package

        self.assertEqual(len(parsed.steps), 3)  # COPY_IN(X), gate_proj, up_proj
        self.assertEqual(tuple(parsed.steps[0].waits_on), ())
        self.assertEqual(tuple(parsed.steps[1].waits_on), (0,))
        self.assertEqual(tuple(parsed.steps[2].waits_on), (0,))

        # Strictly 1 single COPY_2D descriptor shared by BOTH gate_proj and up_proj!
        _assert_v6_package_contract(
            self, self.probe_bin, compiled.pkg_bytes, parsed, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
        )
        self.assertEqual(len(_step_descriptors(parsed, 0)), 1)
        for branch_idx in (1, 2):
            descs = _step_descriptors(parsed, branch_idx)
            self.assertGreater(len(descs), 0)
            for d in descs:
                info = _decode_desc_fields(d)
                self.assertEqual(info["op_mode"], int(HWOpMode.GEMM))
                self.assertEqual(info["in_space"], int(AddrSpaceID.ONCHIP))
                self.assertEqual(info["out_space"], int(AddrSpaceID.OUTPUT))
            in_rels = [
                r for r in _step_relocs(parsed, branch_idx)
                if int(r.template_byte_offset) % 64 == pp.HW_TILE_DESC_OFFSET_IN_BASE
            ]
            self.assertTrue(all(int(r.bo_slot) == BUFFER_SLOT_ARENA for r in in_rels))

    # 3. M=32 COPY_IN + COPY_OUT -------------------------------------------------------------------

    def test_03_m32_copy_in_and_copy_out_c99_validated(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_copy_in_out_reuse_onnx(32, 256, seed=303)
        compiled = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        parsed = compiled.parsed_package

        # Schedule: [COPY_IN(X), gemm0, COPY_OUT(Y), gemm1].
        self.assertEqual(len(parsed.steps), 4)
        self.assertEqual(compiled.normalized_layout.staging_step_indices, (0, 2))
        self.assertEqual(compiled.metadata["onchip_staging"]["copy_in_count"], 1)
        self.assertEqual(compiled.metadata["onchip_staging"]["copy_out_count"], 1)
        self.assertEqual(tuple(parsed.steps[0].waits_on), ())
        self.assertEqual(tuple(parsed.steps[1].waits_on), (0,))
        self.assertEqual(tuple(parsed.steps[2].waits_on), (1,))
        self.assertEqual(tuple(parsed.steps[3].waits_on), (1,))

        # Exactly 2 COPY_2D descriptors total: 1 for COPY_IN + 1 for COPY_OUT.
        _assert_v6_package_contract(
            self, self.probe_bin, compiled.pkg_bytes, parsed, hw,
            slot4_onchip=True, expected_copy2d_descriptors=2,
        )

        # COPY_IN (step 0): INPUT(3) slot 0 -> ONCHIP(7) slot 4.
        ci_descs = _step_descriptors(parsed, 0)
        self.assertEqual(len(ci_descs), 1)
        ci = _decode_desc_fields(ci_descs[0])
        self.assertEqual(ci["in_space"], int(AddrSpaceID.INPUT))
        self.assertEqual(ci["out_space"], int(AddrSpaceID.ONCHIP))
        self.assertEqual(ci["stream_rows"], 32)
        self.assertEqual(ci["k_len"], 256)
        self.assertEqual(ci["in_row_stride"], 256)
        self.assertEqual(ci["out_row_stride"], 256)

        # gemm0 (step 1): ONCHIP(7) -> ONCHIP(7).
        for d in _step_descriptors(parsed, 1):
            gd = _decode_desc_fields(d)
            self.assertEqual(gd["in_space"], int(AddrSpaceID.ONCHIP))
            self.assertEqual(gd["out_space"], int(AddrSpaceID.ONCHIP))

        # COPY_OUT (step 2): ONCHIP(7) slot 4 -> OUTPUT(4) slot 5.
        co_descs = _step_descriptors(parsed, 2)
        self.assertEqual(len(co_descs), 1)
        co = _decode_desc_fields(co_descs[0])
        self.assertEqual(co["op_mode"], int(HWOpMode.DMA_2D_OP))
        self.assertEqual(co["dma_submode"], int(DMAOpSubMode.COPY_2D))
        self.assertEqual(co["in_space"], int(AddrSpaceID.ONCHIP))
        self.assertEqual(co["out_space"], int(AddrSpaceID.OUTPUT))
        self.assertEqual(co["stream_rows"], 32)
        self.assertEqual(co["k_len"], 256)
        self.assertEqual(co["in_row_stride"], 256)
        self.assertEqual(co["out_row_stride"], 256)
        co_rel_by_intra = {int(r.template_byte_offset) % 64: r for r in _step_relocs(parsed, 2)}
        self.assertEqual(int(co_rel_by_intra[pp.HW_TILE_DESC_OFFSET_IN_BASE].bo_slot), BUFFER_SLOT_ARENA)
        self.assertEqual(int(co_rel_by_intra[pp.HW_TILE_DESC_OFFSET_OUT_BASE].bo_slot), BUFFER_SLOT_OUTPUT)

        # gemm1 (step 3): ONCHIP(7) -> OUTPUT(4).
        for d in _step_descriptors(parsed, 3):
            gd = _decode_desc_fields(d)
            self.assertEqual(gd["in_space"], int(AddrSpaceID.ONCHIP))
            self.assertEqual(gd["out_space"], int(AddrSpaceID.OUTPUT))

    # 4. M=32 Capacity Overflow Deterministic DDR Fallback -----------------------------------------

    def test_04_m32_capacity_overflow_ddr_fallback_c99_validated(self) -> None:
        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        # 32 * 4608 = 144 KiB > 128 KiB ONCHIP budget -> falls back deterministically to DDR.
        model = _build_single_gemm_onnx(32, 4608, 64, name="m32_overflow_gemm", seed=404)
        compiled = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        parsed = compiled.parsed_package

        self.assertEqual(len(parsed.steps), 1)
        self.assertEqual(len(parsed.buffers), BUFFER_SLOT_COUNT)
        self.assertEqual(int(parsed.plan_header.total_onchip_bytes), 0)
        self.assertEqual(compiled.normalized_layout.staging_step_indices, ())
        self.assertFalse(compiled.metadata["onchip_staging"]["slot4_onchip"])
        _assert_v6_package_contract(
            self, self.probe_bin, compiled.pkg_bytes, parsed, hw,
            slot4_onchip=False, expected_copy2d_descriptors=0,
        )
        for d in _step_descriptors(parsed, 0):
            gd = _decode_desc_fields(d)
            self.assertEqual(gd["in_space"], int(AddrSpaceID.INPUT))
            self.assertEqual(gd["out_space"], int(AddrSpaceID.OUTPUT))

    # 5. M=1 rd_target_match Gated to DDR (`auto`) + Opt-In (`force_m1`) ---------------------------

    def test_05_m1_rd_target_match_gated_auto_and_optin_force_m1_c99_validated(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_single_gemm_onnx(1, 256, 256, name="m1_gemm", seed=505)

        # `auto`: M==1 gated to DDR due to TensorDMA rd_target_match drain cost.
        auto_res = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        self.assertEqual(len(auto_res.parsed_package.steps), 1)
        self.assertEqual(int(auto_res.parsed_package.plan_header.total_onchip_bytes), 0)
        self.assertEqual(auto_res.normalized_layout.staging_step_indices, ())
        _assert_v6_package_contract(
            self, self.probe_bin, auto_res.pkg_bytes, auto_res.parsed_package, hw,
            slot4_onchip=False, expected_copy2d_descriptors=0,
        )
        for d in _step_descriptors(auto_res.parsed_package, 0):
            self.assertEqual(_decode_desc_fields(d)["in_space"], int(AddrSpaceID.INPUT))

        # `force_m1`: explicit M==1 opt-in stages X via 1 COPY_2D descriptor.
        m1_res = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="force_m1")
        parsed_m1 = m1_res.parsed_package
        self.assertEqual(len(parsed_m1.steps), 2)
        self.assertEqual(m1_res.normalized_layout.staging_step_indices, (0,))
        self.assertGreater(int(parsed_m1.plan_header.total_onchip_bytes), 0)
        _assert_v6_package_contract(
            self, self.probe_bin, m1_res.pkg_bytes, parsed_m1, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
        )
        cd = _decode_desc_fields(_step_descriptors(parsed_m1, 0)[0])
        self.assertEqual(cd["stream_rows"], 1)
        self.assertEqual(cd["k_len"], 256)
        self.assertEqual(cd["in_space"], int(AddrSpaceID.INPUT))
        self.assertEqual(cd["out_space"], int(AddrSpaceID.ONCHIP))
        for d in _step_descriptors(parsed_m1, 1):
            self.assertEqual(_decode_desc_fields(d)["in_space"], int(AddrSpaceID.ONCHIP))

    # 6. Slot 4 ONCHIP + Slot 6 DDR Arena Sibling Mixed Model --------------------------------------

    def test_06_mixed_slot4_onchip_slot6_ddr_sibling_c99_validated(self) -> None:
        hw = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        model = _build_mixed_slot4_slot6_onnx(32, 256, 5120, seed=606)
        compiled = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        parsed = compiled.parsed_package

        # 7 buffer slots: slot 4 = ONCHIP (space 7), slot 6 = arena_ddr (space 2).
        self.assertEqual(len(parsed.buffers), BUFFER_SLOT_COUNT + 1)
        self.assertEqual(compiled.normalized_layout.arena_ddr_slot, BUFFER_SLOT_ARENA_DDR)
        self.assertEqual(compiled.metadata["buffers"][BUFFER_SLOT_ARENA]["space_id"], int(AddrSpaceID.ONCHIP))
        self.assertEqual(compiled.metadata["buffers"][BUFFER_SLOT_ARENA_DDR]["role"], "arena_ddr")
        self.assertEqual(compiled.metadata["buffers"][BUFFER_SLOT_ARENA_DDR]["space_id"], int(AddrSpaceID.ARENA))
        self.assertEqual(len(parsed.steps), 4)  # COPY_IN(X), l0, l1, l2
        self.assertEqual(compiled.normalized_layout.staging_step_indices, (0,))

        # RW-3.1 internal tile-blocked flags preserved without LayoutKind.TILED_BLOCKED (2).
        l0_step = compiled.normalized_layout.steps[1]
        l1_step = compiled.normalized_layout.steps[2]
        self.assertTrue(bool(l0_step.op_record.layer_flags & int(LayerFlags.TILE_BLOCKED_OUT)))
        self.assertTrue(bool(l1_step.op_record.layer_flags & int(LayerFlags.TILE_BLOCKED_IN)))

        _assert_v6_package_contract(
            self, self.probe_bin, compiled.pkg_bytes, parsed, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
        )

        # Verify descriptor spaces per step:
        # step 0 (COPY_IN): INPUT(3) -> ONCHIP(7)
        cd = _decode_desc_fields(_step_descriptors(parsed, 0)[0])
        self.assertEqual(cd["in_space"], int(AddrSpaceID.INPUT))
        self.assertEqual(cd["out_space"], int(AddrSpaceID.ONCHIP))
        # step 1 (l0): ONCHIP(7) -> ONCHIP(7)
        for d in _step_descriptors(parsed, 1):
            gd = _decode_desc_fields(d)
            self.assertEqual(gd["in_space"], int(AddrSpaceID.ONCHIP))
            self.assertEqual(gd["out_space"], int(AddrSpaceID.ONCHIP))
        # step 2 (l1): ONCHIP(7) -> ARENA(2) on slot 6
        for d in _step_descriptors(parsed, 2):
            gd = _decode_desc_fields(d)
            self.assertEqual(gd["in_space"], int(AddrSpaceID.ONCHIP))
            self.assertEqual(gd["out_space"], int(AddrSpaceID.ARENA))
        l1_out_rels = [
            r for r in _step_relocs(parsed, 2)
            if int(r.template_byte_offset) % 64 == pp.HW_TILE_DESC_OFFSET_OUT_BASE
        ]
        self.assertTrue(l1_out_rels and all(int(r.bo_slot) == BUFFER_SLOT_ARENA_DDR for r in l1_out_rels))
        # step 3 (l2): ARENA(2) on slot 6 -> OUTPUT(4) on slot 5
        for d in _step_descriptors(parsed, 3):
            gd = _decode_desc_fields(d)
            self.assertEqual(gd["in_space"], int(AddrSpaceID.ARENA))
            self.assertEqual(gd["out_space"], int(AddrSpaceID.OUTPUT))
        l2_in_rels = [
            r for r in _step_relocs(parsed, 3)
            if int(r.template_byte_offset) % 64 == pp.HW_TILE_DESC_OFFSET_IN_BASE
        ]
        self.assertTrue(l2_in_rels and all(int(r.bo_slot) == BUFFER_SLOT_ARENA_DDR for r in l2_in_rels))

    # 7. CLI End-to-End (`--onchip-io-staging {off,auto,force_m1}` + `--onchip-arena-kb`) ----------

    def test_07_cli_onchip_io_staging_flags_and_c99_validation(self) -> None:
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        onnx_path = _BUILD_DIR / "cli_fanout_m32.onnx"
        onnx.save(_build_fanout_gate_up_onnx(32, 3584, 64, seed=707), str(onnx_path))

        pkg_auto = _BUILD_DIR / "cli_fanout_auto.pkg.bin"
        meta_auto = _BUILD_DIR / "cli_fanout_auto.meta.json"
        rc = compiler_cli.main([
            "--model", str(onnx_path),
            "--output", str(pkg_auto),
            "--meta-json", str(meta_auto),
            "--features", "FULL",
            "--tile-m", "32", "--tile-n", "32", "--tile-k", "32",
            "--simd-k", "16", "--lanes-n", "8", "--dma-bus-width", "256",
            "--onchip-arena-kb", "128",
            "--onchip-io-staging", "auto",
            "--strict-hw",
            "--quiet",
        ])
        self.assertEqual(rc, 0)
        hw = _hw_xcku5p_128k()
        auto_bytes = pkg_auto.read_bytes()
        parsed_auto = packer.parse_package(auto_bytes, hw_config=hw)
        meta = json.loads(meta_auto.read_text(encoding="utf-8"))
        self.assertEqual(meta["onchip_staging"]["staging_step_count"], 1)
        self.assertEqual(meta["onchip_staging"]["copy_in_count"], 1)
        self.assertTrue(meta["onchip_staging"]["slot4_onchip"])
        _assert_v6_package_contract(
            self, self.probe_bin, auto_bytes, parsed_auto, hw,
            slot4_onchip=True, expected_copy2d_descriptors=1,
        )

        # Default CLI (omitting `--onchip-io-staging`) stays `off` (0 staging steps).
        pkg_off = _BUILD_DIR / "cli_fanout_off.pkg.bin"
        rc_off = compiler_cli.main([
            "--model", str(onnx_path),
            "--output", str(pkg_off),
            "--features", "FULL",
            "--tile-m", "32", "--tile-n", "32", "--tile-k", "32",
            "--simd-k", "16", "--lanes-n", "8", "--dma-bus-width", "256",
            "--onchip-arena-kb", "128",
            "--quiet",
        ])
        self.assertEqual(rc_off, 0)
        off_bytes = pkg_off.read_bytes()
        parsed_off = packer.parse_package(off_bytes, hw_config=hw)
        self.assertEqual(len(parsed_off.steps), 2)
        _assert_v6_package_contract(
            self, self.probe_bin, off_bytes, parsed_off, hw,
            slot4_onchip=False, expected_copy2d_descriptors=0,
        )

    # 8. Negative Matrix (Capability Mismatch, OP_SET_BASE, TILED_BLOCKED, External TB, Scatter) ---

    def test_08_negative_capability_mismatch_and_onchip_zero_fallback_or_reject(self) -> None:
        hw_128k = _hw_xcku5p_128k(onchip_bytes=128 * 1024)
        hw_zero = _hw_xcku5p_128k(onchip_bytes=0)
        hw_core_only = _hw_xcku5p_128k(features=HWFeature.CORE_BASE, onchip_bytes=128 * 1024)
        model = _build_single_gemm_onnx(32, 3584, 64, name="neg_cap_gemm", seed=808)

        # A. `onchip_arena_bytes == 0` with `onchip_io_staging='auto'` cleanly falls back to DDR.
        zero_res = packer.compile_onnx_to_package(model, hw_config=hw_zero, onchip_io_staging="auto")
        self.assertEqual(len(zero_res.parsed_package.steps), 1)
        self.assertEqual(int(zero_res.parsed_package.plan_header.total_onchip_bytes), 0)
        _assert_v6_package_contract(
            self, self.probe_bin, zero_res.pkg_bytes, zero_res.parsed_package, hw_zero,
            slot4_onchip=False, expected_copy2d_descriptors=0,
        )

        # B. Pre-built 128 KiB ActivationPlacementPlan against `onchip_arena_bytes == 0` rejects.
        graph = extract_onnx_qdq_graph(model)
        lowered_128k = lower_graph_ir(graph, hw_config=hw_128k)
        placement_128k = plan_activation_placement(
            list(lowered_128k.effective_layers),
            graph.tensors,
            graph.input_names,
            graph.output_names,
            hw_128k,
            policy=ActivationPlacementPolicy(),
        )
        with self.assertRaises(LayoutNormalizeError) as cm_oc:
            packer.compile_onnx_to_package(
                model, hw_config=hw_zero, activation_placement=placement_128k
            )
        self.assertEqual(cm_oc.exception.code, "ONCHIP_CAPACITY_EXCEEDED")

        # C. Staged 128 KiB package rejected by real C99 validator on mismatching targets!
        staged = packer.compile_onnx_to_package(model, hw_config=hw_128k, onchip_io_staging="auto")
        # C1a. Structural geometry fingerprint mismatch (`onchip_arena_bytes == 0`).
        c_geom_mis = _run_c99_validator(
            self.probe_bin, staged.pkg_bytes, hw_zero,
            check_desc_config=False, admission_check=False, apply_check=False,
        )
        self.assertEqual(int(c_geom_mis["load_rc"]), int(ps.LP_ERR_HW_CAPS_MISMATCH))

        # C1b. Full-config descriptor check on `onchip_arena_bytes == 0` target -> ARENA_TOO_SMALL.
        c_full_oc0 = _run_c99_validator(
            self.probe_bin, staged.pkg_bytes, hw_zero,
            check_desc_config=True, admission_check=False, apply_check=False,
        )
        self.assertEqual(int(c_full_oc0["load_rc"]), int(ps.LP_ERR_ARENA_TOO_SMALL))

        # C2. Descriptor full-config ONCHIP capacity check (`onchip_bytes=0`, ignoring geometry hash).
        c_desc_oc = _run_c99_validator(
            self.probe_bin, staged.pkg_bytes, hw_128k,
            ignore_geometry_match=True, check_desc_config=True,
            onchip_bytes_override=0, admission_check=False, apply_check=False,
        )
        self.assertEqual(int(c_desc_oc["load_rc"]), int(ps.LP_ERR_ARENA_TOO_SMALL))

        # C3. Admission check with insufficient device ONCHIP capacity (64 KiB < 112 KiB).
        c_adm_small = _run_c99_validator(
            self.probe_bin, staged.pkg_bytes, hw_128k,
            admission_check=True, onchip_cap=64 * 1024, apply_check=False,
        )
        self.assertEqual(int(c_adm_small["load_rc"]), int(ps.LP_ERR_OK))
        self.assertEqual(int(c_adm_small["admission_rc"]), int(ps.LP_ERR_ARENA_TOO_SMALL))

        # C4. Missing POINTWISE feature rejected with HW_CAPS_MISMATCH.
        c_feat_mis = _run_c99_validator(
            self.probe_bin, staged.pkg_bytes, hw_core_only,
            admission_check=False, apply_check=False,
        )
        self.assertEqual(int(c_feat_mis["load_rc"]), int(ps.LP_ERR_HW_CAPS_MISMATCH))

        # D. `binding_mode='op_set_base'` strictly rejected on ONCHIP-staged plan.
        with self.assertRaises(pe.PlanEmitterError) as cm_sb:
            packer.compile_onnx_to_package(
                model, hw_config=hw_128k, onchip_io_staging="auto", binding_mode="op_set_base"
            )
        self.assertEqual(cm_sb.exception.code, "SET_BASE_ONCHIP_UNSUPPORTED")

        # E. Conflicting staging/placement arguments rejected cleanly.
        with self.assertRaises(ValueError):
            packer.compile_onnx_to_package(
                model, hw_config=hw_128k,
                onchip_io_staging="auto",
                placement_policy=ActivationPlacementPolicy(),
            )
        with self.assertRaises(ValueError):
            pp.parse_onchip_io_staging_mode("invalid_mode")

    def test_09_negative_reject_tiled_blocked_external_tb_and_scatter_copy2d(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_single_gemm_onnx(32, 256, 64, name="neg_struct_gemm", seed=909)
        graph = extract_onnx_qdq_graph(model)
        lowered = lower_graph_ir(graph, hw_config=hw)
        norm = layout_normalize_full(graph, lowered, placement_policy=ActivationPlacementPolicy())
        copy_step, gemm_step = norm.steps

        # 1. Reject LayoutKind.TILED_BLOCKED (2) in NormalizedPlan.
        bad_tensors = list(norm.tensors)
        bad_tensors[0] = replace(bad_tensors[0], layout_kind=int(ps.LayoutKind.TILED_BLOCKED))
        bad_norm_tb = replace(norm, tensors=tuple(bad_tensors))
        with self.assertRaises(pe.PlanEmitterError) as cm_tb:
            pe.emit_plan_templates(bad_norm_tb)
        self.assertEqual(cm_tb.exception.code, "LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN")

        # 2. Reject external graph input marked LayoutKind.ONCHIP.
        bad_ext_oc = list(norm.tensors)
        in0 = norm.input_tensor_indices[0]
        bad_ext_oc[in0] = replace(bad_ext_oc[in0], layout_kind=int(ps.LayoutKind.ONCHIP))
        with self.assertRaises(pe.PlanEmitterError) as cm_ext_oc:
            pe.emit_plan_templates(replace(norm, tensors=tuple(bad_ext_oc)))
        self.assertEqual(cm_ext_oc.exception.code, "EXTERNAL_IO_ONCHIP_FORBIDDEN")

        # 3. Reject external host tile-blocked IO view (slot 0 TILE_BLOCKED_IN / slot 5 TILE_BLOCKED_OUT).
        norm_legacy = layout_normalize_full(graph, lowered)
        legacy_gemm = norm_legacy.steps[0]
        bad_in_tb_step = replace(
            legacy_gemm,
            layer_desc=replace(
                legacy_gemm.layer_desc,
                flags=int(legacy_gemm.layer_desc.flags) | int(LayerFlags.TILE_BLOCKED_IN),
            ),
        )
        with self.assertRaises(pe.PlanEmitterError) as cm_ext_in:
            pe.emit_step_templates(bad_in_tb_step, hw)
        self.assertEqual(cm_ext_in.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        bad_out_tb_step = replace(
            legacy_gemm,
            layer_desc=replace(
                legacy_gemm.layer_desc,
                flags=int(legacy_gemm.layer_desc.flags) | int(LayerFlags.TILE_BLOCKED_OUT),
            ),
        )
        with self.assertRaises(pe.PlanEmitterError) as cm_ext_out:
            pe.emit_step_templates(bad_out_tb_step, hw)
        self.assertEqual(cm_ext_out.exception.code, "EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN")

        # 4. Reject >1 scatter COPY_2D descriptors (oversized rows > 32768, duplicate staging root,
        #    strided non-contiguous staging step, and onchip_arena_bytes == 0 on staging step).
        oversized_copy = replace(
            copy_step,
            layer_desc=replace(copy_step.layer_desc, in_h=40000, out_h=40000, m_padded=40000),
            staging_copy_spec=None,
        )
        with self.assertRaises(pe.PlanEmitterError) as cm_sc1:
            pe.emit_step_templates(oversized_copy, hw)
        self.assertEqual(cm_sc1.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        strided_copy = replace(
            copy_step,
            out_row_stride_bytes=int(copy_step.in_row_stride_bytes) + 64,
            staging_copy_spec=None,
        )
        with self.assertRaises(pe.PlanEmitterError) as cm_sc2:
            pe.emit_step_templates(strided_copy, hw)
        self.assertEqual(cm_sc2.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        dup_norm = replace(norm, steps=(copy_step, copy_step, gemm_step))
        with self.assertRaises(pe.PlanEmitterError) as cm_dup:
            pe.emit_plan_templates(dup_norm)
        self.assertEqual(cm_dup.exception.code, "SCATTER_COPY2D_FORBIDDEN")

        hw_zero = _hw_xcku5p_128k(onchip_bytes=0)
        with self.assertRaises(pe.PlanEmitterError) as cm_oc0:
            pe.emit_step_templates(copy_step, hw_zero)
        self.assertEqual(cm_oc0.exception.code, "ONCHIP_CAPACITY_EXCEEDED")


if __name__ == "__main__":
    unittest.main()
