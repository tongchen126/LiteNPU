#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2/3B capability/geometry/diagnostics contract matrix tests (Phase 3B clean tree).

Fast host-only tests covering:
  * `compiler.geometry` tile/alignment/W4 group rules vs common/HW caps/headers/RTL;
  * `compiler.capabilities` features/presets/operator/fusion rules vs lowering predicates;
  * `compiler.diagnostics` schema v1 serialization/validation/summary contract;
  * A-03 spec/generated-artifact cross-language single-source consistency;
  * compiler architecture import boundaries and zero non-baselined layer violations.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
from types import MappingProxyType, SimpleNamespace

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu import common  # noqa: E402
from litenpu.common import (  # noqa: E402
    HWFeature,
    HardwareConfig,
    DType,
    OpType,
    ActType,
    LayerFlags,
    LOWBIT_GROUP_ENTRY_BYTES,
    LOWBIT_GROUP_MAX_MULT,
    LOWBIT_GROUP_SIZES,
    LITENPU_ALIGN_BYTES,
    LITENPU_ABI_VERSION,
    LITENPU_HW_ABI_VERSION,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_MAGIC,
    LITENPU_PAD64_CONFLICT_MOD,
    LITENPU_PAD64_EXTRA_BYTES,
    LITENPU_PAD64_MIN_STRIDE,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    align_up,
    anti_conflict_row_stride,
    get_build_dir,
    get_tool_env,
    is_w4_double_k,
    needs_anti_conflict_pad64,
    w4_ntile_weight_bytes,
)
from litenpu.driver import (  # noqa: E402
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from litenpu.compiler import capabilities, diagnostics, geometry  # noqa: E402
from litenpu.compiler import _contract_gen, lowering_passes  # noqa: E402
from litenpu.compiler.ir import LayerIR  # noqa: E402
from tools import check_layers as cl  # noqa: E402
from tools import gen_contracts  # noqa: E402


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


# P8.S2 op/wire contract expected values (independent literals; mirrors test_common_abi.py).
_P8S2CM_OP_TYPE_CANONICAL = (('NOP', 0), ('GEMM', 1), ('CONV2D', 2), ('DEPTHWISE_CONV2D', 3), ('CONV_TRANSPOSE2D', 4), ('BATCHED_MATMUL', 5), ('QUANTIZE_INPUT', 16), ('DEQUANTIZE_OUTPUT', 17), ('MAXPOOL2D', 18), ('AVGPOOL2D', 19), ('GLOBAL_AVGPOOL2D', 20), ('FLATTEN_RESHAPE', 21), ('ELEMWISE_ADD', 22), ('ARGMAX', 23), ('SOFTMAX_FP32', 24), ('ELEMWISE_MUL', 25), ('LUT_ACT', 26), ('CONCAT', 27), ('SLICE', 28), ('RESIZE_NEAREST', 29), ('PAD', 30), ('TRANSPOSE_2D', 31), ('LAYERNORM', 32), ('RMSNORM', 33), ('GATHER', 34), ('GLOBAL_MAXPOOL2D', 35), ('RESIZE_BILINEAR', 36), ('DEPTH_TO_SPACE', 37), ('GROUPNORM', 38), ('REDUCE_OP', 39), ('WHERE_SELECT', 40), ('PRELU', 41))
_P8S2CM_OP_TYPE_ALIASES = {'SOFTMAX': 'SOFTMAX_FP32'}
_P8S2CM_OP_TYPE_MEMBERS = (('NOP', 0), ('GEMM', 1), ('CONV2D', 2), ('DEPTHWISE_CONV2D', 3), ('CONV_TRANSPOSE2D', 4), ('BATCHED_MATMUL', 5), ('QUANTIZE_INPUT', 16), ('DEQUANTIZE_OUTPUT', 17), ('MAXPOOL2D', 18), ('AVGPOOL2D', 19), ('GLOBAL_AVGPOOL2D', 20), ('FLATTEN_RESHAPE', 21), ('ELEMWISE_ADD', 22), ('ARGMAX', 23), ('SOFTMAX_FP32', 24), ('SOFTMAX', 24), ('ELEMWISE_MUL', 25), ('LUT_ACT', 26), ('CONCAT', 27), ('SLICE', 28), ('RESIZE_NEAREST', 29), ('PAD', 30), ('TRANSPOSE_2D', 31), ('LAYERNORM', 32), ('RMSNORM', 33), ('GATHER', 34), ('GLOBAL_MAXPOOL2D', 35), ('RESIZE_BILINEAR', 36), ('DEPTH_TO_SPACE', 37), ('GROUPNORM', 38), ('REDUCE_OP', 39), ('WHERE_SELECT', 40), ('PRELU', 41))
_P8S2CM_ACT_TYPES = {'NONE': 0, 'RELU': 1, 'RELU6': 2, 'CLAMP': 3}
_P8S2CM_LAYER_FLAGS = {'NONE': 0, 'HW_ACCELERATED': 1, 'PER_CHANNEL_REQ': 2, 'IM2COL_NEEDED': 4, 'IN_PLACE_ALIAS': 8, 'FUSED_LUT': 16, 'STRIDED_IN': 32, 'STRIDED_OUT': 64, 'BROADCAST_IN2': 128, 'ASYM_WEIGHT_ZP': 256, 'GROUP_QUANT': 512, 'TRANSPOSE_B': 1024, 'SPATIAL_IM2COL': 2048, 'PAD64_IN': 4096, 'PAD64_OUT': 8192, 'TILE_BLOCKED_IN': 16384, 'TILE_BLOCKED_OUT': 32768}
_P8S2CM_SUBFLAGS = {'IN2_UINT8': 1, 'STRIDED_IN2': 2, 'PRE_LUT_UINT8': 4, 'POOL_EXCLUDE_PAD': 8, 'AXIS_H': 16, 'AXIS_W': 32, 'FLAT_STREAM': 64, 'DECONV_INTERLEAVE': 128}
_P8S2CM_SPATIAL_AUX = {'GLOBAL_POOL': 1, 'EXCLUDE_PAD': 2, 'POOL_BYPASS': 4, 'CACHE_RESET': 8}
_P8S2CM_LAYER_SPACE = {'IN_ONCHIP': 8192, 'IN2_ONCHIP': 16384, 'OUT_ONCHIP': 32768}
_P8S2CM_TRANSPOSE_SUBOP = {'MAT2D': 0, 'SWAP_MID': 1}
_P8S2CM_REDUCE_MODES = {'MEAN': 0, 'MAX': 1, 'MIN': 2, 'SUM': 3}
_P8S2CM_RESIZE_COORDS = {'HALF_PIXEL': 0, 'ALIGN_CORNERS': 2, 'ASYMMETRIC': 4}
_P8S2CM_PAD_MODES = {'CONSTANT': 0, 'EDGE': 1, 'REFLECT': 2}
_P8S2CM_D2S_FLAGS = {'CRD': 1, 'S2D': 2}
_P8S2CM_GATHER_R0 = {'WEIGHT_TABLE': 1, 'CONST_INDICES': 2}
_P8S2CM_IO_DIR = {'INPUT': 0, 'OUTPUT': 1, 'STATE_INOUT': 2}
_P8S2CM_IO_LAYOUT = {'RAW': 0, 'NCHW': 1, 'NCL': 2, 'NHWC': 3, 'LOGICAL': 4}
_P8S2CM_IO_PREPACK = {'NONE': 0, 'CH_PAD_NHWC': 1}
_P8S2CM_WIRE_SCALARS = {'LP_CONSTANTS_MAGIC': 844120908, 'LP_CONSTANTS_VERSION': 2, 'LP_CONSTANTS_HEADER_BYTES': 64, 'LP_CONSTANTS_ALIGNMENT': 64, 'LP_OP_RECORD_MAGIC': 827346764, 'LP_OP_RECORD_VERSION': 1, 'LP_OP_RECORD_BYTES': 128, 'LP_OP_RECORD_USED_BYTES': 84, 'LP_OP_RECORD_TAIL_BYTES': 44, 'LP_OP_RECORD_SLOT_NONE': 65535, 'LP_OP_RECORD_SLOT_MAX': 6, 'LP_V6_IO_RECORD_BYTES': 64, 'LP_V6_IO_RECORD_NAME_BYTES': 24, 'LP_GEMM_PARAMS_VERSION': 1, 'LP_GEMM_PARAMS_BYTES': 128, 'LP_GEMM_PARAMS_FLAG_PER_CHANNEL': 1, 'LP_GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR': 2, 'LP_GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP': 4, 'LP_GEMM_PARAMS_FLAG_TAIL_FROZEN': 8, 'LP_GEMM_PARAMS_FLAG_ALL_MASK': 15, 'LP_EPILOGUE_RECORD_BYTES': 12, 'LP_PAYLOAD_OP_KIND_GEMM': 1, 'LP_PAYLOAD_FLAG_PER_CHANNEL': 1, 'LP_PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS': 2, 'LP_PAYLOAD_ACT_TYPE_SHIFT': 8, 'LP_PAYLOAD_ACT_TYPE_MASK': 255, 'LP_PAYLOAD_FLAG_ALL_MASK': 65283}
_P8S2CM_WIRE_FORMATS = {'LP_CONSTANTS_HEADER_FMT': '<16I', 'LP_OP_RECORD_FMT': '<IHBBBBHHH6H4H6H6I2h2b6B44x', 'LP_V6_IO_RECORD_FMT': '<BBBBIIIfIIII24sBBBB', 'LP_GEMM_PARAMS_FMT': '<IIIIIIIIIIIHHHHHHBBBBBBBBiiiiIIIIIIIIIIII', 'LP_EPILOGUE_RECORD_FMT': '<iiBbBB'}
_P8S2CM_CONSTANTS_HEADER_FIELDS = ('magic', 'version', 'record_count', 'weights_offset', 'weights_size', 'epilogue_offset', 'epilogue_size', 'params_offset', 'params_size', 'aux_offset', 'aux_size', 'op_records_offset', 'op_records_size', 'io_records_offset', 'io_records_size', 'total_size')
_P8S2CM_CONSTANTS_HEADER_OFFSETS = {'magic': 0, 'version': 4, 'record_count': 8, 'weights_offset': 12, 'weights_size': 16, 'epilogue_offset': 20, 'epilogue_size': 24, 'params_offset': 28, 'params_size': 32, 'aux_offset': 36, 'aux_size': 40, 'op_records_offset': 44, 'op_records_size': 48, 'io_records_offset': 52, 'io_records_size': 56, 'total_size': 60}
_P8S2CM_OP_RECORD_FIELDS = ('magic', 'version', 'op_type', 'act_type', 'in_dtype', 'w_dtype', 'out_dtype', 'layer_flags', 'reserved_u16', 'in_h', 'in_w', 'in_c', 'out_h', 'out_w', 'out_c', 'm_padded', 'n_padded', 'k_padded', 'kernel_packed', 'input_slot', 'input2_slot', 'output_slot', 'weight_slot', 'epilogue_slot', 'reserved_slot', 'in_arena_off', 'in2_arena_off', 'out_arena_off', 'weight_pkg_off', 'epilogue_pkg_off', 'pads_packed', 'clamp_min', 'clamp_max', 'in_zp', 'out_zp', 'param0', 'param1', 'param2', 'param3', 'param4', 'param5')
_P8S2CM_OP_RECORD_OFFSETS = {'magic': 0, 'version': 4, 'op_type': 6, 'act_type': 7, 'in_dtype': 8, 'w_dtype': 9, 'out_dtype': 10, 'layer_flags': 12, 'reserved_u16': 14, 'in_h': 16, 'in_w': 18, 'in_c': 20, 'out_h': 22, 'out_w': 24, 'out_c': 26, 'm_padded': 28, 'n_padded': 30, 'k_padded': 32, 'kernel_packed': 34, 'input_slot': 36, 'input2_slot': 38, 'output_slot': 40, 'weight_slot': 42, 'epilogue_slot': 44, 'reserved_slot': 46, 'in_arena_off': 48, 'in2_arena_off': 52, 'out_arena_off': 56, 'weight_pkg_off': 60, 'epilogue_pkg_off': 64, 'pads_packed': 68, 'clamp_min': 72, 'clamp_max': 74, 'in_zp': 76, 'out_zp': 77, 'param0': 78, 'param1': 79, 'param2': 80, 'param3': 81, 'param4': 82, 'param5': 83}
_P8S2CM_V6_IO_RECORD_FIELDS = ('direction', 'dtype', 'zp', 'ndim', 'arena_offset', 'byte_size', 'row_stride_bytes', 'scale', 'shape0', 'shape1', 'shape2', 'shape3', 'name', 'layout', 'prepack_kind', 'prepack_pad_value', 'prepack_flags')
_P8S2CM_V6_IO_RECORD_OFFSETS = {'direction': 0, 'dtype': 1, 'zp': 2, 'ndim': 3, 'arena_offset': 4, 'byte_size': 8, 'row_stride_bytes': 12, 'scale': 16, 'shape0': 20, 'shape1': 24, 'shape2': 28, 'shape3': 32, 'name': 36, 'layout': 60, 'prepack_kind': 61, 'prepack_pad_value': 62, 'prepack_flags': 63}
_P8S2CM_GEMM_PARAMS_FIELDS = ('version', 'm', 'n', 'k', 'm_padded', 'n_padded', 'k_padded', 'm_tiles', 'n_tiles', 'k_tiles', 'tile_count', 'tile_m', 'tile_n', 'tile_k', 'simd_k', 'flags', 'reserved_u16', 'in_dtype', 'w_dtype', 'out_dtype', 'act_type', 'reserved_u8_0', 'reserved_u8_1', 'reserved_u8_2', 'reserved_u8_3', 'in_zp', 'out_zp', 'clamp_min', 'clamp_max', 'weight_offset', 'weight_bytes', 'weight_row_stride_bytes', 'epilogue_offset', 'epilogue_count', 'epilogue_record_bytes', 'weight_scale_ref', 'weight_scale_count', 'weight_zp_ref', 'weight_zp_count', 'in_scale_ref', 'out_scale_ref')
_P8S2CM_GEMM_PARAMS_OFFSETS = {'version': 0, 'm': 4, 'n': 8, 'k': 12, 'm_padded': 16, 'n_padded': 20, 'k_padded': 24, 'm_tiles': 28, 'n_tiles': 32, 'k_tiles': 36, 'tile_count': 40, 'tile_m': 44, 'tile_n': 46, 'tile_k': 48, 'simd_k': 50, 'flags': 52, 'reserved_u16': 54, 'in_dtype': 56, 'w_dtype': 57, 'out_dtype': 58, 'act_type': 59, 'reserved_u8_0': 60, 'reserved_u8_1': 61, 'reserved_u8_2': 62, 'reserved_u8_3': 63, 'in_zp': 64, 'out_zp': 68, 'clamp_min': 72, 'clamp_max': 76, 'weight_offset': 80, 'weight_bytes': 84, 'weight_row_stride_bytes': 88, 'epilogue_offset': 92, 'epilogue_count': 96, 'epilogue_record_bytes': 100, 'weight_scale_ref': 104, 'weight_scale_count': 108, 'weight_zp_ref': 112, 'weight_zp_count': 116, 'in_scale_ref': 120, 'out_scale_ref': 124}
_P8S2CM_EPILOGUE_FIELDS = ('effective_bias', 'mult', 'rshift', 'w_zp', 'flags', 'reserved')
_P8S2CM_EPILOGUE_OFFSETS = {'effective_bias': 0, 'mult': 4, 'rshift': 8, 'w_zp': 9, 'flags': 10, 'reserved': 11}


class TestCapabilityMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = get_build_dir("refactor", "P3B", "test_t4", "test_capability_matrix")
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.env = get_tool_env(include_vivado=False)
        cls.spec_path = _REPO_ROOT / "spec" / "capability_geometry.json"
        cls.spec = json.loads(cls.spec_path.read_text(encoding="utf-8"))

    # Helpers --------------------------------------------------------------------------------------

    def _compile_c_probe(self, name: str, source: str, include_flags: list[str], std: str = "c11") -> None:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        self.assertIsNotNone(cc)
        src = self.work / f"{name}.c"
        obj = self.work / f"{name}.o"
        src.write_text(source, encoding="utf-8")
        proc = subprocess.run(
            [
                cc, f"-std={std}", "-Wall", "-Wextra", "-Werror", "-pedantic",
                *include_flags, "-c", str(src), "-o", str(obj),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"C probe {name} failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertTrue(obj.is_file())

    def _assert_raises_value_error(self, fn, *args, **kwargs) -> None:
        with self.assertRaises(ValueError):
            fn(*args, **kwargs)

    def _run_c_probe(
        self,
        name: str,
        source: str,
        include_flags: list[str],
        std: str = "c11",
    ) -> subprocess.CompletedProcess[str]:
        cc = _find_tool("CC", "gcc", "cc", "clang")
        if cc is None:
            self.skipTest("host C compiler unavailable")
        self.assertIsNotNone(cc)
        src = self.work / f"{name}.c"
        exe = self.work / name
        src.write_text(source, encoding="utf-8")
        comp = subprocess.run(
            [
                cc, f"-std={std}", "-Wall", "-Wextra", "-Werror", "-pedantic",
                *include_flags, str(src), "-o", str(exe),
            ],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"C probe {name} compile failed:\n{comp.stdout}\n{comp.stderr}")
        return subprocess.run(
            [str(exe)],
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    # 1. Geometry rules ----------------------------------------------------------------------------

    def test_01_geometry_rules_match_common_config_and_helpers(self) -> None:
        hw = HardwareConfig()
        geo = geometry.geometry_for_hw(hw)
        self.assertIsInstance(geo, geometry.GeometryRules)
        self.assertIs(geometry.TileGeometry, geometry.GeometryRules)
        self.assertIs(geometry.Geometry, geometry.GeometryRules)
        self.assertIs(geometry.geometry_for_hw(geo), geo)
        self.assertEqual(geometry.validate_geometry(hw), geo)

        self.assertEqual(geo.tile_m, hw.tile_m)
        self.assertEqual(geo.tile_n, hw.tile_n)
        self.assertEqual(geo.tile_k, hw.tile_k)
        self.assertEqual(geo.simd_k, hw.simd_k)
        self.assertEqual(geo.lanes_n, hw.lanes_n)
        self.assertEqual(geo.dma_bus_width, hw.dma_bus_width)
        self.assertEqual(geo.dma_bytes, hw.dma_bus_width // 8)
        self.assertEqual(geo.num_engines, hw.num_engines)
        self.assertEqual(geo.align_bytes, LITENPU_ALIGN_BYTES)
        self.assertEqual(geo.align_bytes, common.LITENPU_ALIGN_BYTES)
        self.assertEqual(geo.pad64_min_stride, LITENPU_PAD64_MIN_STRIDE)
        self.assertEqual(geo.pad64_conflict_mod, LITENPU_PAD64_CONFLICT_MOD)
        self.assertEqual(geo.pad64_extra_bytes, LITENPU_PAD64_EXTRA_BYTES)
        self.assertEqual(geo.k_steps, hw.tile_k // hw.simd_k)
        self.assertEqual(geo.n_groups, hw.tile_n // hw.lanes_n)
        self.assertEqual(geo.w4_double_k, is_w4_double_k(hw))
        self.assertEqual(geo.group_sizes, tuple(LOWBIT_GROUP_SIZES))
        self.assertEqual(geo.lowbit_group_entry_bytes, LOWBIT_GROUP_ENTRY_BYTES)
        self.assertEqual(geo.lowbit_group_max_mult, LOWBIT_GROUP_MAX_MULT)
        self.assertEqual(geo.w4_ktile_weight_bytes, (geo.tile_n * geo.tile_k) // 2)
        self.assertEqual(
            geo.w4_group_header_bytes,
            align_up(LOWBIT_GROUP_ENTRY_BYTES * geo.tile_n, geo.dma_bytes),
        )
        cfg_roundtrip = geo.to_hw_config(HWFeature.FULL)
        self.assertEqual(
            (cfg_roundtrip.tile_m, cfg_roundtrip.tile_n, cfg_roundtrip.tile_k,
             cfg_roundtrip.simd_k, cfg_roundtrip.lanes_n, cfg_roundtrip.dma_bus_width,
             cfg_roundtrip.num_engines, cfg_roundtrip.features),
            (hw.tile_m, hw.tile_n, hw.tile_k, hw.simd_k, hw.lanes_n, hw.dma_bus_width,
             hw.num_engines, HWFeature.FULL),
        )

        # Alternate geometry constructors / aliases and common helper equivalence.
        geo_default = geometry.GeometryRules()
        self.assertEqual(geo_default, geo)
        geo_by_bytes = geometry.GeometryRules(dma_bytes=8)
        geo_by_width = geometry.GeometryRules(dma_bus_width=64)
        self.assertEqual(geo_by_bytes.dma_bus_width, 64)
        self.assertEqual(geo_by_bytes.dma_bytes, 8)
        self.assertEqual(geo_by_width, geo_by_bytes)
        self.assertIsInstance(geo_default, geometry.GeometryRules)

        custom_hw = HardwareConfig(
            tile_m=8, tile_n=16, tile_k=32, simd_k=4, lanes_n=8, dma_bus_width=64,
            features="FULL",
        )
        custom_hw.validate()
        custom_geo = geometry.geometry_for_hw(custom_hw)
        self.assertEqual((custom_geo.tile_m, custom_geo.tile_k, custom_geo.k_steps), (8, 32, 8))
        self.assertEqual(custom_geo.k_steps, 8)
        self.assertEqual(custom_geo.dma_bytes, 8)
        self.assertEqual(custom_geo.group_ktiles(64), 2)
        self.assertEqual(custom_geo.ktiles_per_group(64), 2)
        self.assertEqual(custom_geo.group_count(64, 32), 2)

        # Alignment helpers vs common helpers.
        for value in (0, 1, 63, 64, 65, 127, 128, 1023, 1024, 1536, 2048, 4096):
            self.assertEqual(geo.align(value), align_up(value, LITENPU_ALIGN_BYTES))
            self.assertEqual(geometry.align_bytes(value), align_up(value, LITENPU_ALIGN_BYTES))
            self.assertEqual(geo.needs_pad64(value), needs_anti_conflict_pad64(value))
            self.assertEqual(geometry.needs_pad64(value), needs_anti_conflict_pad64(value))
            self.assertEqual(geo.pad64_row_stride(value), anti_conflict_row_stride(value))
            self.assertEqual(geo.anti_conflict_row_stride(value), anti_conflict_row_stride(value))
            self.assertEqual(geometry.pad64_row_stride(value), anti_conflict_row_stride(value))
        self.assertTrue(geo.needs_pad64(1024))
        self.assertTrue(geo.needs_pad64(1536))
        self.assertFalse(geo.needs_pad64(512))
        self.assertEqual(geo.pad64_row_stride(1024), 1088)
        self.assertEqual(geo.pad64_row_stride(1536), 1600)
        self.assertEqual(geo.align_m(17), 32)
        self.assertEqual(geo.align_n(17), 32)
        self.assertEqual(geo.align_k(17), 32)
        self.assertEqual(geo.align_bytes_up(65), 128)

        # `row_stride` matches lowering `_tensor_root_stride` and common anti-conflict rule.
        for cols in (0, 1, 15, 16, 17, 64, 1024, 1536):
            for strided in (False, True):
                for pad64 in (False, True):
                    expected = lowering_passes._tensor_root_stride(
                        cols, hw.tile_n, strided, pad64
                    )
                    self.assertEqual(
                        geometry.tensor_root_stride(cols, hw.tile_n, strided, pad64),
                        expected,
                    )
                    self.assertEqual(
                        geo.row_stride(cols, strided=strided, pad64=pad64),
                        expected,
                    )
                    self.assertEqual(
                        geo.root_stride(cols, strided=strided, pad64=pad64),
                        expected,
                    )

        # W4 group / weight size rules and headers.
        self.assertEqual(geometry.w4_group_header_bytes(16, 16), 32)
        self.assertEqual(custom_geo.w4_group_header_bytes, 32)
        self.assertEqual(
            geometry.w4_group_header_bytes(16, 8),
            align_up(LOWBIT_GROUP_ENTRY_BYTES * 16, 8),
        )
        self.assertEqual(geo.validate_group_size(16), 16)
        self.assertEqual(geo.validate_group_size(128), 128)
        self.assertEqual(geo.validate_group_size(0, allow_zero=True), 0)
        self.assertEqual(geometry.validate_group_size(16, tile_k=16, w_dtype=DType.INT4), 16)
        self.assertEqual(
            geometry.validate_w4_group_size(16, geometry=geo, w_dtype="UINT4"),
            16,
        )
        self.assertEqual(geo.w4_ntile_weight_bytes(64), w4_ntile_weight_bytes(64, hw, 0))
        self.assertEqual(geo.w4_ntile_weight_bytes(64, 16), w4_ntile_weight_bytes(64, hw, 16))
        self.assertEqual(geo.w4_ntile_weight_bytes(64), 512)
        self.assertEqual(geo.w4_ntile_weight_bytes(64, 16), 640)
        self.assertEqual(geo.w4_ntile_weight_bytes(64, 32), w4_ntile_weight_bytes(64, hw, 32))
        self.assertEqual(
            custom_geo.w4_ntile_weight_bytes(64, 32),
            w4_ntile_weight_bytes(64, custom_hw, 32),
        )

        # Negative / edge validation errors.
        self._assert_raises_value_error(geo.w4_ntile_weight_bytes, 64, -1)
        self._assert_raises_value_error(geo.w4_ntile_weight_bytes, 0)
        self._assert_raises_value_error(geo.w4_ntile_weight_bytes, 17)
        self._assert_raises_value_error(geo.w4_ntile_weight_bytes, True)
        self._assert_raises_value_error(geo.w4_ntile_weight_bytes, 64, True)
        self._assert_raises_value_error(geo.w4_ntile_weight_bytes, 64, 1.5)
        self._assert_raises_value_error(geo.w4_ntile_weight_bytes, 64, 24)
        self._assert_raises_value_error(
            geometry.validate_group_size, 0, tile_k=16, w_dtype="INT8", allow_zero=True
        )
        self._assert_raises_value_error(
            geometry.validate_group_size, 0, tile_k=16, w_dtype=DType.INT8, allow_zero=True
        )
        self._assert_raises_value_error(
            geometry.validate_group_size, 0, tile_k=16, w_dtype=DType.UINT8, allow_zero=True
        )
        self._assert_raises_value_error(geometry.validate_group_size, 0, tile_k=16)
        self._assert_raises_value_error(geometry.validate_group_size, 24, tile_k=16)
        self._assert_raises_value_error(geometry.validate_group_size, -16, tile_k=16)
        self._assert_raises_value_error(geometry.validate_group_size, True, tile_k=16)
        self._assert_raises_value_error(geometry.validate_group_size, 16.5, tile_k=16)
        self._assert_raises_value_error(geometry.validate_group_size, 16, tile_k=0)
        self._assert_raises_value_error(geometry.validate_group_size, 16, tile_k=True)
        self._assert_raises_value_error(geometry.validate_group_size, 16, tile_k=16, w_dtype="NOPE")
        # group_size 16 is not a multiple of tile_k=32.
        self._assert_raises_value_error(custom_geo.validate_group_size, 16)
        self._assert_raises_value_error(custom_geo.w4_ntile_weight_bytes, 64, 16)
        self._assert_raises_value_error(geo.group_count, -1, 16)
        self._assert_raises_value_error(geo.align, 16, alignment=0)
        self._assert_raises_value_error(geometry.w4_group_header_bytes, 0, 16)
        self._assert_raises_value_error(geometry.w4_group_header_bytes, 16, 0)
        self._assert_raises_value_error(geometry.tensor_root_stride, 16, 0)
        self._assert_raises_value_error(geometry.GeometryRules, dma_bus_width=128, dma_bytes=8)
        self._assert_raises_value_error(geometry.GeometryRules, tile_m=0)
        self._assert_raises_value_error(geometry.GeometryRules, tile_n=-16)
        self._assert_raises_value_error(geometry.GeometryRules, tile_k=0)
        self._assert_raises_value_error(geometry.GeometryRules, simd_k=0)
        self._assert_raises_value_error(geometry.GeometryRules, lanes_n=0)
        self._assert_raises_value_error(geometry.GeometryRules, align_bytes=0)
        self._assert_raises_value_error(geometry.GeometryRules, pad64_min_stride=0)
        self._assert_raises_value_error(geometry.GeometryRules, pad64_conflict_mod=0)
        self._assert_raises_value_error(geometry.GeometryRules, pad64_extra_bytes=-1)
        # Invalid combinations rejected by shared HardwareConfig.validate().
        self._assert_raises_value_error(geometry.GeometryRules, tile_k=15, simd_k=8)
        self._assert_raises_value_error(geometry.GeometryRules, tile_n=15, lanes_n=8)
        self._assert_raises_value_error(geometry.GeometryRules, dma_bus_width=48)
        with self.assertRaises(TypeError):
            geometry.geometry_for_hw(object())  # type: ignore[arg-type]

    def test_02_geometry_matches_rtl_csr_defs_and_c_headers(self) -> None:
        # Read-only RTL reference consumes generated/common constants; verify values match.
        from litenpu.core import csr_defs  # noqa: WPS433

        self.assertIs(csr_defs.HardwareConfig, HardwareConfig)
        self.assertIs(csr_defs.DType, DType)
        self.assertEqual(csr_defs.CMDQ_DEFAULT_RING_ORDER, common.CMDQ_DEFAULT_RING_ORDER)
        self.assertEqual(csr_defs.LITENPU_DMA_TIMEOUT_DEFAULT, common.LITENPU_DMA_TIMEOUT_DEFAULT)
        hw = HardwareConfig()
        self.assertEqual(csr_defs.compute_engine_topology_word(hw), hw.topology_info_word)
        self.assertEqual(
            csr_defs.compute_engine_topology_word(hw),
            common.pack_topology_info(
                mem_is_device_local=hw.mem_is_device_local,
                phys_addr_bits=hw.phys_addr_width,
                cmdq_fifo_depth=hw.cmdq_fifo_depth,
                max_ring_order=hw.max_ring_order,
                onchip_kb=hw.onchip_arena_kb,
            ),
        )
        self.assertEqual(
            csr_defs.compute_engine_topology_word(hw, cmdq_depth=64),
            common.pack_topology_info(
                mem_is_device_local=hw.mem_is_device_local,
                phys_addr_bits=hw.phys_addr_width,
                cmdq_fifo_depth=64,
                max_ring_order=hw.max_ring_order,
                onchip_kb=hw.onchip_arena_kb,
            ),
        )
        # `core/csr_defs.py` imports these constants from common (AST read-only assertion).
        tree = ast.parse(
            (_REPO_ROOT / "core" / "csr_defs.py").read_text(encoding="utf-8"),
            filename="core/csr_defs.py",
        )
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in ("litenpu.common", "common"):
                imported.update(alias.name for alias in node.names)
        for symbol in ("CMDQ_DEFAULT_RING_ORDER", "DType", "HardwareConfig",
                       "LITENPU_DMA_TIMEOUT_DEFAULT", "pack_topology_info"):
            self.assertIn(symbol, imported)

        # Generated C header constants match geometry rules / common constants.
        geo = geometry.geometry_for_hw(hw)
        defaults = self.spec["geometry"]["defaults"]
        constraints = self.spec["geometry"]["constraints"]
        lines = [
            "#include <stdint.h>",
            '#include "litenpu_capability_gen.h"',
            '#include "litenpu_package.h"',
            '#include "litenpu_plan.h"',
            '#include "litenpu_abi.h"',
            "",
        ]
        gen_checks = {
            "LITENPU_DEFAULT_TILE_M": geo.tile_m,
            "LITENPU_DEFAULT_TILE_N": geo.tile_n,
            "LITENPU_DEFAULT_TILE_K": geo.tile_k,
            "LITENPU_DEFAULT_SIMD_K": geo.simd_k,
            "LITENPU_DEFAULT_LANES_N": geo.lanes_n,
            "LITENPU_DEFAULT_DMA_BUS_WIDTH": geo.dma_bus_width,
            "LITENPU_DEFAULT_DMA_BYTES": geo.dma_bytes,
            "LITENPU_DEFAULT_NUM_ENGINES": geo.num_engines,
            "LITENPU_ALIGN_BYTES": LITENPU_ALIGN_BYTES,
            "LITENPU_PHYS_ADDR_BITS": common.PHYS_ADDR_BITS,
            "LITENPU_DMA_TIMEOUT_DEFAULT": common.LITENPU_DMA_TIMEOUT_DEFAULT,
            "LITENPU_PAD64_MIN_STRIDE": LITENPU_PAD64_MIN_STRIDE,
            "LITENPU_PAD64_CONFLICT_MOD": LITENPU_PAD64_CONFLICT_MOD,
            "LITENPU_PAD64_EXTRA_BYTES": LITENPU_PAD64_EXTRA_BYTES,
            "LITENPU_CMDQ_MIN_RING_ORDER": common.CMDQ_MIN_RING_ORDER,
            "LITENPU_CMDQ_MAX_RING_ORDER": common.CMDQ_MAX_RING_ORDER,
            "LITENPU_CMDQ_DEFAULT_RING_ORDER": common.CMDQ_DEFAULT_RING_ORDER,
            "LITENPU_LOWBIT_GROUP_ENTRY_BYTES": LOWBIT_GROUP_ENTRY_BYTES,
            "LITENPU_LOWBIT_GROUP_MAX_MULT": LOWBIT_GROUP_MAX_MULT,
            "LITENPU_WIN_GRP_KT_SHIFT_OFF": common.LOWBIT_WIN_GRP_KT_SHIFT_OFF,
            "LITENPU_WIN_GRP_KT_SHIFT_MASK": common.LOWBIT_WIN_GRP_KT_SHIFT_MASK,
            "LITENPU_DEFAULT_NORM_MAX_ROW_BYTES": hw.norm_max_row_bytes,
            "LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES": hw.resize_max_pixel_bytes,
            "LITENPU_HW_DESC_BYTES": 64,
            "LITENPU_HW_DESC_WORDS": 16,
            "LITENPU_LUT_BYTES": 256,
            "LITENPU_PKG_MAGIC": LITENPU_PKG_MAGIC,
            "LITENPU_PKG_ABI_VERSION": LITENPU_PKG_ABI_VERSION,
            "LITENPU_CHANNEL_EPILOGUE_BYTES": 12,
            "LITENPU_DMA_BUS_WIDTH_MIN": min(constraints["dma_bus_widths"]),
            "LITENPU_DMA_BUS_WIDTH_MAX": max(constraints["dma_bus_widths"]),
            "LITENPU_PHYS_ADDR_BITS_MIN": constraints["phys_addr_bits_range"][0],
            "LITENPU_PHYS_ADDR_BITS_MAX": constraints["phys_addr_bits_range"][1],
            "LITENPU_ONCHIP_ARENA_KB_MAX": constraints["onchip_arena_kb_max"],
            "LITENPU_CMDQ_FIFO_DEPTH_MIN": constraints["cmdq_fifo_depth_range"][0],
            "LITENPU_CMDQ_FIFO_DEPTH_MAX": constraints["cmdq_fifo_depth_range"][1],
            "LITENPU_CMDQ_MAX_RING_ORDER_LIMIT": constraints["cmdq_max_ring_order_limit"],
            "LITENPU_NORM_MAX_ROW_BYTES_MIN": constraints["norm_max_row_bytes_range"][0],
            "LITENPU_NORM_MAX_ROW_BYTES_MAX": constraints["norm_max_row_bytes_range"][1],
            "LITENPU_RESIZE_MAX_PIXEL_BYTES_MIN": constraints["resize_max_pixel_bytes_range"][0],
            "LITENPU_RESIZE_MAX_PIXEL_BYTES_MAX": constraints["resize_max_pixel_bytes_range"][1],
        }
        for idx, (macro, value) in enumerate(gen_checks.items()):
            lines.append(
                f'_Static_assert({macro} == {int(value)}u, "{macro} mismatch");'
            )
        # v6-only package ABI + shared epilogue layout (no legacy v5 package structs/macros).
        lines.extend([
            '_Static_assert(LITENPU_PKG_ABI_VERSION == 6u, "pkg abi v6");',
            '#if defined(LITENPU_PKG_ABI_VERSION_MIN)',
            '#error "legacy LITENPU_PKG_ABI_VERSION_MIN must not be defined"',
            '#endif',
            '_Static_assert(LP_PKG_V6_ABI_VERSION == LITENPU_PKG_ABI_VERSION, "plan pkg abi agrees");',
            '_Static_assert(LP_PKG_V6_MAGIC == LITENPU_PKG_MAGIC, "plan pkg magic agrees");',
            '_Static_assert(sizeof(lp_pkg_v6_header_t) == 128u, "v6 header bytes");',
            '_Static_assert(sizeof(litenpu_channel_epilogue_t) == LITENPU_CHANNEL_EPILOGUE_BYTES, "epi");',
            "int litenpu_phase2_geometry_c_probe(void) { return 0; }",
        ])
        self._compile_c_probe(
            "geometry_c_header_probe",
            "\n".join(lines) + "\n",
            [
                f"-I{get_driver_include_dir()}",
                f"-I{get_driver_internal_include_dir()}",
                f"-I{_REPO_ROOT / 'software' / 'include'}",
            ],
        )
        self.assertEqual(defaults["tile_m"], geo.tile_m)

    # 3. Capabilities ------------------------------------------------------------------------------

    def test_03_feature_bits_presets_and_helpers_match_common_and_headers(self) -> None:
        self.assertIs(capabilities.Feature, HWFeature)
        expected_bits = {
            "CORE_BASE": HWFeature.CORE_BASE,
            "POINTWISE": HWFeature.POINTWISE,
            "SPATIAL2D": HWFeature.SPATIAL2D,
            "TRANSFORMER": HWFeature.TRANSFORMER,
            "LOWBIT": HWFeature.LOWBIT,
        }
        self.assertEqual({b.name: b.feature for b in capabilities.FEATURE_BITS}, expected_bits)
        self.assertEqual(
            dict(capabilities.FEATURE_BIT_MASKS),
            {k: int(v) for k, v in expected_bits.items()},
        )
        self.assertEqual(set(capabilities.FEATURE_BITS_BY_NAME), set(expected_bits))
        self.assertIsInstance(capabilities.FEATURE_BIT_MASKS, MappingProxyType)
        expected_presets = {
            "CORE_BASE": HWFeature.CORE_BASE,
            "CNN": HWFeature.CNN,
            "SEQ_TF": HWFeature.SEQ_TF,
            "VIT": HWFeature.VIT,
            "FULL": HWFeature.FULL,
        }
        self.assertEqual({p.name: p.features for p in capabilities.FEATURE_PRESETS}, expected_presets)
        self.assertEqual(
            dict(capabilities.FEATURE_PRESET_MASKS),
            {k: int(v) for k, v in expected_presets.items()},
        )
        self.assertEqual(
            {p.mask: p.name for p in capabilities.FEATURE_PRESETS},
            {int(v): k for k, v in expected_presets.items()},
        )
        for name, feat in expected_presets.items():
            self.assertEqual(capabilities.feature_preset(name), feat)
            self.assertEqual(capabilities.feature_preset(name.lower()), feat)
        self._assert_raises_value_error(capabilities.feature_preset, "NOPE")

        # Spec-driven feature table consistency.
        spec_feats = self.spec["features"]
        self.assertEqual(spec_feats["core_base"], int(HWFeature.CORE_BASE))
        for name, val in spec_feats["bits"].items():
            self.assertEqual(int(HWFeature[name]), int(val))
            self.assertEqual(int(_contract_gen.FEATURE_BITS[name]), int(val))
        for name, members in spec_feats["presets"].items():
            mask = 0
            for member in members:
                mask |= spec_feats["bits"][member]
            self.assertEqual(int(HWFeature[name]), mask)
            self.assertEqual(int(_contract_gen.FEATURE_PRESETS[name]), mask)
            self.assertEqual(int(capabilities.FEATURE_PRESET_MASKS[name]), mask)

        # Parsing/formatting/predicate helpers.
        self.assertEqual(capabilities.parse_features("CNN"), HWFeature.CNN)
        self.assertEqual(capabilities.format_features(HWFeature.FULL), "FULL")
        self.assertEqual(capabilities.format_features(HWFeature.CNN | HWFeature.LOWBIT),
                         "POINTWISE+SPATIAL2D+LOWBIT")
        self.assertEqual(capabilities.missing_features(HWFeature.FULL, "CNN"),
                         HWFeature.TRANSFORMER | HWFeature.LOWBIT)
        self.assertTrue(capabilities.has_feature("FULL", "TRANSFORMER"))
        self.assertFalse(capabilities.has_feature("CNN", "LOWBIT"))
        self.assertIs(capabilities.feature_enabled, capabilities.has_feature)
        self.assertEqual(
            capabilities.feature_bit_names(HWFeature.FULL),
            ("POINTWISE", "SPATIAL2D", "TRANSFORMER", "LOWBIT"),
        )
        self.assertEqual(capabilities.feature_bit_names(HWFeature.CORE_BASE), ())
        self.assertTrue(capabilities.core_base_only("CORE_BASE"))
        self.assertTrue(capabilities.is_core_base_only(HWFeature.CORE_BASE))
        self.assertFalse(capabilities.core_base_only("CNN"))
        self.assertEqual(capabilities.validate_hw_features("CNN"), HWFeature.CNN)
        self.assertEqual(
            capabilities.validate_hw_features(hw_config=HardwareConfig(features="FULL"),
                                              required="TRANSFORMER"),
            HWFeature.FULL,
        )
        self._assert_raises_value_error(capabilities.validate_hw_features, "CNN", "TRANSFORMER")
        self._assert_raises_value_error(capabilities.validate_required_features, "LOWBIT", "CNN")
        with self.assertRaises(TypeError):
            capabilities.validate_hw_features(None)
        with self.assertRaises(TypeError):
            capabilities.validate_hw_features(True)
        with self.assertRaises(TypeError):
            capabilities.has_feature("CNN", True)
        self._assert_raises_value_error(capabilities.missing_features, HWFeature.FULL, True)

        self.assertTrue(capabilities.w4_hw_supported("FULL"))
        self.assertFalse(capabilities.w4_hw_supported("CNN"))
        self.assertIs(capabilities.lowbit_hw_supported, capabilities.w4_hw_supported)
        self.assertTrue(capabilities.w4_hw_available(HardwareConfig(features="FULL")))
        self.assertFalse(capabilities.w4_hw_available("CNN"))
        self.assertIsNone(capabilities.w4_fallback_reason("FULL"))
        self.assertEqual(capabilities.w4_fallback_reason("CNN"), "missing_hw_feature:LOWBIT")
        odd_w4 = HardwareConfig(tile_k=15, simd_k=5, features="FULL")
        self.assertEqual(capabilities.w4_fallback_reason("FULL", odd_w4),
                         "lowbit_requires_even_tile_k")
        self.assertFalse(capabilities.w4_hw_available(odd_w4))
        self.assertEqual(
            capabilities.supported_dtypes_for_features("CNN"),
            HardwareConfig(features="CNN").supported_dtypes,
        )
        self.assertTrue(capabilities.dtype_supported(DType.INT8, "CORE_BASE"))
        self.assertTrue(capabilities.dtype_supported("INT4", "FULL"))
        self.assertFalse(capabilities.dtype_supported("INT4", "CNN"))
        self.assertFalse(capabilities.is_w4_dtype("INT8"))
        self.assertTrue(capabilities.is_w4_dtype("INT4"))
        self.assertTrue(capabilities.is_w4_dtype("UINT4"))
        self._assert_raises_value_error(capabilities.is_w4_dtype, 999)
        self._assert_raises_value_error(capabilities.dtype_supported, True, "FULL")

    def test_04_operator_and_fusion_rules_match_lowering_predicates(self) -> None:
        # Every OpType has exactly one capability table entry.
        self.assertEqual(set(capabilities.OPERATOR_CAPABILITIES), set(OpType))
        self.assertEqual(set(capabilities.OPERATOR_REQUIREMENTS), set(OpType))
        self.assertIsInstance(capabilities.OPERATOR_CAPABILITIES, MappingProxyType)
        self.assertIsInstance(capabilities.OPERATOR_REQUIREMENTS, MappingProxyType)
        cap = capabilities.operator_capability(OpType.GEMM)
        self.assertIs(capabilities.operator_capability("gemm"), cap)
        self.assertIs(capabilities.operator_capability(int(OpType.GEMM)), cap)
        self.assertEqual(cap.op_name, "GEMM")
        self.assertEqual(cap.cpu_only, not cap.hw_capable)
        self._assert_raises_value_error(capabilities.operator_capability, "NO_SUCH_OP")
        with self.assertRaises(TypeError):
            capabilities.operator_capability(None)  # type: ignore[arg-type]
        for bad in (True, 0xFFFF, "0xFFFF"):
            with self.assertRaises(ValueError):
                capabilities.operator_capability(bad)

        # CORE_BASE: base GEMM/CONV2D (ReLU/Clip are epilogue ActType choices needing no extra feature);
        # Add/Mul/LUT_ACT require POINTWISE, matching lowering gating.
        for op in (OpType.GEMM, OpType.CONV2D):
            self.assertEqual(capabilities.required_feature_for_op(op), HWFeature.CORE_BASE)
            self.assertTrue(capabilities.operator_supported(op, "CORE_BASE"))
            self.assertEqual(capabilities.validate_operator_features(op, "CORE_BASE"),
                             HWFeature.CORE_BASE)
        self.assertEqual(capabilities.required_feature_for_op(OpType.ELEMWISE_ADD),
                         HWFeature.POINTWISE)
        self.assertEqual(capabilities.required_feature_for_op(OpType.ELEMWISE_MUL),
                         HWFeature.POINTWISE)
        self.assertEqual(capabilities.required_feature_for_op(OpType.LUT_ACT),
                         HWFeature.POINTWISE)
        self.assertFalse(capabilities.operator_supported(OpType.ELEMWISE_ADD, "CORE_BASE"))
        self.assertTrue(capabilities.operator_supported(OpType.ELEMWISE_ADD, "POINTWISE"))
        self.assertFalse(capabilities.operator_supported(OpType.ELEMWISE_MUL, "CORE_BASE"))
        self.assertTrue(capabilities.operator_supported(OpType.ELEMWISE_MUL, "POINTWISE"))

        # Compare linear modifiers with `lowering_passes._linear_needs_pointwise`.
        linear_cases = [
            dict(),
            dict(in_dtype=DType.UINT8),
            dict(w_dtype=DType.UINT8),
            dict(out_dtype=DType.UINT8),
            dict(fused_lut=True),
            dict(fused_lut=True, pre_lut_dtype=DType.UINT8),
            dict(asym_w_zp=True),
            dict(w_dtype=DType.INT4),
            dict(w_dtype=DType.INT4, asym_w_zp=True),
            dict(w_dtype=DType.UINT4, in_dtype=DType.UINT8),
            dict(fused_lut=True, w_dtype=DType.INT4),
        ]
        for op in (OpType.GEMM, OpType.CONV2D):
            for kw in linear_cases:
                with self.subTest(op=op.name, kw=kw):
                    w4 = kw.get("w_dtype") in (DType.INT4, DType.UINT4)
                    layer = LayerIR(
                        name="lin",
                        op_type=op,
                        inputs=["x"],
                        output="y",
                        in_dtype=kw.get("in_dtype", DType.INT8),
                        w_dtype=kw.get("w_dtype", DType.INT8),
                        out_dtype=kw.get("out_dtype", DType.INT8),
                        fused_lut=kw.get("fused_lut", False),
                        pre_lut_dtype=kw.get("pre_lut_dtype"),
                        w_zp_s8=(
                            np.array([1], dtype=np.int8) if kw.get("asym_w_zp") else None
                        ),
                    )
                    predicts_pw = lowering_passes._linear_needs_pointwise(layer)
                    req = capabilities.required_feature_for_op(op, **kw)
                    self.assertEqual(bool(req & HWFeature.POINTWISE), predicts_pw)
                    if w4:
                        self.assertTrue(bool(req & HWFeature.LOWBIT))
                    if kw.get("in_dtype") == DType.UINT8 or kw.get("w_dtype") == DType.UINT8 or kw.get("out_dtype") == DType.UINT8 or kw.get("fused_lut"):
                        self.assertTrue(bool(req & HWFeature.POINTWISE))
                    self.assertEqual(capabilities.required_features_for_layer(layer), req)

        # SPATIAL2D conv spatial im2col / depthwise / pooling capability and wrappers.
        cfg_cnn = HardwareConfig(features="CNN")
        cfg_pw = HardwareConfig(features="POINTWISE")
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.CONV2D, spatial_im2col=True),
            HWFeature.SPATIAL2D,
        )
        self.assertFalse(capabilities.operator_supported(
            OpType.CONV2D, "POINTWISE", spatial_im2col=True))
        self.assertTrue(capabilities.operator_supported(
            OpType.CONV2D, "CNN", spatial_im2col=True))
        conv_layer = LayerIR(
            name="conv", op_type=OpType.CONV2D, inputs=["x"], output="y",
            kernel_shape=(3, 3), strides=(1, 1), pads=(1, 1, 1, 1),
            in_c=16, in_h=5, in_w=5, out_c=16, out_h=5, out_w=5,
        )
        self.assertTrue(lowering_passes._conv_can_use_spatial_im2col(conv_layer, False, cfg_cnn))
        self.assertFalse(lowering_passes._conv_can_use_spatial_im2col(conv_layer, False, cfg_pw))
        self.assertTrue(lowering_passes._conv_can_use_spatial_im2col(
            conv_layer, False, HardwareConfig(features="SPATIAL2D")))
        for op in (OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D,
                   OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D):
            req = capabilities.required_feature_for_op(op)
            self.assertTrue(bool(req & HWFeature.SPATIAL2D))
            self.assertTrue(capabilities.operator_supported(op, "SPATIAL2D"))
            self.assertFalse(capabilities.operator_supported(op, "POINTWISE"))
        dw_layer = LayerIR(
            name="dw", op_type=OpType.DEPTHWISE_CONV2D, inputs=["x"], output="y",
            kernel_shape=(3, 3), strides=(1, 1), pads=(1, 1, 1, 1),
            in_c=16, in_h=5, in_w=5, out_c=16, out_h=5, out_w=5,
        )
        self.assertTrue(lowering_passes._spatial_dw_or_pool_can_hw(dw_layer, False, cfg_cnn))
        self.assertFalse(lowering_passes._spatial_dw_or_pool_can_hw(dw_layer, False, cfg_pw))
        pool_layer = LayerIR(
            name="pool", op_type=OpType.MAXPOOL2D, inputs=["x"], output="y",
            kernel_shape=(2, 2), strides=(2, 2), pads=(0, 0, 0, 0),
            in_c=16, in_h=4, in_w=4, out_c=16, out_h=2, out_w=2,
        )
        self.assertTrue(lowering_passes._spatial_dw_or_pool_can_hw(pool_layer, False, cfg_cnn))
        self.assertFalse(lowering_passes._spatial_dw_or_pool_can_hw(pool_layer, False, cfg_pw))

        # TRANSFORMER: BMM / transpose / softmax / norm capability + lowering wrappers.
        cfg_seq_tf = HardwareConfig(features="SEQ_TF")
        cfg_tf = HardwareConfig(features="TRANSFORMER")
        cfg_po = HardwareConfig(features="POINTWISE")
        bmm_layer = LayerIR(
            name="bmm", op_type=OpType.BATCHED_MATMUL, inputs=["a", "b"], output="y",
            in_c=16, out_c=16, in_h=1, in_w=1, out_h=1, out_w=1,
            batch_count=1, in_dtype=DType.INT8, in2_dtype=DType.INT8, out_dtype=DType.INT8,
        )
        self.assertEqual(capabilities.required_feature_for_op(OpType.BATCHED_MATMUL),
                         HWFeature.TRANSFORMER)
        self.assertTrue(capabilities.operator_supported(OpType.BATCHED_MATMUL, "SEQ_TF"))
        self.assertFalse(capabilities.operator_supported(OpType.BATCHED_MATMUL, "CNN"))
        self.assertTrue(lowering_passes._bmm_can_hw(bmm_layer, False, False, cfg_seq_tf))
        self.assertFalse(lowering_passes._bmm_can_hw(bmm_layer, False, False, cfg_cnn))
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.BATCHED_MATMUL, in_dtype=DType.UINT8),
            HWFeature.TRANSFORMER | HWFeature.POINTWISE,
        )
        bmm_u8 = LayerIR(
            name="bmm_u8", op_type=OpType.BATCHED_MATMUL, inputs=["a", "b"], output="y",
            in_c=16, out_c=16, in_h=1, in_w=1, out_h=1, out_w=1,
            batch_count=1, in_dtype=DType.UINT8, in2_dtype=DType.INT8, out_dtype=DType.INT8,
        )
        self.assertFalse(lowering_passes._bmm_can_hw(bmm_u8, False, False, cfg_tf))
        self.assertTrue(lowering_passes._bmm_can_hw(bmm_u8, False, False, cfg_seq_tf))

        mat2d = LayerIR(
            name="t", op_type=OpType.TRANSPOSE_2D, inputs=["x"], output="y",
            transpose_subop=TRANSPOSE_SUBOP_MAT2D, in_c=16, out_c=16,
            in_h=1, in_w=1, out_h=1, out_w=1, batch_count=1,
        )
        swap_mid = LayerIR(
            name="ts", op_type=OpType.TRANSPOSE_2D, inputs=["x"], output="y",
            transpose_subop=TRANSPOSE_SUBOP_SWAP_MID, in_c=16, out_c=16,
            in_h=1, in_w=1, out_h=1, out_w=1, batch_count=1,
        )
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.TRANSPOSE_2D, transpose_subop=TRANSPOSE_SUBOP_MAT2D),
            HWFeature.TRANSFORMER,
        )
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.TRANSPOSE_2D, transpose_subop=TRANSPOSE_SUBOP_SWAP_MID),
            HWFeature.POINTWISE,
        )
        self.assertTrue(capabilities.operator_supported(
            OpType.TRANSPOSE_2D, "SEQ_TF", transpose_subop=TRANSPOSE_SUBOP_MAT2D))
        self.assertFalse(capabilities.operator_supported(
            OpType.TRANSPOSE_2D, "POINTWISE", transpose_subop=TRANSPOSE_SUBOP_MAT2D))
        self.assertTrue(capabilities.operator_supported(
            OpType.TRANSPOSE_2D, "POINTWISE", transpose_subop=TRANSPOSE_SUBOP_SWAP_MID))
        self.assertFalse(capabilities.operator_supported(
            OpType.TRANSPOSE_2D, "TRANSFORMER", transpose_subop=TRANSPOSE_SUBOP_SWAP_MID))
        self.assertTrue(lowering_passes._transpose_can_hw(mat2d, False, False, cfg_seq_tf))
        self.assertFalse(lowering_passes._transpose_can_hw(mat2d, False, False, cfg_cnn))
        self.assertTrue(lowering_passes._transpose_can_hw(swap_mid, False, False, cfg_po))
        self.assertFalse(lowering_passes._transpose_can_hw(swap_mid, False, False, cfg_tf))
        self._assert_raises_value_error(
            capabilities.required_feature_for_op, OpType.TRANSPOSE_2D, transpose_subop=99
        )

        # Norm/softmax and the explicit fused_lut unsupported contract.
        for op in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
            self.assertEqual(capabilities.required_feature_for_op(op), HWFeature.TRANSFORMER)
            self.assertEqual(
                capabilities.required_feature_for_op(op, in_dtype=DType.UINT8),
                HWFeature.TRANSFORMER | HWFeature.POINTWISE,
            )
            self.assertTrue(capabilities.operator_supported(op, "SEQ_TF"))
            self.assertFalse(capabilities.operator_supported(op, "CNN"))
            norm_layer = LayerIR(
                name="norm", op_type=op, inputs=["x"], output="y",
                in_c=16, out_c=16, in_dtype=DType.INT8, out_dtype=DType.INT8,
                in_h=1, in_w=1, out_h=1, out_w=1,
            )
            self.assertTrue(lowering_passes._norm_or_softmax_can_hw(
                norm_layer, False, False, cfg_seq_tf))
            self.assertFalse(lowering_passes._norm_or_softmax_can_hw(
                norm_layer, False, False, cfg_cnn))
            fused_layer = LayerIR(
                name="norm_fused", op_type=op, inputs=["x"], output="y",
                in_c=16, out_c=16, in_dtype=DType.INT8, out_dtype=DType.INT8,
                in_h=1, in_w=1, out_h=1, out_w=1, fused_lut=True,
            )
            self.assertIsNone(capabilities.required_feature_for_op(op, fused_lut=True))
            self.assertIsNone(capabilities.required_features_for_layer(fused_layer))
            for mask in ("SEQ_TF", "FULL"):
                self.assertFalse(capabilities.operator_supported(op, mask, fused_lut=True))
                with self.assertRaises(ValueError):
                    capabilities.validate_operator_features(op, mask, fused_lut=True)
            self.assertFalse(lowering_passes._norm_or_softmax_can_hw(
                fused_layer, False, False, HardwareConfig(features="FULL")))
        self.assertIsNone(capabilities.required_feature_for_op(
            OpType.TRANSPOSE_2D, fused_lut=True))
        self.assertFalse(capabilities.operator_supported(
            OpType.TRANSPOSE_2D, "FULL", fused_lut=True))

        # LOWBIT W4 / GROUP_QUANT modifiers and invalid combinations.
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.GEMM, w_dtype=DType.INT4),
            HWFeature.LOWBIT,
        )
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.CONV2D, w_dtype=DType.UINT4),
            HWFeature.LOWBIT,
        )
        self.assertTrue(capabilities.operator_supported(
            OpType.GEMM, "LOWBIT", w_dtype=DType.INT4))
        self.assertFalse(capabilities.operator_supported(
            OpType.GEMM, "CORE_BASE", w_dtype=DType.INT4))
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.GEMM, group_quant=True),
            HWFeature.LOWBIT,
        )
        self.assertEqual(
            capabilities.required_feature_for_op(
                OpType.GEMM, w_dtype=DType.INT4, group_size=16),
            HWFeature.LOWBIT,
        )
        self._assert_raises_value_error(
            capabilities.required_feature_for_op,
            OpType.GEMM, w_dtype=DType.INT8, group_quant=True,
        )
        self._assert_raises_value_error(
            capabilities.required_feature_for_op,
            OpType.GEMM, w_dtype=DType.INT8, group_size=16,
        )
        self._assert_raises_value_error(
            capabilities.required_feature_for_op, OpType.GEMM, group_size=24)
        self._assert_raises_value_error(
            capabilities.required_feature_for_op, OpType.GEMM, group_size=-1)
        self._assert_raises_value_error(
            capabilities.required_feature_for_op, OpType.GEMM, group_size=True)
        for op in (OpType.ELEMWISE_ADD, OpType.MAXPOOL2D, OpType.LAYERNORM):
            self.assertIsNone(capabilities.required_feature_for_op(
                op, w_dtype=DType.INT4))
            self.assertIsNone(capabilities.required_feature_for_op(
                op, group_quant=True))
        self.assertIsNone(capabilities.required_feature_for_op(
            OpType.ELEMWISE_ADD, spatial_im2col=True))
        with self.assertRaises(ValueError):
            capabilities.validate_operator_features(
                OpType.GEMM, "CORE_BASE", w_dtype=DType.INT4)
        with self.assertRaises(ValueError):
            capabilities.validate_operator_features(
                OpType.GEMM, "LOWBIT", group_size=16, w_dtype=DType.INT8)

        # W4 nonlinear accepted in lowering with LOWBIT; capabilities matches direct HW path.
        layer_w4 = LayerIR(
            name="lin_w4", op_type=OpType.GEMM, inputs=["x"], output="y",
            w_dtype=DType.INT4, in_dtype=DType.INT8, out_dtype=DType.INT8,
            group_size=16,
        )
        self.assertEqual(capabilities.required_features_for_layer(layer_w4), HWFeature.LOWBIT)
        self.assertTrue(lowering_passes._linear_needs_pointwise(layer_w4) is False)

        # CPU-only / metadata-only ops.
        cpu_only = {
            OpType.NOP, OpType.CONV_TRANSPOSE2D, OpType.QUANTIZE_INPUT,
            OpType.DEQUANTIZE_OUTPUT, OpType.FLATTEN_RESHAPE, OpType.ARGMAX,
            OpType.RESIZE_BILINEAR, OpType.DEPTH_TO_SPACE, OpType.GROUPNORM,
            OpType.REDUCE_OP, OpType.WHERE_SELECT, OpType.PRELU,
        }
        for op in cpu_only:
            cap_i = capabilities.operator_capability(op)
            self.assertFalse(cap_i.hw_capable, op.name)
            self.assertTrue(cap_i.cpu_only, op.name)
            self.assertIsNone(capabilities.OPERATOR_REQUIREMENTS[op], op.name)
            self.assertIsNone(capabilities.required_feature_for_op(op), op.name)
            self.assertFalse(capabilities.operator_supported(op, "FULL"), op.name)
            with self.assertRaises(ValueError):
                capabilities.validate_operator_features(op, "FULL")
        self.assertEqual(
            {op for op, req in capabilities.OPERATOR_REQUIREMENTS.items() if req is None},
            cpu_only,
        )

        # Fusion categories and layer flag requirements.
        expected_fusion = {
            capabilities.FusionCategory.FUSED_LUT: HWFeature.POINTWISE,
            capabilities.FusionCategory.SPATIAL_IM2COL: HWFeature.SPATIAL2D,
            capabilities.FusionCategory.LOWBIT_W4: HWFeature.LOWBIT,
            capabilities.FusionCategory.GROUP_QUANT: HWFeature.LOWBIT,
            capabilities.FusionCategory.BMM_DYN: HWFeature.TRANSFORMER,
            capabilities.FusionCategory.NORM_REDUCE: HWFeature.TRANSFORMER,
            capabilities.FusionCategory.TRANSPOSE_2D: HWFeature.TRANSFORMER,
            capabilities.FusionCategory.TRANSPOSE_SWAP_MID: HWFeature.POINTWISE,
            capabilities.FusionCategory.DMA_2D_OP: HWFeature.POINTWISE,
            capabilities.FusionCategory.POINTWISE_ELEMWISE: HWFeature.POINTWISE,
            capabilities.FusionCategory.ASYM_WEIGHT_ZP: HWFeature.POINTWISE,
        }
        self.assertEqual(set(capabilities.FUSION_REQUIREMENTS),
                         {cat.value for cat in expected_fusion})
        for cat, mask in expected_fusion.items():
            self.assertEqual(capabilities.required_feature_for_fusion(cat), mask)
            self.assertEqual(capabilities.required_feature_for_fusion(cat.value), mask)
        self._assert_raises_value_error(capabilities.required_feature_for_fusion, "NOPE")
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(LayerFlags.NONE),
            HWFeature.CORE_BASE,
        )
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(LayerFlags.FUSED_LUT),
            HWFeature.POINTWISE,
        )
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(LayerFlags.SPATIAL_IM2COL),
            HWFeature.SPATIAL2D,
        )
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(LayerFlags.GROUP_QUANT),
            HWFeature.LOWBIT,
        )
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(LayerFlags.ASYM_WEIGHT_ZP),
            HWFeature.POINTWISE,
        )
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(
                LayerFlags.FUSED_LUT | LayerFlags.SPATIAL_IM2COL | LayerFlags.GROUP_QUANT
            ),
            HWFeature.POINTWISE | HWFeature.SPATIAL2D | HWFeature.LOWBIT,
        )
        self._assert_raises_value_error(capabilities.required_feature_for_layer_flag, None)
        # Wrapper functions exist and agree with lowering predicates for representative layers.
        self.assertTrue(capabilities.linear_needs_pointwise(layer_w4) is False)
        self.assertTrue(capabilities.conv_can_use_spatial_im2col(conv_layer, False, cfg_cnn))
        self.assertTrue(capabilities.spatial_dw_or_pool_can_hw(dw_layer, False, cfg_cnn))
        self.assertTrue(capabilities.bmm_can_hw(bmm_layer, False, False, cfg_seq_tf))
        self.assertTrue(capabilities.transpose_can_hw(mat2d, False, False, cfg_seq_tf))
        self.assertTrue(capabilities.norm_or_softmax_can_hw(
            LayerIR(name="ln", op_type=OpType.LAYERNORM, inputs=["x"], output="y",
                    in_c=16, out_c=16, in_h=1, in_w=1, out_h=1, out_w=1),
            False, False, cfg_seq_tf,
        ))
        self.assertFalse(capabilities.norm_or_softmax_can_hw(
            LayerIR(name="ln_f", op_type=OpType.LAYERNORM, inputs=["x"], output="y",
                    in_c=16, out_c=16, in_h=1, in_w=1, out_h=1, out_w=1, fused_lut=True),
            False, False, HardwareConfig(features="FULL"),
        ))
        self.assertTrue(capabilities.gather_can_hw(
            LayerIR(name="g", op_type=OpType.GATHER, inputs=["x"], output="y",
                    in_c=16, out_c=16, in_h=1, in_w=1, out_h=1, out_w=1, vocab_rows=8),
            False, False, cfg_po,
        ))
        # `operator_supported(features=...)` keyword alias and default mask requirement.
        self.assertTrue(capabilities.operator_supported(
            OpType.GEMM, features="CORE_BASE"))
        with self.assertRaises(TypeError):
            capabilities.operator_supported(OpType.GEMM)

    # 4. Diagnostics -------------------------------------------------------------------------------

    def test_05_diagnostics_schema_v1_strict_serialization_and_roundtrip(self) -> None:
        self.assertEqual(diagnostics.SCHEMA_VERSION, 1)
        self.assertEqual(
            tuple(diagnostics.EXECUTION_CLASSES),
            ("pure_hw", "hybrid", "cpu_fallback", "unsupported"),
        )
        self.assertIs(diagnostics.DiagnosticClass, diagnostics.ExecutionClass)
        layer = diagnostics.LayerDiagnostic(
            layer_name="conv0",
            layer_index=0,
            op_type=OpType.CONV2D,
            exec_class=diagnostics.ExecutionClass.PURE_HW,
            reason_code="hw_accelerated",
            reason="single TileEngine segment",
            fallback_reason=None,
            logical_ops=100,
            effective_ops=80,
            padded_ops=120,
            steps=1,
            hw_submissions=1,
            pure_hw_single_seg=True,
        )
        self.assertEqual(layer.validate(), None)
        self.assertEqual(layer.name, "conv0")
        self.assertEqual(layer.index, 0)
        self.assertEqual(layer.layer_class, "pure_hw")
        self.assertEqual(layer.classification, "pure_hw")
        self.assertEqual(layer.code, "hw_accelerated")
        self.assertEqual(layer.op_type, "CONV2D")
        self.assertAlmostEqual(layer.effective_ratio, 0.8)
        self.assertAlmostEqual(layer.padded_ratio, 1.2)
        self.assertAlmostEqual(layer.padding_ratio, 1.2)
        self.assertAlmostEqual(layer.padded_to_effective_ratio, 1.5)

        data = layer.to_dict()
        expected_keys = {
            "layer_index", "layer_name", "op_type", "exec_class", "reason_code",
            "reason", "fallback_reason", "logical_ops", "effective_ops",
            "padded_ops", "steps", "hw_submissions", "pure_hw_single_seg",
        }
        self.assertEqual(set(data), expected_keys)
        for computed in (
            "effective_ratio", "padded_ratio", "padding_ratio",
            "padded_to_effective_ratio",
        ):
            self.assertNotIn(computed, data)
        self.assertEqual(diagnostics.LayerDiagnostic.from_dict(data).to_dict(), data)
        json_text = layer.to_json()
        self.assertEqual(json.loads(json_text), data)
        self.assertEqual(layer.to_json(), json_text)
        parsed_json = json.loads(layer.to_json(sort_keys=True))
        self.assertEqual(list(parsed_json.keys()), sorted(parsed_json.keys()))
        self.assertEqual(diagnostics.LayerDiagnostic.from_json(json_text).to_dict(), data)

        # Computed fields and unknown fields are rejected by `from_dict`.
        for key in (
            "effective_ratio", "padded_ratio", "padding_ratio",
            "padded_to_effective_ratio",
        ):
            payload = dict(data)
            payload[key] = 1.0
            with self.assertRaises(ValueError) as cm:
                diagnostics.LayerDiagnostic.from_dict(payload)
            self.assertIn("Computed", str(cm.exception))
        payload = dict(data)
        payload["unexpected"] = 1
        with self.assertRaises(ValueError):
            diagnostics.LayerDiagnostic.from_dict(payload)
        self._assert_raises_value_error(diagnostics.LayerDiagnostic.from_dict, [])
        self._assert_raises_value_error(diagnostics.LayerDiagnostic.from_json, "{bad")

        # Invalid field values/types are rejected by `validate` / `from_dict`.
        invalid_layer_payloads = [
            ("layer_index_negative", {"layer_index": -1}),
            ("layer_index_bool", {"layer_index": True}),
            ("layer_name_type", {"layer_name": 123}),
            ("exec_class_bad", {"exec_class": "bogus"}),
            ("reason_code_type", {"reason_code": 123}),
            ("reason_type", {"reason": 123}),
            ("fallback_reason_type", {"fallback_reason": 123}),
            ("logical_ops_negative", {"logical_ops": -1}),
            ("logical_ops_bool", {"logical_ops": True}),
            ("logical_ops_nan", {"logical_ops": float("nan")}),
            ("logical_ops_inf", {"logical_ops": math.inf}),
            ("effective_ops_negative", {"effective_ops": -0.5}),
            ("padded_ops_inf", {"padded_ops": math.inf}),
            ("steps_negative", {"steps": -1}),
            ("steps_bool", {"steps": True}),
            ("hw_submissions_negative", {"hw_submissions": -1}),
            ("pure_hw_single_seg_int", {"pure_hw_single_seg": 1}),
        ]
        for label, override in invalid_layer_payloads:
            with self.subTest(invalid_layer=label):
                bad = dict(data)
                bad.update(override)
                with self.assertRaises(ValueError):
                    diagnostics.LayerDiagnostic.from_dict(bad)
        with self.assertRaises(TypeError):
            diagnostics.LayerDiagnostic(extra_field=1)

        # Constructor aliases and normalization.
        alias = diagnostics.LayerDiagnostic(
            name="alias", index=2, classification=diagnostics.ExecutionClass.HYBRID,
            code="tail", op_type=0x12, logical_ops=10,
        )
        self.assertEqual((alias.layer_name, alias.layer_index, alias.exec_class,
                          alias.reason_code, alias.op_type, alias.effective_ops),
                         ("alias", 2, "hybrid", "tail", "MAXPOOL2D", 10))
        self.assertEqual(diagnostics.LayerDiagnostic(op_type="conv2d").op_type, "CONV2D")

        # Whole-graph schema v1, deterministic JSON, validation and summary.
        layers = [
            diagnostics.LayerDiagnostic(
                "a", layer_index=0, op_type=OpType.GEMM,
                exec_class=diagnostics.ExecutionClass.PURE_HW,
                logical_ops=100, effective_ops=100, padded_ops=120,
                steps=1, hw_submissions=1, pure_hw_single_seg=True,
            ),
            diagnostics.LayerDiagnostic(
                "b", layer_index=1, op_type=OpType.CONV2D,
                exec_class=diagnostics.ExecutionClass.HYBRID,
                reason_code="tail_cpu", reason="tail rows on CPU",
                fallback_reason="tail_pad", logical_ops=200, effective_ops=150,
                padded_ops=300, steps=2, hw_submissions=2,
                pure_hw_single_seg=False,
            ),
            diagnostics.LayerDiagnostic(
                "c", layer_index=2, op_type=OpType.ARGMAX,
                exec_class=diagnostics.ExecutionClass.CPU_FALLBACK,
                reason_code="cpu_only", reason="no hardware op",
                fallback_reason="CPU fallback: ARGMAX", logical_ops=50,
                effective_ops=50, padded_ops=50, steps=0, hw_submissions=0,
                pure_hw_single_seg=False,
            ),
            diagnostics.LayerDiagnostic(
                "d", layer_index=3, op_type=OpType.CONV_TRANSPOSE2D,
                exec_class=diagnostics.ExecutionClass.UNSUPPORTED,
                reason_code="unsupported", reason="no direct HW path",
                fallback_reason=None, logical_ops=0, effective_ops=0, padded_ops=0,
                steps=0, hw_submissions=0, pure_hw_single_seg=False,
            ),
        ]
        cd = diagnostics.CompileDiagnostics.from_layers(layers, graph_name="graph")
        self.assertEqual(cd.schema_version, 1)
        self.assertEqual((cd.layer_count, cd.num_layers), (4, 4))
        self.assertEqual((cd.pure_hw_layers, cd.hybrid_layers, cd.cpu_fallback_layers,
                          cd.unsupported_layers, cd.fallback_layers), (1, 1, 1, 1, 3))
        self.assertEqual((cd.total_steps, cd.steps, cd.steps_total), (3, 3, 3))
        self.assertEqual((cd.total_hw_submissions, cd.hw_submissions), (3, 3))
        self.assertEqual((cd.logical_ops, cd.effective_ops, cd.padded_ops), (350, 300, 470))
        self.assertAlmostEqual(cd.effective_ratio, 300 / 350)
        self.assertAlmostEqual(cd.padded_ratio, 470 / 350)
        self.assertAlmostEqual(cd.padding_ratio, 470 / 350)
        self.assertAlmostEqual(cd.padded_to_effective_ratio, 470 / 300)
        self.assertFalse(cd.pure_hw_single_seg)
        self.assertFalse(cd.is_pure_hw_single_segment)

        summary = cd.summary()
        self.assertEqual(summary, diagnostics.summarize_layers(layers))
        self.assertEqual(summary["num_layers"], 4)
        self.assertEqual(summary["layer_count"], 4)
        self.assertEqual(summary["pure_hw_layers"], 1)
        self.assertEqual(summary["hybrid_layers"], 1)
        self.assertEqual(summary["cpu_fallback_layers"], 1)
        self.assertEqual(summary["unsupported_layers"], 1)
        self.assertEqual(summary["fallback_layers"], 3)
        self.assertEqual(summary["fallback_reason_layers"], 2)
        self.assertEqual(summary["logical_ops"], 350)
        self.assertEqual(summary["effective_ops"], 300)
        self.assertEqual(summary["padded_ops"], 470)
        self.assertAlmostEqual(summary["effective_ratio"], 300 / 350)
        self.assertAlmostEqual(summary["padded_ratio"], 470 / 350)
        self.assertAlmostEqual(summary["padding_ratio"], 470 / 350)
        self.assertAlmostEqual(summary["padded_to_effective_ratio"], 470 / 300)
        self.assertEqual((summary["steps"], summary["total_steps"]), (3, 3))
        self.assertEqual((summary["hw_submissions"], summary["total_hw_submissions"]), (3, 3))
        self.assertFalse(summary["pure_hw_single_seg"])

        cd_data = cd.to_dict()
        self.assertEqual(set(cd_data), {"schema_version", "graph_name", "layers", "pure_hw_single_seg"})
        self.assertEqual(cd_data["schema_version"], 1)
        self.assertFalse(cd_data["pure_hw_single_seg"])
        for layer_dict in cd_data["layers"]:
            self.assertEqual(set(layer_dict), expected_keys)
        cd_json = cd.to_json()
        self.assertEqual(json.loads(cd_json), cd_data)
        self.assertEqual(cd.to_json(), cd_json)
        self.assertEqual(diagnostics.CompileDiagnostics.from_dict(cd_data).to_dict(), cd_data)
        self.assertEqual(diagnostics.CompileDiagnostics.from_json(cd_json).to_dict(), cd_data)
        self.assertEqual(diagnostics.summarize_diagnostics(cd), summary)
        self.assertEqual(diagnostics.summarize_diagnostics(cd_data), summary)
        self.assertEqual(diagnostics.summarize_diagnostics(layers), summary)
        self.assertEqual(diagnostics.summarize_totals(cd), summary)
        self.assertEqual(diagnostics.summarize(cd_data), summary)
        self.assertEqual(diagnostics.validate_diagnostics(cd).to_dict(), cd_data)
        self.assertEqual(diagnostics.validate_diagnostics(cd_data).to_dict(), cd_data)
        with self.assertRaises(ValueError):
            diagnostics.validate_diagnostics({"schema_version": 2})
        with self.assertRaises(ValueError):
            diagnostics.validate_diagnostics([])  # type: ignore[arg-type]

        # Invalid whole-graph objects/dicts and computed/unknown keys rejected.
        for label, payload in (
            ("unknown_top", {**cd_data, "bogus": 1}),
            ("computed_top", {**cd_data, "effective_ratio": 0.5}),
            ("nested_computed", {**cd_data, "layers": [{**cd_data["layers"][0], "padded_ratio": 1.0}]}),
            ("nested_unknown", {**cd_data, "layers": [{**cd_data["layers"][0], "x": 1}]}),
            ("schema_zero", {**cd_data, "schema_version": 0}),
            ("schema_two", {**cd_data, "schema_version": 2}),
            ("schema_bool", {**cd_data, "schema_version": True}),
            ("graph_name_type", {**cd_data, "graph_name": 1}),
            ("flag_type", {**cd_data, "pure_hw_single_seg": 1}),
            ("layers_type", {**cd_data, "layers": "not-a-list"}),
            ("layer_type", {**cd_data, "layers": [5]}),
        ):
            with self.subTest(invalid_compile=label):
                with self.assertRaises(ValueError):
                    diagnostics.CompileDiagnostics.from_dict(payload)
        self._assert_raises_value_error(diagnostics.CompileDiagnostics.from_dict, [])
        self._assert_raises_value_error(diagnostics.CompileDiagnostics.from_json, "{bad")
        self._assert_raises_value_error(
            diagnostics.summarize_layers, [5]
        )
        self._assert_raises_value_error(
            diagnostics.CompileDiagnostics(schema_version=2).validate
        )
        self._assert_raises_value_error(
            diagnostics.CompileDiagnostics(layers=[5]).validate
        )

        # pure_hw_single_seg auto-detection and empty/zero-denominator safety.
        pure_layers = [
            diagnostics.LayerDiagnostic(
                "p0", layer_index=0, op_type=OpType.GEMM,
                exec_class=diagnostics.ExecutionClass.PURE_HW,
                logical_ops=0, effective_ops=0, padded_ops=0,
                steps=1, hw_submissions=1, pure_hw_single_seg=True,
            ),
            diagnostics.LayerDiagnostic(
                "p1", layer_index=1, op_type=OpType.CONV2D,
                exec_class=diagnostics.ExecutionClass.PURE_HW,
                logical_ops=0, effective_ops=0, padded_ops=0,
                steps=1, hw_submissions=1, pure_hw_single_seg=True,
            ),
        ]
        pure = diagnostics.CompileDiagnostics.from_layers(pure_layers, graph_name="pure")
        self.assertTrue(pure.pure_hw_single_seg)
        self.assertTrue(pure.is_pure_hw_single_segment)
        pure_summary = pure.summary()
        self.assertTrue(pure_summary["pure_hw_single_seg"])
        self.assertEqual(pure_summary["pure_hw_layers"], 2)
        self.assertEqual(pure_summary["fallback_layers"], 0)
        self.assertEqual(pure_summary["effective_ratio"], 0.0)
        self.assertEqual(pure_summary["padded_ratio"], 0.0)
        self.assertEqual(pure_summary["padded_to_effective_ratio"], 0.0)
        not_pure_layers = [
            pure_layers[0],
            diagnostics.LayerDiagnostic(
                "p2", layer_index=1, op_type=OpType.ELEMWISE_ADD,
                exec_class=diagnostics.ExecutionClass.HYBRID,
                reason_code="pointwise", fallback_reason="pointwise_cpu",
                logical_ops=10, effective_ops=5, padded_ops=10,
                steps=2, hw_submissions=1, pure_hw_single_seg=False,
            ),
        ]
        not_pure = diagnostics.CompileDiagnostics.from_layers(not_pure_layers)
        self.assertFalse(not_pure.pure_hw_single_seg)
        self.assertFalse(not_pure.summary()["pure_hw_single_seg"])
        self.assertEqual(not_pure.summary()["fallback_reason_layers"], 1)
        empty = diagnostics.CompileDiagnostics.from_layers([])
        self.assertFalse(empty.pure_hw_single_seg)
        self.assertFalse(empty.is_pure_hw_single_segment)
        empty_summary = empty.summary()
        self.assertEqual(empty_summary["num_layers"], 0)
        self.assertEqual(empty_summary["logical_ops"], 0)
        self.assertEqual(empty_summary["effective_ratio"], 0.0)
        self.assertFalse(empty_summary["pure_hw_single_seg"])
        one_flat_pure = diagnostics.CompileDiagnostics(layers=[
            diagnostics.LayerDiagnostic(
                "single", exec_class="PURE_HW", logical_ops=1,
                effective_ops=1, padded_ops=1, steps=1, hw_submissions=1,
                pure_hw_single_seg=False,
            )
        ])
        self.assertFalse(one_flat_pure.pure_hw_single_seg)
        self.assertFalse(one_flat_pure.summary()["pure_hw_single_seg"])
        explicit = diagnostics.CompileDiagnostics(pure_hw_single_seg=True)
        self.assertTrue(explicit.is_pure_hw_single_segment)
        self.assertTrue(explicit.summary()["pure_hw_single_seg"])

    # 5. Spec/generator single-source consistency --------------------------------------------------

    def test_06_spec_generator_single_source_and_tamper_gate(self) -> None:
        spec = self.spec
        self.assertEqual(spec["schema_version"], 1)
        self.assertEqual(gen_contracts.validate_spec(spec), None)
        self.assertEqual(gen_contracts.load_spec(), spec)

        # Generated Python constants derive directly from spec.
        feats = spec["features"]
        defaults = spec["geometry"]["defaults"]
        constraints = spec["geometry"]["constraints"]
        abi = spec["abi"]
        self.assertEqual(_contract_gen.CONTRACT_SCHEMA_VERSION, spec["schema_version"])
        self.assertEqual(_contract_gen.FEATURE_CORE_BASE, feats["core_base"])
        self.assertEqual(dict(_contract_gen.FEATURE_BITS), feats["bits"])
        for name, members in feats["presets"].items():
            mask = 0
            for member in members:
                mask |= feats["bits"][member]
            self.assertEqual(_contract_gen.FEATURE_PRESETS[name], mask)
            self.assertEqual(getattr(_contract_gen, f"HW_FEATURE_PRESET_{name}"), mask)
        for name, val in feats["bits"].items():
            self.assertEqual(getattr(_contract_gen, f"HW_FEATURE_{name}"), val)
        for key, val in defaults.items():
            if key == "lowbit_group_sizes":
                self.assertEqual(tuple(_contract_gen.LOWBIT_GROUP_SIZES), tuple(val))
            else:
                macro_name = {
                    "tile_m": "GEOMETRY_DEFAULT_TILE_M",
                    "tile_n": "GEOMETRY_DEFAULT_TILE_N",
                    "tile_k": "GEOMETRY_DEFAULT_TILE_K",
                    "simd_k": "GEOMETRY_DEFAULT_SIMD_K",
                    "lanes_n": "GEOMETRY_DEFAULT_LANES_N",
                    "dma_bus_width": "GEOMETRY_DEFAULT_DMA_BUS_WIDTH",
                    "num_engines": "GEOMETRY_DEFAULT_NUM_ENGINES",
                    "phys_addr_bits": "GEOMETRY_DEFAULT_PHYS_ADDR_BITS",
                    "align_bytes": "GEOMETRY_DEFAULT_ALIGN_BYTES",
                    "dma_timeout_default": "GEOMETRY_DEFAULT_DMA_TIMEOUT",
                    "cmdq_min_ring_order": "GEOMETRY_DEFAULT_CMDQ_MIN_RING_ORDER",
                    "cmdq_max_ring_order": "GEOMETRY_DEFAULT_CMDQ_MAX_RING_ORDER",
                    "cmdq_default_ring_order": "GEOMETRY_DEFAULT_CMDQ_DEFAULT_RING_ORDER",
                    "pad64_min_stride": "GEOMETRY_DEFAULT_PAD64_MIN_STRIDE",
                    "pad64_conflict_mod": "GEOMETRY_DEFAULT_PAD64_CONFLICT_MOD",
                    "pad64_extra_bytes": "GEOMETRY_DEFAULT_PAD64_EXTRA_BYTES",
                    "lowbit_group_entry_bytes": "GEOMETRY_DEFAULT_LOWBIT_GROUP_ENTRY_BYTES",
                    "lowbit_group_max_mult": "GEOMETRY_DEFAULT_LOWBIT_GROUP_MAX_MULT",
                    "lowbit_win_grp_kt_shift_off": "GEOMETRY_DEFAULT_LOWBIT_WIN_GRP_KT_SHIFT_OFF",
                    "lowbit_win_grp_kt_shift_mask": "GEOMETRY_DEFAULT_LOWBIT_WIN_GRP_KT_SHIFT_MASK",
                    "default_norm_max_row_bytes": "GEOMETRY_DEFAULT_NORM_MAX_ROW_BYTES",
                    "default_resize_max_pixel_bytes": "GEOMETRY_DEFAULT_RESIZE_MAX_PIXEL_BYTES",
                }[key]
                self.assertEqual(getattr(_contract_gen, macro_name), val)
        self.assertEqual(_contract_gen.GEOMETRY_DEFAULT_DMA_BYTES, defaults["dma_bus_width"] // 8)
        self.assertEqual(tuple(_contract_gen.DMA_BUS_WIDTHS), tuple(constraints["dma_bus_widths"]))
        self.assertEqual(_contract_gen.DMA_BUS_WIDTH_MIN, min(constraints["dma_bus_widths"]))
        self.assertEqual(_contract_gen.DMA_BUS_WIDTH_MAX, max(constraints["dma_bus_widths"]))
        self.assertEqual(tuple(_contract_gen.PHYS_ADDR_BITS_RANGE),
                         tuple(constraints["phys_addr_bits_range"]))
        self.assertEqual((_contract_gen.PHYS_ADDR_BITS_MIN, _contract_gen.PHYS_ADDR_BITS_MAX),
                         tuple(constraints["phys_addr_bits_range"]))
        self.assertEqual(_contract_gen.ONCHIP_ARENA_KB_MAX, constraints["onchip_arena_kb_max"])
        self.assertEqual(tuple(_contract_gen.CMDQ_FIFO_DEPTH_RANGE),
                         tuple(constraints["cmdq_fifo_depth_range"]))
        self.assertEqual((_contract_gen.CMDQ_FIFO_DEPTH_MIN, _contract_gen.CMDQ_FIFO_DEPTH_MAX),
                         tuple(constraints["cmdq_fifo_depth_range"]))
        self.assertEqual(_contract_gen.CMDQ_MAX_RING_ORDER_LIMIT,
                         constraints["cmdq_max_ring_order_limit"])
        self.assertEqual(tuple(_contract_gen.NORM_MAX_ROW_BYTES_RANGE),
                         tuple(constraints["norm_max_row_bytes_range"]))
        self.assertEqual((_contract_gen.NORM_MAX_ROW_BYTES_MIN, _contract_gen.NORM_MAX_ROW_BYTES_MAX),
                         tuple(constraints["norm_max_row_bytes_range"]))
        self.assertEqual(tuple(_contract_gen.RESIZE_MAX_PIXEL_BYTES_RANGE),
                         tuple(constraints["resize_max_pixel_bytes_range"]))
        self.assertEqual(
            (_contract_gen.RESIZE_MAX_PIXEL_BYTES_MIN, _contract_gen.RESIZE_MAX_PIXEL_BYTES_MAX),
            tuple(constraints["resize_max_pixel_bytes_range"]),
        )
        abi_attr_map = {
            "hw_abi_version": "HW_ABI_VERSION",
            "pkg_magic": "PKG_MAGIC",
            "pkg_abi_version": "PKG_ABI_VERSION",
            "channel_epilogue_bytes": "CHANNEL_EPILOGUE_BYTES",
            "hw_desc_bytes": "HW_DESC_BYTES",
            "hw_desc_words": "HW_DESC_WORDS",
            "lut_bytes": "LUT_BYTES",
            "max_cores": "MAX_CORES",
        }
        for key, attr in abi_attr_map.items():
            self.assertEqual(getattr(_contract_gen, attr), abi[key])
        self.assertEqual(abi["pkg_abi_version"], 6)
        for legacy_key in ("pkg_abi_version_min", "package_header_bytes",
                           "layer_desc_bytes", "io_binding_bytes"):
            self.assertNotIn(legacy_key, abi)
        for legacy_attr in ("PKG_ABI_VERSION_MIN", "PACKAGE_HEADER_BYTES",
                            "LAYER_DESC_BYTES", "IO_BINDING_BYTES"):
            self.assertFalse(hasattr(_contract_gen, legacy_attr), legacy_attr)
        self.assertEqual(common.LITENPU_PKG_MAGIC, abi["pkg_magic"])
        self.assertEqual(common.LITENPU_PKG_ABI_VERSION, abi["pkg_abi_version"])
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED"))
        self.assertEqual(common.LITENPU_HW_ABI_VERSION, abi["hw_abi_version"])
        self.assertEqual(common.LITENPU_ABI_VERSION, abi["hw_abi_version"])
        self.assertEqual(common.LITENPU_ALIGN_BYTES, defaults["align_bytes"])
        self.assertEqual(common.LITENPU_PHYS_ADDR_BITS, defaults["phys_addr_bits"])
        self.assertEqual(common.LITENPU_DMA_TIMEOUT_DEFAULT, defaults["dma_timeout_default"])
        self.assertEqual(common.LITENPU_PAD64_MIN_STRIDE, defaults["pad64_min_stride"])
        self.assertEqual(common.LITENPU_PAD64_CONFLICT_MOD, defaults["pad64_conflict_mod"])
        self.assertEqual(common.LITENPU_PAD64_EXTRA_BYTES, defaults["pad64_extra_bytes"])
        self.assertEqual(common.CMDQ_MIN_RING_ORDER, defaults["cmdq_min_ring_order"])
        self.assertEqual(common.CMDQ_MAX_RING_ORDER, defaults["cmdq_max_ring_order"])
        self.assertEqual(common.CMDQ_DEFAULT_RING_ORDER, defaults["cmdq_default_ring_order"])
        self.assertEqual(common.LOWBIT_GROUP_ENTRY_BYTES, defaults["lowbit_group_entry_bytes"])
        self.assertEqual(common.LOWBIT_GROUP_MAX_MULT, defaults["lowbit_group_max_mult"])
        self.assertEqual(tuple(common.LOWBIT_GROUP_SIZES), tuple(defaults["lowbit_group_sizes"]))
        self.assertEqual(common.LOWBIT_WIN_GRP_KT_SHIFT_OFF,
                         defaults["lowbit_win_grp_kt_shift_off"])
        self.assertEqual(common.LOWBIT_WIN_GRP_KT_SHIFT_MASK,
                         defaults["lowbit_win_grp_kt_shift_mask"])

        hw = HardwareConfig()
        self.assertEqual(
            (hw.tile_m, hw.tile_n, hw.tile_k, hw.simd_k, hw.lanes_n, hw.dma_bus_width,
             hw.num_engines, hw.phys_addr_width, hw.norm_max_row_bytes,
             hw.resize_max_pixel_bytes),
            (defaults["tile_m"], defaults["tile_n"], defaults["tile_k"], defaults["simd_k"],
             defaults["lanes_n"], defaults["dma_bus_width"], defaults["num_engines"],
             defaults["phys_addr_bits"], defaults["default_norm_max_row_bytes"],
             defaults["default_resize_max_pixel_bytes"]),
        )
        self.assertEqual(hw.dma_bus_width // 8, _contract_gen.GEOMETRY_DEFAULT_DMA_BYTES)
        # Validation constraints driven by the same spec values.
        self._assert_raises_value_error(HardwareConfig(dma_bus_width=48).validate)
        self._assert_raises_value_error(
            HardwareConfig(phys_addr_width=constraints["phys_addr_bits_range"][0] - 1).validate)
        self._assert_raises_value_error(
            HardwareConfig(phys_addr_width=constraints["phys_addr_bits_range"][1] + 1).validate)
        self._assert_raises_value_error(
            HardwareConfig(onchip_arena_bytes=(constraints["onchip_arena_kb_max"] + 1) * 1024).validate)
        low_fifo = constraints["cmdq_fifo_depth_range"][0] // 2
        self._assert_raises_value_error(HardwareConfig(cmdq_fifo_depth=max(1, low_fifo)).validate)
        self._assert_raises_value_error(HardwareConfig(cmdq_fifo_depth=3).validate)
        self._assert_raises_value_error(
            HardwareConfig(max_ring_order=common.CMDQ_MIN_RING_ORDER - 1).validate)
        self._assert_raises_value_error(
            HardwareConfig(max_ring_order=constraints["cmdq_max_ring_order_limit"] + 1).validate)
        self._assert_raises_value_error(
            HardwareConfig(norm_max_row_bytes=constraints["norm_max_row_bytes_range"][0] - 1).validate)
        self._assert_raises_value_error(
            HardwareConfig(norm_max_row_bytes=constraints["norm_max_row_bytes_range"][1] + 1).validate)
        self._assert_raises_value_error(
            HardwareConfig(resize_max_pixel_bytes=constraints["resize_max_pixel_bytes_range"][0] - 1).validate)
        self._assert_raises_value_error(
            HardwareConfig(resize_max_pixel_bytes=constraints["resize_max_pixel_bytes_range"][1] + 1).validate)

        # Committed generated artifacts match deterministic renderer output and check CLI.
        rendered = gen_contracts.render_contracts(spec)
        self.assertEqual(
            set(rendered.keys()),
            {p.as_posix() for p in gen_contracts.GENERATED_RELS},
        )
        self.assertEqual(len(rendered), 9)
        for rel, expected_text in rendered.items():
            self.assertEqual(
                (_REPO_ROOT / rel).read_text(encoding="utf-8"), expected_text,
                f"generated artifact {rel} is stale vs spec",
            )
            self.assertIn("DO NOT EDIT", expected_text)
        check_proc = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--check"],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(check_proc.returncode, 0, check_proc.stderr)
        self.assertIn("Contract check OK", check_proc.stdout)

        # Generated C/UAPI/public headers match spec values via strict compile checks.
        internal_feature_asserts = [
            f'_Static_assert(LITENPU_FEAT_CORE_BASE == {int(feats["core_base"])}u, "core");'
        ]
        uapi_feature_asserts = [
            '_Static_assert(NPU_CONTRACT_FEAT_CORE_BASE == 0u, "core");'
        ]
        for name, val in feats["bits"].items():
            internal_feature_asserts.append(
                f'_Static_assert(LITENPU_FEAT_{name} == {int(val)}u, "{name}");')
            uapi_feature_asserts.append(
                f'_Static_assert(NPU_CONTRACT_FEAT_{name} == {int(val)}u, "{name}");')
        for name, members in feats["presets"].items():
            mask = 0
            for member in members:
                mask |= feats["bits"][member]
            internal_feature_asserts.append(
                f'_Static_assert(LITENPU_FEAT_{name} == {int(mask)}u, "{name}");')
            uapi_feature_asserts.append(
                f'_Static_assert(NPU_CONTRACT_FEAT_{name} == {int(mask)}u, "{name}");')
        uapi_checks = {
            "NPU_CONTRACT_SCHEMA_VERSION": spec["schema_version"],
            "NPU_CONTRACT_HW_ABI_VERSION": abi["hw_abi_version"],
            "NPU_CONTRACT_ALIGN_BYTES": defaults["align_bytes"],
            "NPU_CONTRACT_MAX_CORES": abi["max_cores"],
            "NPU_CONTRACT_DEFAULT_TILE_M": defaults["tile_m"],
            "NPU_CONTRACT_DEFAULT_TILE_N": defaults["tile_n"],
            "NPU_CONTRACT_DEFAULT_TILE_K": defaults["tile_k"],
            "NPU_CONTRACT_DEFAULT_SIMD_K": defaults["simd_k"],
            "NPU_CONTRACT_DEFAULT_LANES_N": defaults["lanes_n"],
            "NPU_CONTRACT_DEFAULT_DMA_BUS_WIDTH": defaults["dma_bus_width"],
            "NPU_CONTRACT_DEFAULT_DMA_BYTES": defaults["dma_bus_width"] // 8,
            "NPU_CONTRACT_DEFAULT_NUM_ENGINES": defaults["num_engines"],
            "NPU_CONTRACT_DEFAULT_PHYS_ADDR_BITS": defaults["phys_addr_bits"],
            "NPU_CONTRACT_DEFAULT_DMA_TIMEOUT": defaults["dma_timeout_default"],
            "NPU_CONTRACT_DEFAULT_NORM_MAX_ROW_BYTES": defaults["default_norm_max_row_bytes"],
            "NPU_CONTRACT_DEFAULT_RESIZE_MAX_PIXEL_BYTES": defaults["default_resize_max_pixel_bytes"],
            "NPU_CONTRACT_PAD64_MIN_STRIDE": defaults["pad64_min_stride"],
            "NPU_CONTRACT_PAD64_CONFLICT_MOD": defaults["pad64_conflict_mod"],
            "NPU_CONTRACT_PAD64_EXTRA_BYTES": defaults["pad64_extra_bytes"],
            "NPU_CONTRACT_CMDQ_MIN_RING_ORDER": defaults["cmdq_min_ring_order"],
            "NPU_CONTRACT_CMDQ_MAX_RING_ORDER": defaults["cmdq_max_ring_order"],
            "NPU_CONTRACT_CMDQ_DEFAULT_RING_ORDER": defaults["cmdq_default_ring_order"],
            "NPU_CONTRACT_LOWBIT_GROUP_ENTRY_BYTES": defaults["lowbit_group_entry_bytes"],
            "NPU_CONTRACT_LOWBIT_GROUP_MAX_MULT": defaults["lowbit_group_max_mult"],
            "NPU_CONTRACT_WIN_GRP_KT_SHIFT_OFF": defaults["lowbit_win_grp_kt_shift_off"],
            "NPU_CONTRACT_WIN_GRP_KT_SHIFT_MASK": defaults["lowbit_win_grp_kt_shift_mask"],
        }
        internal_asserts = [
            '_Static_assert(LITENPU_HW_ABI_VERSION == %du, "hw abi");' % abi["hw_abi_version"],
            '_Static_assert(LITENPU_ABI_VERSION == LITENPU_HW_ABI_VERSION, "hw abi alias");',
            '_Static_assert(LITENPU_MAX_CORES == %du, "max cores");' % abi["max_cores"],
            '_Static_assert(LITENPU_ALIGN_BYTES == %du, "align");' % defaults["align_bytes"],
            '_Static_assert(LITENPU_PHYS_ADDR_BITS == %du, "phys bits");' % defaults["phys_addr_bits"],
            '_Static_assert(LITENPU_DMA_TIMEOUT_DEFAULT == %du, "dma timeout");' % defaults["dma_timeout_default"],
            '_Static_assert(LITENPU_HW_DESC_BYTES == %du, "desc bytes");' % abi["hw_desc_bytes"],
            '_Static_assert(LITENPU_HW_DESC_WORDS == %du, "desc words");' % abi["hw_desc_words"],
            '_Static_assert(LITENPU_LUT_BYTES == %du, "lut bytes");' % abi["lut_bytes"],
            '_Static_assert(LITENPU_PKG_MAGIC == 0x%08Xu, "pkg magic");' % abi["pkg_magic"],
            '_Static_assert(LITENPU_PKG_ABI_VERSION == %du, "pkg ver");' % abi["pkg_abi_version"],
            '_Static_assert(LITENPU_CHANNEL_EPILOGUE_BYTES == %du, "epi bytes");' % abi["channel_epilogue_bytes"],
            '_Static_assert(LITENPU_DEFAULT_TILE_M == %du, "tile m");' % defaults["tile_m"],
            '_Static_assert(LITENPU_DEFAULT_TILE_N == %du, "tile n");' % defaults["tile_n"],
            '_Static_assert(LITENPU_DEFAULT_TILE_K == %du, "tile k");' % defaults["tile_k"],
            '_Static_assert(LITENPU_DEFAULT_SIMD_K == %du, "simd k");' % defaults["simd_k"],
            '_Static_assert(LITENPU_DEFAULT_LANES_N == %du, "lanes n");' % defaults["lanes_n"],
            '_Static_assert(LITENPU_DEFAULT_DMA_BUS_WIDTH == %du, "dma width");' % defaults["dma_bus_width"],
            '_Static_assert(LITENPU_DEFAULT_DMA_BYTES == %du, "dma bytes");' % (defaults["dma_bus_width"] // 8),
            '_Static_assert(LITENPU_DEFAULT_NUM_ENGINES == %du, "engines");' % defaults["num_engines"],
            '_Static_assert(LITENPU_PAD64_MIN_STRIDE == %du, "pad min");' % defaults["pad64_min_stride"],
            '_Static_assert(LITENPU_PAD64_CONFLICT_MOD == %du, "pad mod");' % defaults["pad64_conflict_mod"],
            '_Static_assert(LITENPU_PAD64_EXTRA_BYTES == %du, "pad extra");' % defaults["pad64_extra_bytes"],
            '_Static_assert(LITENPU_CMDQ_MIN_RING_ORDER == %du, "ring min");' % defaults["cmdq_min_ring_order"],
            '_Static_assert(LITENPU_CMDQ_MAX_RING_ORDER == %du, "ring max");' % defaults["cmdq_max_ring_order"],
            '_Static_assert(LITENPU_CMDQ_DEFAULT_RING_ORDER == %du, "ring def");' % defaults["cmdq_default_ring_order"],
            '_Static_assert(LITENPU_LOWBIT_GROUP_ENTRY_BYTES == %du, "grp entry");' % defaults["lowbit_group_entry_bytes"],
            '_Static_assert(LITENPU_LOWBIT_GROUP_MAX_MULT == %du, "grp mult");' % defaults["lowbit_group_max_mult"],
            '_Static_assert(LITENPU_WIN_GRP_KT_SHIFT_OFF == %du, "win off");' % defaults["lowbit_win_grp_kt_shift_off"],
            '_Static_assert(LITENPU_WIN_GRP_KT_SHIFT_MASK == %du, "win mask");' % defaults["lowbit_win_grp_kt_shift_mask"],
            '_Static_assert(LITENPU_DEFAULT_NORM_MAX_ROW_BYTES == %du, "norm max");' % defaults["default_norm_max_row_bytes"],
            '_Static_assert(LITENPU_DEFAULT_RESIZE_MAX_PIXEL_BYTES == %du, "resize max");' % defaults["default_resize_max_pixel_bytes"],
        ]
        internal_src = "\n".join([
            '#include "litenpu_capability_gen.h"',
            *internal_asserts,
            *internal_feature_asserts,
            "int litenpu_phase2_contract_probe(void) { return 0; }",
        ]) + "\n"
        self._compile_c_probe(
            "internal_contract_probe", internal_src,
            [f"-I{get_driver_internal_include_dir()}"],
        )
        uapi_src = "\n".join([
            '#include "uapi/litenpu_contract_gen.h"',
            *[f'_Static_assert({macro} == {int(val)}u, "{macro}");'
              for macro, val in uapi_checks.items()],
            *uapi_feature_asserts,
            "int litenpu_phase2_uapi_probe(void) { return 0; }",
        ]) + "\n"
        self._compile_c_probe(
            "uapi_contract_probe", uapi_src,
            [f"-I{_REPO_ROOT / 'driver' / 'kernel' / 'include'}"],
        )
        public_src = "\n".join([
            '#include "litenpu.h"',
            '#include "litenpu_abi.h"',
            *[f'_Static_assert(LITENPU_FEAT_{name} == {int(val)}u, "{name}");'
              for name, val in feats["bits"].items()],
            *[f'_Static_assert(LITENPU_FEAT_{name} == {int(mask)}u, "{name}");'
              for name, mask in _contract_gen.FEATURE_PRESETS.items()],
            '_Static_assert(LITENPU_HW_ABI_VERSION == %du, "hw abi");' % abi["hw_abi_version"],
            '_Static_assert(LITENPU_PKG_ABI_VERSION == %du, "pkg ver");' % abi["pkg_abi_version"],
            '_Static_assert(LITENPU_ALIGN_BYTES == %du, "align");' % defaults["align_bytes"],
            '_Static_assert(LITENPU_PHYS_ADDR_BITS == %du, "phys bits");' % defaults["phys_addr_bits"],
            '_Static_assert(LITENPU_DMA_TIMEOUT_DEFAULT == %du, "dma timeout");' % defaults["dma_timeout_default"],
            '_Static_assert(LITENPU_MAX_CORES == %du, "max cores");' % abi["max_cores"],
            "int litenpu_phase2_public_contract_probe(void) { return 0; }",
        ]) + "\n"
        self._compile_c_probe(
            "public_contract_probe", public_src,
            [
                f"-I{get_driver_include_dir()}",
                f"-I{_REPO_ROOT / 'software' / 'include'}",
            ],
        )

        # Tamper reverse gate under a fixture root/output dir (no repo mutation).
        base = get_build_dir("refactor", "P3B", "test_t4", "test_capability_matrix", "contract_tamper")
        shutil.rmtree(base, ignore_errors=True)
        root = base / "root"
        out = base / "out"
        (root / "spec").mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("capability_geometry.json", "plan_contract.json", "ops.json"):
            shutil.copyfile(_REPO_ROOT / "spec" / name, root / "spec" / name)
        rel_root = _rel_to_repo(root)
        rel_out = _rel_to_repo(out)
        write = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--write",
                "--root", rel_root, "--output-dir", rel_out,
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(write.returncode, 0, write.stderr)
        gen_rels = sorted(p.as_posix() for p in gen_contracts.GENERATED_RELS)
        self.assertEqual(len(gen_rels), 9)
        for rel in gen_rels:
            with self.subTest(tamper=rel):
                generated = out / rel
                self.assertTrue(generated.is_file())
                original = generated.read_text(encoding="utf-8")
                marker = "\n# tampered\n" if rel.endswith(".py") else "\n/* tampered */\n"
                generated.write_text(original + marker, encoding="utf-8")
                tampered = subprocess.run(
                    [
                        sys.executable, "tools/gen_contracts.py", "--check",
                        "--root", rel_root, "--output-dir", rel_out,
                    ],
                    cwd=str(_REPO_ROOT), env=self.env,
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertNotEqual(tampered.returncode, 0,
                                    f"tampered artifact {rel} unexpectedly passed")
                self.assertIn(f"STALE {rel}", tampered.stderr)
                generated.write_text(original, encoding="utf-8")
        # Malformed spec schemas are rejected by the generator validator.
        bad_specs = []
        s = json.loads(json.dumps(spec))
        s["schema_version"] = 2
        bad_specs.append(s)
        s = json.loads(json.dumps(spec))
        del s["features"]["bits"]["LOWBIT"]
        bad_specs.append(s)
        s = json.loads(json.dumps(spec))
        s["geometry"]["constraints"]["phys_addr_bits_range"] = [64, 32]
        bad_specs.append(s)
        s = json.loads(json.dumps(spec))
        s["abi"]["package_header_bytes"] = 64
        bad_specs.append(s)
        s = json.loads(json.dumps(spec))
        s["abi"]["pkg_abi_version_min"] = 4
        bad_specs.append(s)
        for bad in bad_specs:
            with self.assertRaises(ValueError):
                gen_contracts.validate_spec(bad)

    def test_06b_p8s6_ops_spec_fallback_missing_and_tamper(self) -> None:
        base = get_build_dir(
            "refactor", "swstack2", "P8", "S6", "partB", "test_capability_matrix", "ops_spec"
        )
        shutil.rmtree(base, ignore_errors=True)
        # Legacy fixture root (only capability_geometry.json) falls back to repo plan/ops specs.
        legacy_root = base / "legacy_root"
        legacy_out = base / "legacy_out"
        (legacy_root / "spec").mkdir(parents=True, exist_ok=True)
        legacy_out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            _REPO_ROOT / "spec" / "capability_geometry.json",
            legacy_root / "spec" / "capability_geometry.json",
        )
        rel_legacy_root = _rel_to_repo(legacy_root)
        rel_legacy_out = _rel_to_repo(legacy_out)
        write = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--write",
                "--root", rel_legacy_root, "--output-dir", rel_legacy_out,
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(write.returncode, 0, write.stderr)
        for rel in sorted(p.as_posix() for p in gen_contracts.GENERATED_RELS):
            self.assertTrue((legacy_out / rel).is_file(), rel)
        check = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--check",
                "--root", rel_legacy_root, "--output-dir", rel_legacy_out,
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("Contract check OK", check.stdout)

        # Explicit --ops-spec paths never fall back; a missing file is a hard error.
        missing_path = base / "missing_ops.json"
        missing = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--check",
                "--ops-spec", _rel_to_repo(missing_path),
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(missing.returncode, 2, missing.stderr)
        self.assertIn("Contract check error", missing.stderr)

        # Tampering fixture spec/ops.json makes --check fail even with matching outputs.
        fresh_root = base / "fresh_root"
        fresh_out = base / "fresh_out"
        (fresh_root / "spec").mkdir(parents=True, exist_ok=True)
        fresh_out.mkdir(parents=True, exist_ok=True)
        for name in ("capability_geometry.json", "plan_contract.json", "ops.json"):
            shutil.copyfile(_REPO_ROOT / "spec" / name, fresh_root / "spec" / name)
        rel_fresh_root = _rel_to_repo(fresh_root)
        rel_fresh_out = _rel_to_repo(fresh_out)
        write_fresh = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--write",
                "--root", rel_fresh_root, "--output-dir", rel_fresh_out,
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(write_fresh.returncode, 0, write_fresh.stderr)
        ops_path = fresh_root / "spec" / "ops.json"
        original_ops_text = ops_path.read_text(encoding="utf-8")
        ops_spec = json.loads(original_ops_text)
        ops_spec["ops"][0]["note"] = str(ops_spec["ops"][0]["note"]) + " (tampered)"
        ops_path.write_text(json.dumps(ops_spec, indent=2) + "\n", encoding="utf-8")
        tampered = subprocess.run(
            [
                sys.executable, "tools/gen_contracts.py", "--check",
                "--root", rel_fresh_root, "--output-dir", rel_fresh_out,
            ],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertNotEqual(tampered.returncode, 0)
        self.assertIn("STALE", tampered.stderr)
        ops_path.write_text(original_ops_text, encoding="utf-8")

    # 6. Compiler architecture boundaries ----------------------------------------------------------

    def test_07_compiler_architecture_boundaries_and_check_layers(self) -> None:
        forbidden_roots = (
            "litenpu.driver", "litenpu.adapters", "litenpu.targets",
            "litenpu.test", "litenpu.bench", "litenpu.software",
            "driver", "adapters", "targets", "test", "bench", "software",
        )
        for rel in (
            "compiler/geometry.py",
            "compiler/capabilities.py",
            "compiler/diagnostics.py",
            "compiler/_contract_gen.py",
            "compiler/__init__.py",
        ):
            path = _REPO_ROOT / rel
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    modules = [mod] + [f"{mod}.{alias.name}" for alias in node.names]
                else:
                    continue
                for mod in modules:
                    with self.subTest(file=rel, module=mod):
                        for root in forbidden_roots:
                            self.assertFalse(
                                mod == root or mod.startswith(root + "."),
                                f"{rel} imports forbidden runtime/test module {mod}",
                            )
            hits = cl.scan_python_source(rel, source)
            self.assertEqual(
                [v for v in hits if v.rule == cl.RULE_COMPILER_RUNTIME_IMPORT],
                [],
                f"{rel} has compiler runtime import violation: {hits}",
            )
        # `geometry.py`/`capabilities.py` import values from `common` rather than owning a literal copy.
        geo_tree = ast.parse((_REPO_ROOT / "compiler" / "geometry.py").read_text(encoding="utf-8"))
        cap_tree = ast.parse((_REPO_ROOT / "compiler" / "capabilities.py").read_text(encoding="utf-8"))
        geo_imported = set()
        cap_imported = set()
        for tree, bucket in ((geo_tree, geo_imported), (cap_tree, cap_imported)):
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in ("litenpu.common", "common"):
                    bucket.update(alias.name for alias in node.names)
        for name in ("HardwareConfig", "DType", "LITENPU_ALIGN_BYTES", "LOWBIT_GROUP_SIZES",
                     "LOWBIT_GROUP_ENTRY_BYTES", "LOWBIT_GROUP_MAX_MULT", "align_up",
                     "anti_conflict_row_stride", "w4_ntile_weight_bytes"):
            self.assertIn(name, geo_imported)
        for name in ("HWFeature", "DType", "HardwareConfig", "OpType", "LayerFlags",
                     "LOWBIT_GROUP_SIZES"):
            self.assertIn(name, cap_imported)

        result = cl.run_check(
            cl.REPO_ROOT,
            baseline=cl.load_baseline(cl.REPO_ROOT),
            use_git=None,
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.non_baselined, [])
        self.assertEqual(result.summary()["by_rule_non_baselined"], {})
        cli = subprocess.run(
            [sys.executable, "tools/check_layers.py"],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(cli.returncode, 0, f"{cli.stdout}\n{cli.stderr}")
        self.assertIn("PASS", cli.stdout.upper())

    # 7. V-STATIC-P2 regression: configured GeometryRules PAD64/align evaluation ------------------

    def test_08_configured_geometry_pad64_align_and_override_helpers(self) -> None:
        # Custom PAD64 triple (default align_bytes=64).
        custom = geometry.GeometryRules(
            pad64_min_stride=2048,
            pad64_conflict_mod=256,
            pad64_extra_bytes=128,
        )
        self.assertEqual(custom.align_bytes, 64)
        self.assertEqual(custom.pad64_min_stride, 2048)
        self.assertEqual(custom.pad64_conflict_mod, 256)
        self.assertEqual(custom.pad64_extra_bytes, 128)

        # 1024 >= common min 1024 but < configured min 2048 -> no padding under custom rules.
        self.assertTrue(geometry.needs_pad64(1024))
        self.assertTrue(common.needs_anti_conflict_pad64(1024))
        self.assertFalse(custom.needs_pad64(1024))
        self.assertFalse(custom.needs_anti_conflict_pad64(1024))
        self.assertEqual(custom.pad64_row_stride(1024), 1024)
        self.assertEqual(custom.pad64_stride(1024), 1024)
        self.assertEqual(custom.anti_conflict_row_stride(1024), 1024)
        self.assertEqual(custom.row_stride(1024, pad64=True), 1024)
        self.assertEqual(custom.root_stride(1024, pad64=True), 1024)
        self.assertEqual(custom.tensor_root_stride(1024, False, True), 1024)

        # At/above custom min 2048 and divisible by custom mod 256 -> align64 + extra 128.
        self.assertTrue(custom.needs_pad64(2048))
        self.assertEqual(custom.pad64_row_stride(2048), 2176)
        self.assertTrue(custom.needs_pad64(2304))
        self.assertEqual(custom.pad64_row_stride(2304), 2432)
        self.assertEqual(custom.row_stride(2304, pad64=True), 2432)
        self.assertEqual(custom.root_stride(2304, pad64=True), 2432)
        self.assertEqual(custom.tensor_root_stride(2304, False, True), 2432)
        self.assertTrue(custom.needs_pad64(2560))
        self.assertEqual(custom.pad64_row_stride(2560), 2688)
        self.assertTrue(custom.needs_pad64(4096))
        self.assertEqual(custom.pad64_row_stride(4096), 4224)
        # >= min but not divisible by configured mod 256 -> no pad.
        self.assertFalse(custom.needs_pad64(2100))
        self.assertEqual(custom.pad64_row_stride(2100), 2100)
        self.assertFalse(custom.needs_pad64(2176))
        self.assertEqual(custom.pad64_row_stride(2176), 2176)
        # Strided base alignment still uses tile_n before applying configured PAD64 rule.
        self.assertEqual(custom.tensor_root_stride(2300, strided=True, pad64=False), 2304)
        self.assertEqual(custom.tensor_root_stride(2300, strided=True, pad64=True), 2432)
        self.assertEqual(custom.row_stride(2300, strided=True, pad64=True), 2432)

        # Custom align_bytes is honored by align helpers and by PAD64 stride evaluation.
        aligned = geometry.GeometryRules(align_bytes=128)
        self.assertEqual(aligned.align_bytes, 128)
        self.assertEqual(aligned.align(1), 128)
        self.assertEqual(aligned.align(129), 256)
        self.assertEqual(aligned.align_up(129), 256)
        self.assertEqual(aligned.align_bytes_up(129), 256)
        self.assertEqual(aligned.align(129, alignment=64), 192)
        self._assert_raises_value_error(aligned.align, 129, 0)

        # Conflict modulus 100 is not a multiple of align_bytes=128, so align_bytes changes stride.
        aligned_pad = geometry.GeometryRules(
            align_bytes=128,
            pad64_min_stride=1000,
            pad64_conflict_mod=100,
            pad64_extra_bytes=16,
        )
        self.assertFalse(aligned_pad.needs_pad64(999))
        self.assertEqual(aligned_pad.pad64_row_stride(999), 999)
        self.assertTrue(aligned_pad.needs_pad64(1000))
        self.assertEqual(aligned_pad.pad64_row_stride(1000), 1040)  # align128(1000)=1024 + 16
        self.assertEqual(aligned_pad.pad64_row_stride(1100), 1168)  # align128(1100)=1152 + 16
        self.assertEqual(aligned_pad.pad64_row_stride(1200), 1296)  # align128(1200)=1280 + 16
        self.assertEqual(aligned_pad.row_stride(1200, pad64=True), 1296)
        self.assertEqual(aligned_pad.root_stride(1200, pad64=True), 1296)
        self.assertEqual(aligned_pad.tensor_root_stride(1200, False, True), 1296)
        self.assertEqual(aligned_pad.tensor_root_stride(1190, strided=True, pad64=True), 1296)

        # Module-level override helpers mirror configured instance semantics.
        self.assertFalse(geometry.needs_pad64(
            1024, pad64_min_stride=2048, pad64_conflict_mod=256))
        self.assertTrue(geometry.needs_pad64(
            2048, pad64_min_stride=2048, pad64_conflict_mod=256))
        self.assertTrue(geometry.needs_pad64(
            2304, pad64_min_stride=2048, pad64_conflict_mod=256))
        self.assertFalse(geometry.needs_pad64(
            2304, pad64_min_stride=2048, pad64_conflict_mod=512))
        self.assertEqual(geometry.pad64_row_stride(
            1024, pad64_min_stride=2048, pad64_conflict_mod=256, pad64_extra_bytes=128), 1024)
        self.assertEqual(geometry.pad64_row_stride(
            2048, pad64_min_stride=2048, pad64_conflict_mod=256, pad64_extra_bytes=128), 2176)
        self.assertEqual(geometry.pad64_row_stride(
            1200, align_bytes=128, pad64_min_stride=1000,
            pad64_conflict_mod=100, pad64_extra_bytes=16), 1296)
        self.assertEqual(geometry.tensor_root_stride(
            1200, 16, False, True, align_bytes=128, pad64_min_stride=1000,
            pad64_conflict_mod=100, pad64_extra_bytes=16), 1296)
        self.assertEqual(geometry.tensor_root_stride(
            1190, 16, True, True, align_bytes=128, pad64_min_stride=1000,
            pad64_conflict_mod=100, pad64_extra_bytes=16), 1296)

        # Default module-level helpers remain in parity with common helpers.
        for row_bytes in (0, 512, 1024, 1536, 2048, 2176, 4096):
            self.assertEqual(
                geometry.needs_pad64(row_bytes),
                common.needs_anti_conflict_pad64(row_bytes),
            )
            self.assertEqual(
                geometry.pad64_row_stride(row_bytes),
                common.anti_conflict_row_stride(row_bytes),
            )
            self.assertEqual(
                geometry.tensor_root_stride(row_bytes, 16, False, True),
                common.anti_conflict_row_stride(row_bytes),
            )
        self.assertEqual(geometry.align_bytes(65), 128)
        self.assertEqual(geometry.align_bytes(65), common.align_up(65, 64))

    # 8. V-STATIC-P2 regression: strict integer validation (bool/float/non-int rejected) ----------

    def test_09_strict_integer_validation_geometry_and_capabilities(self) -> None:
        # GeometryRules constructor fields reject bool/float/non-int values.
        bad_geo_kwargs = [
            ("tile_m", True),
            ("tile_n", 16.0),
            ("tile_k", 16.9),
            ("simd_k", 8.9),
            ("lanes_n", 8.0),
            ("dma_bus_width", 128.0),
            ("dma_bus_width", 128.5),
            ("dma_bus_width", True),
            ("dma_bytes", 16.0),
            ("dma_bytes", False),
            ("num_engines", True),
            ("num_engines", 1.0),
            ("align_bytes", 64.0),
            ("align_bytes", True),
            ("pad64_min_stride", 1024.0),
            ("pad64_conflict_mod", 512.0),
            ("pad64_extra_bytes", 64.0),
            ("tile_m", "16"),
        ]
        for key, bad_value in bad_geo_kwargs:
            with self.subTest(field=key, value=bad_value):
                self._assert_raises_value_error(geometry.GeometryRules, **{key: bad_value})
        # Both dma fields supplied: either float/bool is rejected.
        self._assert_raises_value_error(
            geometry.GeometryRules, dma_bus_width=128, dma_bytes=16.0)
        self._assert_raises_value_error(
            geometry.GeometryRules, dma_bus_width=True, dma_bytes=16)
        # Valid strict integer construction still accepted.
        valid_geo = geometry.GeometryRules(
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
            dma_bus_width=128, dma_bytes=16, num_engines=1, align_bytes=64,
            pad64_min_stride=1024, pad64_conflict_mod=512, pad64_extra_bytes=64,
        )
        self.assertEqual(valid_geo.dma_bytes, 16)
        self.assertEqual(valid_geo.align_bytes, 64)

        # Instance helper methods/module helpers reject bool/float/non-int inputs.
        self._assert_raises_value_error(valid_geo.align, 1.0)
        self._assert_raises_value_error(valid_geo.align, 1, alignment=64.0)
        self._assert_raises_value_error(valid_geo.align_up, True)
        self._assert_raises_value_error(valid_geo.align_bytes_up, 1.0)
        self._assert_raises_value_error(valid_geo.align_m, True)
        self._assert_raises_value_error(valid_geo.align_n, 16.0)
        self._assert_raises_value_error(valid_geo.align_k, "16")
        self._assert_raises_value_error(valid_geo.needs_pad64, 1024.0)
        self._assert_raises_value_error(valid_geo.pad64_row_stride, True)
        self._assert_raises_value_error(valid_geo.tensor_root_stride, 16.0)
        self._assert_raises_value_error(valid_geo.row_stride, 16.0)
        self._assert_raises_value_error(valid_geo.root_stride, 16.0)
        self._assert_raises_value_error(valid_geo.group_count, 64.0, 16)
        self._assert_raises_value_error(valid_geo.group_count, 64, 16.0)
        self._assert_raises_value_error(valid_geo.w4_ntile_weight_bytes, 64.0)
        self._assert_raises_value_error(valid_geo.w4_ntile_weight_bytes, 64, 16.0)
        self._assert_raises_value_error(valid_geo.validate_group_size, 16.9)
        self._assert_raises_value_error(
            geometry.validate_group_size, 16, tile_k=16.9)
        self._assert_raises_value_error(
            geometry.validate_group_size, 16, tile_k=16.0)
        self._assert_raises_value_error(
            geometry.validate_group_size, 16, tile_k=True)
        self._assert_raises_value_error(
            geometry.group_ktiles, 16, tile_k=16.9)
        self._assert_raises_value_error(geometry.align_bytes, 16.0)
        self._assert_raises_value_error(geometry.needs_pad64, 1024.0)
        self._assert_raises_value_error(
            geometry.needs_pad64, 1024, pad64_min_stride=1024.0)
        self._assert_raises_value_error(geometry.pad64_row_stride, True)
        self._assert_raises_value_error(
            geometry.pad64_row_stride, 1024, pad64_extra_bytes=64.0)
        self._assert_raises_value_error(
            geometry.pad64_row_stride, 1024, align_bytes=64.0)
        self._assert_raises_value_error(
            geometry.tensor_root_stride, 16.0, 16)
        self._assert_raises_value_error(
            geometry.tensor_root_stride, 16, 16.0)
        self._assert_raises_value_error(
            geometry.tensor_root_stride, 16, 16, align_bytes=64.0)
        self._assert_raises_value_error(geometry.w4_group_header_bytes, 16.0, 16)
        self._assert_raises_value_error(geometry.w4_group_header_bytes, 16, 16.0)
        # Valid integer calls still work.
        self.assertEqual(geometry.validate_group_size(16, tile_k=16), 16)
        self.assertEqual(valid_geo.w4_ntile_weight_bytes(64, 16), 640)

        # Capabilities op modifiers reject bool/float/non-int group_size/transpose_subop.
        for bad_group in (True, False, 16.9, 16.0, "16"):
            with self.subTest(cap_group_size=bad_group):
                self._assert_raises_value_error(
                    capabilities.required_feature_for_op,
                    OpType.GEMM, group_size=bad_group,
                )
                self._assert_raises_value_error(
                    capabilities.validate_operator_features,
                    OpType.GEMM, "FULL", group_size=bad_group,
                )
                self._assert_raises_value_error(
                    capabilities.operator_supported,
                    OpType.GEMM, "FULL", group_size=bad_group,
                )
        for bad_subop in (True, False, 0.9, 0.0, 1.5, "0"):
            with self.subTest(cap_transpose_subop=bad_subop):
                self._assert_raises_value_error(
                    capabilities.required_feature_for_op,
                    OpType.TRANSPOSE_2D, transpose_subop=bad_subop,
                )
        # Valid integer modifiers still accepted.
        self.assertEqual(
            capabilities.required_feature_for_op(
                OpType.GEMM, w_dtype=DType.INT4, group_size=16),
            HWFeature.LOWBIT,
        )
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.GEMM, group_size=0),
            HWFeature.CORE_BASE,
        )
        self.assertEqual(
            capabilities.required_feature_for_op(OpType.GEMM, group_size=None),
            HWFeature.CORE_BASE,
        )
        self.assertEqual(
            capabilities.required_feature_for_op(
                OpType.TRANSPOSE_2D, transpose_subop=TRANSPOSE_SUBOP_MAT2D),
            HWFeature.TRANSFORMER,
        )
        self.assertEqual(
            capabilities.required_feature_for_op(
                OpType.TRANSPOSE_2D, transpose_subop=TRANSPOSE_SUBOP_SWAP_MID),
            HWFeature.POINTWISE,
        )

        # Layer object modifiers propagate strict validation.
        bad_group_layer = LayerIR(
            name="g", op_type=OpType.GEMM, inputs=["x"], output="y",
            w_dtype=DType.INT4, group_size=16.9,
        )
        self._assert_raises_value_error(
            capabilities.required_features_for_layer, bad_group_layer)
        self._assert_raises_value_error(
            capabilities.required_feature_for_op,
            OpType.GEMM, layer=bad_group_layer,
        )
        bad_subop_layer = LayerIR(
            name="t", op_type=OpType.TRANSPOSE_2D, inputs=["x"], output="y",
            transpose_subop=0.9,
        )
        self._assert_raises_value_error(
            capabilities.required_features_for_layer, bad_subop_layer)
        for bad_group in (True, 16.0, "16"):
            layer = LayerIR(
                name="g2", op_type=OpType.GEMM, inputs=["x"], output="y",
                w_dtype=DType.INT4, group_size=bad_group,
            )
            self._assert_raises_value_error(
                capabilities.required_features_for_layer, layer)

        # LayerFlags modifier validation rejects bool/float/non-int values.
        for bad_flag in (True, False, 1.0, 16.0, "16", None, [16]):
            with self.subTest(layer_flag=bad_flag):
                self._assert_raises_value_error(
                    capabilities.required_feature_for_layer_flag, bad_flag)
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(0), HWFeature.CORE_BASE)
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(16), HWFeature.POINTWISE)
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(LayerFlags.GROUP_QUANT),
            HWFeature.LOWBIT,
        )
        self.assertEqual(
            capabilities.required_feature_for_layer_flag(
                LayerFlags.FUSED_LUT | LayerFlags.SPATIAL_IM2COL),
            HWFeature.POINTWISE | HWFeature.SPATIAL2D,
        )

        # HardwareConfig tile_k consumed by W4 helpers also strictly integer-validated.
        cfg_bad = HardwareConfig(tile_k=16.9, simd_k=8, features="FULL")
        self._assert_raises_value_error(capabilities.w4_hw_available, cfg_bad)
        self._assert_raises_value_error(
            capabilities.w4_fallback_reason, "FULL", cfg_bad)
        self.assertTrue(capabilities.w4_hw_available(HardwareConfig(features="FULL")))

    # 9. V-STATIC-P2 regression: A-03 leftover literals and package layout C macros ---------------

    def test_10_a03_leftover_literal_defaults_and_v6_package_clean_surfaces(self) -> None:
        spec = self.spec
        defaults = spec["geometry"]["defaults"]
        abi = spec["abi"]
        gen_defaults = {
            "tile_m": _contract_gen.GEOMETRY_DEFAULT_TILE_M,
            "tile_n": _contract_gen.GEOMETRY_DEFAULT_TILE_N,
            "tile_k": _contract_gen.GEOMETRY_DEFAULT_TILE_K,
        }
        self.assertEqual(
            (gen_defaults["tile_m"], gen_defaults["tile_n"], gen_defaults["tile_k"]),
            (defaults["tile_m"], defaults["tile_n"], defaults["tile_k"]),
        )
        self.assertEqual(gen_defaults["tile_m"], _contract_gen.GEOMETRY_DEFAULT_TILE_M)
        self.assertEqual(_contract_gen.GEOMETRY_DEFAULT_DMA_BYTES,
                         defaults["dma_bus_width"] // 8)

        # Runtime lowering op-IR defaults match generated contract / spec constants.
        layer_default = common.LayerDesc()
        self.assertEqual(
            (layer_default.m_padded, layer_default.n_padded, layer_default.k_padded),
            (gen_defaults["tile_m"], gen_defaults["tile_n"], gen_defaults["tile_k"]),
        )
        self.assertEqual(common.LayerDesc.SIZE_BYTES, 64)
        self.assertEqual(
            inspect.signature(common.compute_group_quant_params).parameters["tile_k"].default,
            gen_defaults["tile_k"],
        )
        self.assertEqual(
            inspect.signature(common.pack_group_quant_header).parameters["dma_bytes"].default,
            _contract_gen.GEOMETRY_DEFAULT_DMA_BYTES,
        )
        # Behavioral check for pack_group_quant_header default alignment.
        gm = np.array([1, 2], dtype=np.int32)
        expected_default_hdr = align_up(
            2 * LOWBIT_GROUP_ENTRY_BYTES, _contract_gen.GEOMETRY_DEFAULT_DMA_BYTES
        )
        self.assertEqual(len(common.pack_group_quant_header(gm)), expected_default_hdr)
        self.assertEqual(len(common.pack_group_quant_header(gm, dma_bytes=8)), 8)
        self.assertEqual(len(common.pack_group_quant_header(gm, dma_bytes=32)), 32)

        # AST regression: defaults must reference `_CONTRACT_GEN`, not numeric literals.
        tree = ast.parse((_REPO_ROOT / "common.py").read_text(encoding="utf-8"))
        class_defs = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        func_defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        def class_field_default(class_name: str, field_name: str) -> ast.expr:
            cls = class_defs.get(class_name)
            self.assertIsNotNone(cls, f"missing class {class_name} in common.py")
            for stmt in cls.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == field_name
                ):
                    self.assertIsNotNone(stmt.value)
                    return stmt.value
            self.fail(f"missing {class_name}.{field_name} default in common.py")

        def func_arg_default(func_name: str, arg_name: str) -> ast.expr:
            fn = func_defs.get(func_name)
            self.assertIsNotNone(fn, f"missing function {func_name} in common.py")
            args = fn.args.args
            defs = fn.args.defaults
            offset = len(args) - len(defs)
            for idx, default in enumerate(defs):
                if args[offset + idx].arg == arg_name:
                    return default
            self.fail(f"missing default for {func_name}({arg_name}) in common.py")

        expected_exprs = [
            ("class", "LayerDesc", "m_padded", "GEOMETRY_DEFAULT_TILE_M"),
            ("class", "LayerDesc", "n_padded", "GEOMETRY_DEFAULT_TILE_N"),
            ("class", "LayerDesc", "k_padded", "GEOMETRY_DEFAULT_TILE_K"),
            ("func", "compute_group_quant_params", "tile_k", "GEOMETRY_DEFAULT_TILE_K"),
            ("func", "pack_group_quant_header", "dma_bytes", "GEOMETRY_DEFAULT_DMA_BYTES"),
        ]
        for kind, owner, member, gen_attr in expected_exprs:
            with self.subTest(kind=kind, owner=owner, member=member):
                expr = (
                    class_field_default(owner, member)
                    if kind == "class"
                    else func_arg_default(owner, member)
                )
                self.assertNotIsInstance(expr, ast.Constant)
                self.assertIsInstance(expr, ast.Attribute)
                self.assertEqual(ast.unparse(expr), f"_CONTRACT_GEN.{gen_attr}")

        # Clean build: legacy v5 package header/trailer APIs and layout macros are gone.
        self.assertFalse(hasattr(common, "PackageHeader"))
        self.assertFalse(hasattr(common, "package_trailer_layout"))
        self.assertFalse(hasattr(common, "pack_package_io_bindings"))
        self.assertFalse(hasattr(common, "unpack_package_io_bindings"))
        self.assertFalse(hasattr(common, "pack_package_flags"))
        self.assertFalse(hasattr(common, "PKG_MAX_IO_BINDINGS"))
        for key in ("pkg_abi_version_min", "package_header_bytes",
                    "layer_desc_bytes", "io_binding_bytes"):
            self.assertNotIn(key, abi)
        pkg_header_text = (
            _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_package.h"
        ).read_text(encoding="utf-8")
        pkg_header_code = "\n".join(
            line for line in pkg_header_text.splitlines()
            if not line.lstrip().startswith(("*", "/*", "//"))
        )
        for legacy_token in (
            "litenpu_pkg_layout64",
            "litenpu_pkg_header_t",
            "litenpu_pkg_io_binding_t",
            "LITENPU_PKG_FLAGS_",
            "LITENPU_PKG_LAYOUT_",
            "LITENPU_PKG_MAX_IO_BINDINGS",
        ):
            self.assertNotIn(legacy_token, pkg_header_code)
        for rel in (
            "compiler/_contract_gen.py",
            "driver/include/internal/litenpu_capability_gen.h",
            "driver/kernel/include/uapi/litenpu_contract_gen.h",
        ):
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            for legacy_token in (
                "PKG_ABI_VERSION_MIN",
                "PACKAGE_HEADER_BYTES",
                "LAYER_DESC_BYTES",
                "IO_BINDING_BYTES",
                "LITENPU_PKG_HEADER_BYTES",
                "LITENPU_LAYER_DESC_BYTES",
                "LITENPU_PKG_IO_BINDING_BYTES",
            ):
                self.assertNotIn(legacy_token, text, f"{rel} still emits {legacy_token}")
        # All generated artifacts still match the single-source generator check.
        self.assertEqual(gen_contracts.check_contracts(), [])
        rendered = gen_contracts.render_contracts(spec)
        for rel, expected_text in rendered.items():
            self.assertEqual(
                (_REPO_ROOT / rel).read_text(encoding="utf-8"), expected_text,
                f"generated artifact {rel} out of date",
            )


    # P8.S2 generated op/wire contract interface tests -------------------------------------------------

    @staticmethod
    def _parse_plan_contract_defines(header_text: str) -> dict[str, str]:
        raw: dict[str, str] = {}
        for line in header_text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("#define LP_"):
                continue
            parts = stripped.split(None, 2)
            if len(parts) != 3:
                continue
            _kw, name, value = parts
            if name not in raw:
                raw[name] = value.strip()
        return raw

    @staticmethod
    def _resolve_plan_contract_define(name: str, raw: dict[str, str], seen=None) -> int:
        if seen is None:
            seen = set()
        if name in seen:
            raise AssertionError(f"cyclic macro alias {name}")
        seen.add(name)
        value = raw[name]
        shift_match = re.fullmatch(r"\(\s*(0x[0-9A-Fa-f]+|[0-9]+)[uU]?\s*<<\s*([0-9]+)\s*\)", value)
        if shift_match is not None:
            return int(shift_match.group(1), 0) << int(shift_match.group(2))
        for suffix in ("ULL", "ull", "UL", "ul", "U", "u", "L", "l"):
            if value.endswith(suffix):
                value = value[: -len(suffix)]
                break
        try:
            return int(value, 0)
        except ValueError:
            if value in raw:
                return TestCapabilityMatrix._resolve_plan_contract_define(value, raw, seen)
            raise AssertionError(f"cannot resolve macro {name} -> {raw[name]!r}")

    def test_11_p8s2_plan_contract_generated_interface_and_consumer_parity(self) -> None:
        from litenpu.compiler import _plan_contract_gen as plan_gen
        from litenpu.compiler import plan_payload as pp

        plan_spec = json.loads((_REPO_ROOT / "spec" / "plan_contract.json").read_text(encoding="utf-8"))
        enums = plan_spec["enums"]
        self.assertEqual(list(enums["op_type"].items()), list(_P8S2CM_OP_TYPE_CANONICAL))
        self.assertEqual(len(enums["op_type"]), 32)
        self.assertEqual(plan_spec["enum_aliases"], {"op_type": dict(_P8S2CM_OP_TYPE_ALIASES)})
        self.assertEqual(enums["act_type"], _P8S2CM_ACT_TYPES)
        self.assertEqual(enums["layer_flags"], _P8S2CM_LAYER_FLAGS)
        self.assertEqual(enums["subflags"], _P8S2CM_SUBFLAGS)
        self.assertEqual(enums["spatial_aux"], _P8S2CM_SPATIAL_AUX)
        self.assertEqual(enums["norm_aux"], {"CAUSAL_ROW_INC": 1})
        self.assertEqual(enums["layer_space"], _P8S2CM_LAYER_SPACE)
        self.assertEqual(enums["transpose_subop"], _P8S2CM_TRANSPOSE_SUBOP)
        self.assertEqual(enums["reduce_mode"], _P8S2CM_REDUCE_MODES)
        self.assertEqual(enums["resize_mode"], {"BILINEAR": 1})
        self.assertEqual(enums["resize_coord"], _P8S2CM_RESIZE_COORDS)
        self.assertEqual(enums["pad_mode"], _P8S2CM_PAD_MODES)
        self.assertEqual(enums["d2s_flag"], _P8S2CM_D2S_FLAGS)
        self.assertEqual(enums["r0"], {"PAD64_IN2": 1})
        self.assertEqual(enums["softmax_r0"], {"CAUSAL_MASK": 1})
        self.assertEqual(enums["gather_r0"], _P8S2CM_GATHER_R0)
        self.assertEqual(enums["io_dir"], _P8S2CM_IO_DIR)
        self.assertEqual(enums["io_layout"], _P8S2CM_IO_LAYOUT)
        self.assertEqual(enums["io_prepack"], _P8S2CM_IO_PREPACK)

        wire = plan_spec["wire"]
        self.assertEqual(
            set(wire),
            {"constants_header", "op_record", "v6_io_record", "gemm_params",
             "epilogue_record", "compute_payload"},
        )
        ch = wire["constants_header"]
        self.assertEqual((ch["magic"], ch["version"], ch["bytes"], ch["alignment"], ch["format"]),
                         (844120908, 2, 64, 64, "<16I"))
        self.assertEqual(tuple(ch["regions"]),
                         ("weights", "epilogue", "params", "aux", "op_records", "io_records"))
        self.assertEqual(tuple(f["name"] for f in ch["fields"]), _P8S2CM_CONSTANTS_HEADER_FIELDS)
        self.assertEqual({f["name"]: f["offset"] for f in ch["fields"]},
                         _P8S2CM_CONSTANTS_HEADER_OFFSETS)
        self.assertTrue(all(f["size"] == 4 for f in ch["fields"]))

        op = wire["op_record"]
        self.assertEqual(
            (op["magic"], op["version"], op["bytes"], op["used_bytes"], op["tail_bytes"],
             op["slot_none"], op["slot_max"], op["format"]),
            (827346764, 1, 128, 84, 44, 65535, 6, "<IHBBBBHHH6H4H6H6I2h2b6B44x"),
        )
        self.assertEqual(tuple(f["name"] for f in op["fields"]), _P8S2CM_OP_RECORD_FIELDS)
        self.assertEqual({f["name"]: f["offset"] for f in op["fields"]},
                         _P8S2CM_OP_RECORD_OFFSETS)
        io = wire["v6_io_record"]
        self.assertEqual((io["bytes"], io["name_bytes"], io["format"]),
                         (64, 24, "<BBBBIIIfIIII24sBBBB"))
        self.assertEqual(tuple(f["name"] for f in io["fields"]), _P8S2CM_V6_IO_RECORD_FIELDS)
        self.assertEqual({f["name"]: f["offset"] for f in io["fields"]},
                         _P8S2CM_V6_IO_RECORD_OFFSETS)
        gp = wire["gemm_params"]
        self.assertEqual((gp["version"], gp["bytes"], gp["format"]),
                         (1, 128, "<IIIIIIIIIIIHHHHHHBBBBBBBBiiiiIIIIIIIIIIII"))
        self.assertEqual(gp["flags"], {
            "PER_CHANNEL": 1, "CANONICAL_ROW_MAJOR": 2,
            "ASYM_WEIGHT_ZP": 4, "TAIL_FROZEN": 8,
        })
        self.assertEqual(gp["flag_all_mask"], 15)
        self.assertEqual(tuple(f["name"] for f in gp["fields"]), _P8S2CM_GEMM_PARAMS_FIELDS)
        self.assertEqual({f["name"]: f["offset"] for f in gp["fields"]},
                         _P8S2CM_GEMM_PARAMS_OFFSETS)
        ep = wire["epilogue_record"]
        self.assertEqual((ep["bytes"], ep["format"]), (12, "<iiBbBB"))
        self.assertEqual(tuple(f["name"] for f in ep["fields"]), _P8S2CM_EPILOGUE_FIELDS)
        self.assertEqual({f["name"]: f["offset"] for f in ep["fields"]},
                         _P8S2CM_EPILOGUE_OFFSETS)
        cp = wire["compute_payload"]
        self.assertEqual(
            (cp["op_kind_gemm"], cp["flags"], cp["act_type_shift"], cp["act_type_mask"],
             cp["flag_all_mask"]),
            (1, {"PER_CHANNEL": 1, "CANONICAL_ROW_MAJOR_WEIGHTS": 2}, 8, 255, 65283),
        )

        # Generated Python exports (constants + metadata containers).
        self.assertEqual(list(plan_gen.LP_OP_TYPE_CODES.items()), list(_P8S2CM_OP_TYPE_CANONICAL))
        self.assertEqual(plan_gen.LP_OP_TYPE_ALIASES, _P8S2CM_OP_TYPE_ALIASES)
        self.assertEqual(list(plan_gen.LP_OP_TYPE_MEMBERS.items()), list(_P8S2CM_OP_TYPE_MEMBERS))
        group_specs = (
            ("LP_ACT_TYPE_", _P8S2CM_ACT_TYPES, False),
            ("LP_LAYER_FLAG_", _P8S2CM_LAYER_FLAGS, False),
            ("LP_SUBFLAG_", _P8S2CM_SUBFLAGS, False),
            ("LP_SPATIAL_AUX_", _P8S2CM_SPATIAL_AUX, False),
            ("LP_LAYER_SPACE_", _P8S2CM_LAYER_SPACE, False),
            ("LP_TRANSPOSE_SUBOP_", _P8S2CM_TRANSPOSE_SUBOP, False),
            ("LP_REDUCE_MODE_", _P8S2CM_REDUCE_MODES, False),
            ("LP_RESIZE_COORD_", _P8S2CM_RESIZE_COORDS, False),
            ("LP_PAD_MODE_", _P8S2CM_PAD_MODES, False),
            ("LP_D2S_FLAG_", _P8S2CM_D2S_FLAGS, False),
            ("LP_GATHER_R0_", _P8S2CM_GATHER_R0, False),
            ("LP_IO_DIR_", _P8S2CM_IO_DIR, False),
            ("LP_IO_LAYOUT_", _P8S2CM_IO_LAYOUT, False),
            ("LP_IO_PREPACK_", _P8S2CM_IO_PREPACK, False),
        )
        for prefix, mapping, _unused in group_specs:
            for name, val in mapping.items():
                self.assertEqual(getattr(plan_gen, f"{prefix}{name}"), val, f"{prefix}{name}")
        self.assertEqual(plan_gen.LP_NORM_AUX_CAUSAL_ROW_INC, 1)
        self.assertEqual(plan_gen.LP_RESIZE_MODE_BILINEAR, 1)
        self.assertEqual(plan_gen.LP_R0_PAD64_IN2, 1)
        self.assertEqual(plan_gen.LP_SOFTMAX_R0_CAUSAL_MASK, 1)
        for name, val in _P8S2CM_WIRE_SCALARS.items():
            self.assertEqual(getattr(plan_gen, name), val, name)
        for name, fmt in _P8S2CM_WIRE_FORMATS.items():
            self.assertEqual(getattr(plan_gen, name), fmt, name)
        self.assertEqual(plan_gen.LP_CONSTANTS_REGION_NAMES,
                         ("weights", "epilogue", "params", "aux", "op_records", "io_records"))
        self.assertEqual(plan_gen.LP_CONSTANTS_HEADER_FIELDS, _P8S2CM_CONSTANTS_HEADER_FIELDS)
        self.assertEqual(plan_gen.LP_CONSTANTS_HEADER_OFFSETS, _P8S2CM_CONSTANTS_HEADER_OFFSETS)
        self.assertEqual(plan_gen.LP_OP_RECORD_FIELDS, _P8S2CM_OP_RECORD_FIELDS)
        self.assertEqual(plan_gen.LP_OP_RECORD_OFFSETS, _P8S2CM_OP_RECORD_OFFSETS)
        self.assertEqual(plan_gen.LP_V6_IO_RECORD_FIELDS, _P8S2CM_V6_IO_RECORD_FIELDS)
        self.assertEqual(plan_gen.LP_V6_IO_RECORD_OFFSETS, _P8S2CM_V6_IO_RECORD_OFFSETS)
        self.assertEqual(plan_gen.LP_GEMM_PARAMS_FIELDS, _P8S2CM_GEMM_PARAMS_FIELDS)
        self.assertEqual(plan_gen.LP_GEMM_PARAMS_OFFSETS, _P8S2CM_GEMM_PARAMS_OFFSETS)
        self.assertEqual(plan_gen.LP_EPILOGUE_RECORD_FIELDS, _P8S2CM_EPILOGUE_FIELDS)
        self.assertEqual(plan_gen.LP_EPILOGUE_RECORD_OFFSETS, _P8S2CM_EPILOGUE_OFFSETS)
        for prefix, mapping in (
            ("LP_CONSTANTS_HEADER_OFFSET_", _P8S2CM_CONSTANTS_HEADER_OFFSETS),
            ("LP_OP_RECORD_OFFSET_", _P8S2CM_OP_RECORD_OFFSETS),
            ("LP_V6_IO_RECORD_OFFSET_", _P8S2CM_V6_IO_RECORD_OFFSETS),
            ("LP_GEMM_PARAMS_OFFSET_", _P8S2CM_GEMM_PARAMS_OFFSETS),
            ("LP_EPILOGUE_RECORD_OFFSET_", _P8S2CM_EPILOGUE_OFFSETS),
        ):
            for field, val in mapping.items():
                self.assertEqual(getattr(plan_gen, f"{prefix}{field.upper()}"), val)

        # Full generated C header parity: every LP_* integer macro equals the generated Python value;
        # the only extra C macros are the intentional alias macros (no numeric literal mirror).
        gen_header = (
            _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_plan_contract_gen.h"
        ).read_text(encoding="utf-8")
        raw_defs = self._parse_plan_contract_defines(gen_header)
        c_values = {
            name: self._resolve_plan_contract_define(name, raw_defs)
            for name in raw_defs
        }
        py_values = {
            name: int(val)
            for name, val in vars(plan_gen).items()
            if name.startswith("LP_") and isinstance(val, int) and not isinstance(val, bool)
        }
        c_aliases = {
            "LP_OP_TYPE_SOFTMAX",
            "LP_SECTION_EXEC_PLAN", "LP_SECTION_TENSORS", "LP_SECTION_STEPS",
            "LP_SECTION_BUFFERS", "LP_SECTION_TEMPLATES", "LP_SECTION_RELOCS",
            "LP_SECTION_NAMES", "LP_SECTION_CONSTANTS",
        }
        self.assertEqual(set(c_values), set(py_values) | c_aliases)
        for name, val in py_values.items():
            self.assertEqual(c_values[name], val, name)
        self.assertEqual(raw_defs["LP_OP_TYPE_SOFTMAX"], "LP_OP_TYPE_SOFTMAX_FP32")

        # Python consumer parity: common.py enums/constants.
        self.assertEqual(
            list(common.OpType.__members__.items()),
            list(_P8S2CM_OP_TYPE_MEMBERS),
        )
        self.assertIs(common.OpType.SOFTMAX, common.OpType.SOFTMAX_FP32)
        self.assertEqual(list(common.ActType.__members__.items()),
                         list(_P8S2CM_ACT_TYPES.items()))
        self.assertEqual(
            {name: int(member) for name, member in common.LayerFlags.__members__.items()},
            _P8S2CM_LAYER_FLAGS,
        )
        for prefix, mapping in (
            ("SUBFLAG_", _P8S2CM_SUBFLAGS),
            ("SPATIAL_AUX_", _P8S2CM_SPATIAL_AUX),
            ("LAYER_SPACE_", _P8S2CM_LAYER_SPACE),
            ("TRANSPOSE_SUBOP_", _P8S2CM_TRANSPOSE_SUBOP),
            ("REDUCE_MODE_", _P8S2CM_REDUCE_MODES),
            ("RESIZE_COORD_", _P8S2CM_RESIZE_COORDS),
            ("PAD_MODE_", _P8S2CM_PAD_MODES),
            ("D2S_FLAG_", _P8S2CM_D2S_FLAGS),
            ("GATHER_R0_", _P8S2CM_GATHER_R0),
            ("IO_DIR_", _P8S2CM_IO_DIR),
        ):
            for name, val in mapping.items():
                self.assertEqual(getattr(common, f"{prefix}{name}"), val,
                                 f"common.{prefix}{name}")
        for name, val in (
            ("NORM_AUX_CAUSAL_ROW_INC", 1),
            ("RESIZE_MODE_BILINEAR", 1),
            ("R0_PAD64_IN2", 1),
            ("SOFTMAX_R0_CAUSAL_MASK", 1),
            ("IO_PREPACK_NONE", 0),
            ("IO_PREPACK_CH_PAD_NHWC", 1),
        ):
            self.assertEqual(getattr(common, name), val, f"common.{name}")
        for name in ("RAW", "NCHW", "NCL"):
            self.assertEqual(getattr(common, f"IO_LAYOUT_{name}"),
                             _P8S2CM_IO_LAYOUT[name])
        for name in ("NHWC", "LOGICAL"):
            if hasattr(common, f"IO_LAYOUT_{name}"):
                self.assertEqual(getattr(common, f"IO_LAYOUT_{name}"),
                                 _P8S2CM_IO_LAYOUT[name])

        # Python consumer parity: plan_payload public wire constants/metadata.
        self.assertEqual(pp.CONSTANTS_MAGIC, 844120908)
        self.assertEqual(pp.CONSTANTS_VERSION, 2)
        self.assertEqual(pp.CONSTANTS_HEADER_BYTES, 64)
        self.assertEqual(pp.CONSTANTS_HEADER_FMT, "<16I")
        self.assertEqual(pp.CONSTANTS_HEADER_FIELDS, _P8S2CM_CONSTANTS_HEADER_FIELDS)
        self.assertEqual(dict(pp.CONSTANTS_HEADER_OFFSETS), _P8S2CM_CONSTANTS_HEADER_OFFSETS)
        self.assertEqual(tuple(pp.CONSTANTS_REGION_NAMES),
                         ("weights", "epilogue", "params", "aux", "op_records", "io_records"))
        self.assertEqual(pp.CONSTANTS_ALIGNMENT_BYTES, 64)
        self.assertEqual(pp.OP_RECORD_MAGIC, 827346764)
        self.assertEqual(pp.OP_RECORD_VERSION, 1)
        self.assertEqual(pp.OP_RECORD_BYTES, 128)
        self.assertEqual(pp.OP_RECORD_USED_BYTES, 84)
        self.assertEqual(pp.OP_RECORD_TAIL_BYTES, 44)
        self.assertEqual(pp.OP_RECORD_SLOT_NONE, 65535)
        self.assertEqual(pp.OP_RECORD_FIELDS, _P8S2CM_OP_RECORD_FIELDS)
        self.assertEqual(dict(pp.OP_RECORD_OFFSETS), _P8S2CM_OP_RECORD_OFFSETS)
        self.assertEqual(pp.OP_RECORD_FMT, "<IHBBBBHHH6H4H6H6I2h2b6B44x")
        self.assertEqual(pp.V6_IO_RECORD_BYTES, 64)
        self.assertEqual(pp.V6_IO_RECORD_NAME_BYTES, 24)
        self.assertEqual(pp.V6_IO_RECORD_FMT, "<BBBBIIIfIIII24sBBBB")
        self.assertEqual(pp.V6_IO_RECORD_FIELDS, _P8S2CM_V6_IO_RECORD_FIELDS)
        self.assertEqual(pp.PAYLOAD_OP_KIND_GEMM, 1)
        self.assertEqual(pp.PAYLOAD_FLAG_PER_CHANNEL, 1)
        self.assertEqual(pp.PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS, 2)
        self.assertEqual(pp.PAYLOAD_ACT_TYPE_SHIFT, 8)
        self.assertEqual(pp.PAYLOAD_ACT_TYPE_MASK, 255)
        self.assertEqual(pp.GEMM_PARAMS_VERSION, 1)
        self.assertEqual(pp.GEMM_PARAMS_BYTES, 128)
        self.assertEqual(pp.GEMM_PARAMS_FMT, "<IIIIIIIIIIIHHHHHHBBBBBBBBiiiiIIIIIIIIIIII")
        self.assertEqual(pp.GEMM_PARAMS_FLAG_PER_CHANNEL, 1)
        self.assertEqual(pp.GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS, 2)
        self.assertEqual(pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP, 4)
        self.assertEqual(pp.GEMM_PARAMS_FLAG_TAIL_FROZEN, 8)
        self.assertEqual(dict(pp.GEMM_PARAMS_OFFSETS), _P8S2CM_GEMM_PARAMS_OFFSETS)
        self.assertEqual(pp.EPILOGUE_RECORD_BYTES, 12)
        self.assertEqual(pp.EPILOGUE_RECORD_FMT, "<iiBbBB")

        # Python consumer parity: emulator uses only generated constants for wire metadata
        # (no manual numeric/format mirrors; oracle math independence stays enforced separately).
        import ast as _ast
        from litenpu.compiler import emulator as emu
        emu_source = (_REPO_ROOT / "compiler" / "emulator.py").read_text(encoding="utf-8")
        emu_tree = _ast.parse(emu_source)
        generated_imports = [
            node for node in _ast.walk(emu_tree)
            if isinstance(node, _ast.ImportFrom) and (
                node.module == "litenpu.compiler._plan_contract_gen"
                or (
                    node.module == "litenpu.compiler"
                    and any(alias.name == "_plan_contract_gen" for alias in node.names)
                )
            )
        ]
        self.assertTrue(generated_imports, "emulator.py must import generated plan constants")
        for attr, expected in (
            ("_V6_LCP2_MAGIC", 844120908),
            ("_V6_LCP2_VERSION", 2),
            ("_V6_LCP2_HEADER_BYTES", 64),
            ("_V6_LCP2_HEADER_FMT", "<16I"),
            ("_V6_OP_RECORD_MAGIC", 827346764),
            ("_V6_OP_RECORD_VERSION", 1),
            ("_V6_OP_RECORD_BYTES", 128),
            ("_V6_OP_RECORD_USED_BYTES", 84),
            ("_V6_OP_RECORD_FMT", "<IHBBBBHHH6H4H6H6I2h2b6B44x"),
            ("_V6_OP_RECORD_SLOT_NONE", 65535),
            ("_V6_OP_RECORD_SLOT_MAX", 6),
            ("_V6_IO_RECORD_BYTES", 64),
            ("_V6_IO_RECORD_FMT", "<BBBBIIIfIIII24sBBBB"),
            ("_V6_LAYER_SPACE_IN_ONCHIP", 8192),
            ("_V6_LAYER_SPACE_IN2_ONCHIP", 16384),
            ("_V6_LAYER_SPACE_OUT_ONCHIP", 32768),
        ):
            self.assertEqual(getattr(emu, attr), expected, f"emulator.{attr}")
        self.assertEqual(set(getattr(emu, "_V6_RELOC32_OFFSETS")),
                         {4, 8, 12, 16, 36, 40})
        for literal in (
            "0x3250434C", "0x31504F4C", '"<16I"',
            '"<IHBBBBHHH6H4H6H6I2h2b6B44x"', '"<BBBBIIIfIIII24sBBBB"',
        ):
            self.assertNotIn(literal, emu_source,
                             f"emulator.py retains manual wire constant mirror {literal}")

    def test_12_p8s2_plan_contract_negative_fixtures_rejected(self) -> None:
        base = self.work / "p8s2_negatives"
        shutil.rmtree(base, ignore_errors=True)
        root = base / "root"
        out = base / "out"
        (root / "spec").mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("capability_geometry.json", "plan_contract.json", "ops.json"):
            shutil.copyfile(_REPO_ROOT / "spec" / name, root / "spec" / name)
        rel_root = _rel_to_repo(root)
        rel_out = _rel_to_repo(out)
        clean_text = (root / "spec" / "plan_contract.json").read_text(encoding="utf-8")
        clean_plan = json.loads(clean_text)
        self.assertEqual(gen_contracts.validate_plan_spec(clean_plan), None)
        self.assertEqual(gen_contracts.load_plan_spec(root=root), clean_plan)
        write = subprocess.run(
            [sys.executable, "tools/gen_contracts.py", "--write",
             "--root", rel_root, "--output-dir", rel_out],
            cwd=str(_REPO_ROOT), env=self.env,
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(write.returncode, 0, write.stderr)

        def mutate(fn):
            plan = json.loads(clean_text)
            fn(plan)
            return plan

        cases = {
            "duplicate_code": (
                lambda p: p["enums"]["op_type"].__setitem__("PRELU", 0),
                "duplicate integer code",
            ),
            "unknown_alias_target": (
                lambda p: p["enum_aliases"]["op_type"].__setitem__("SOFTMAX", "NO_SUCH_OP"),
                "targets unknown canonical member",
            ),
            "alias_conflict": (
                lambda p: p["enum_aliases"]["op_type"].__setitem__("GEMM", "SOFTMAX_FP32"),
                "collides with canonical op_type member",
            ),
            "missing_canonical": (
                lambda p: p["enums"]["op_type"].pop("PRELU"),
                "must define exactly 32 canonical operators",
            ),
            "extra_canonical": (
                lambda p: p["enums"]["op_type"].__setitem__("EXTRA_OP", 42),
                "must define exactly 32 canonical operators",
            ),
            "missing_alias": (
                lambda p: p["enum_aliases"].__setitem__("op_type", {}),
                "must define exactly 1 alias",
            ),
            "extra_alias": (
                lambda p: p["enum_aliases"]["op_type"].__setitem__(
                    "SOFTMAX_ALIAS", "SOFTMAX_FP32"
                ),
                "must define exactly 1 alias",
            ),
            "unknown_alias_group": (
                lambda p: p["enum_aliases"].__setitem__("dtype", {}),
                "unsupported enum key",
            ),
        }
        try:
            for name, (fn, msg) in cases.items():
                with self.subTest(case=name):
                    plan = mutate(fn)
                    (root / "spec" / "plan_contract.json").write_text(
                        json.dumps(plan, indent=2) + "\n", encoding="utf-8"
                    )
                    with self.assertRaisesRegex(ValueError, msg):
                        gen_contracts.load_plan_spec(root=root)
                    with self.assertRaisesRegex(ValueError, msg):
                        gen_contracts.validate_plan_spec(plan)
                    with self.assertRaisesRegex(ValueError, msg):
                        gen_contracts.render_contracts(self.spec, plan)
                    check = subprocess.run(
                        [sys.executable, "tools/gen_contracts.py", "--check",
                         "--root", rel_root, "--output-dir", rel_out],
                        cwd=str(_REPO_ROOT), env=self.env,
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    self.assertEqual(check.returncode, 2, check.stderr)
                    self.assertIn("Contract check error", check.stderr)
                    self.assertIn(msg, check.stderr)
        finally:
            (root / "spec" / "plan_contract.json").write_text(clean_text, encoding="utf-8")
        self.assertEqual(gen_contracts.load_plan_spec(root=root), clean_plan)

    def test_13_p8s2_descriptor_and_golden_bytes_invariant(self) -> None:
        # Existing generated descriptor/capability/UAPI artifacts are byte-identical to the
        # pre-P8.S2 values (P8.S2 only adds plan-contract op/wire constants).
        expected_hashes = {
            "compiler/_hw_desc_contract_gen.py":
                "62abd93423f0bb36d99e6a932771fac603b20e02287231ddde2d6d439f328958",
            "driver/include/internal/litenpu_hw_desc_contract_gen.h":
                "c8581f620497744e8a761ddb9724fc322fcd2c239ed0f47e31fc4be023c79e65",
            "compiler/_contract_gen.py":
                "bb34d0724f725abf394da96bcaf19d6af8f4cd0e1cd100578bdd06823086c14e",
            "driver/include/internal/litenpu_capability_gen.h":
                "7e212d95e702a8a228cf39b95adf32f84b2e70a9cc7b17ea7dc205deb7be196d",
            "driver/kernel/include/uapi/litenpu_contract_gen.h":
                "c374d2f231bfcf06c28aa038873755c454c7f4261f05d6e6ae5c361e62673719",
        }
        for rel, expected in expected_hashes.items():
            actual = hashlib.sha256((_REPO_ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"{rel} changed unexpectedly in P8.S2")

        plan_spec = json.loads((_REPO_ROOT / "spec" / "plan_contract.json").read_text(encoding="utf-8"))
        self.assertEqual(plan_spec["hw_tile_desc"]["bytes"], 64)
        self.assertEqual(plan_spec["hw_tile_desc"]["reloc32_fields"], {
            "in_base": 4, "weight_base": 8, "epi_base": 12, "out_base": 16,
            "in2_base": 36, "in2_stride": 40,
        })
        # Frozen golden corpus input/output bytes are unchanged (only source provenance may
        # be refreshed when oracle source changes; binary expectations remain frozen).
        golden_dir = _REPO_ROOT / "test" / "golden"
        manifest = json.loads((golden_dir / "manifest.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256()
        for entry in sorted(manifest["entries"], key=lambda e: e["id"]):
            for section in ("input", "output"):
                rel = entry[section]["file"]
                digest.update(rel.encode("utf-8"))
                digest.update(b"\x00")
                digest.update((golden_dir / rel).read_bytes())
                digest.update(b"\x00")
        self.assertEqual(digest.hexdigest(),
                         "ebe9d1ab5ed9a058aafb39151ff1364f81e67314ee9a23b6e3171eaad173ce78")

    def test_14_hw_config_manifest_mapping_field_parity(self) -> None:
        field_names = [f.name for f in dataclasses.fields(HardwareConfig)]
        mapping = common.HW_CONFIG_MANIFEST_KEYS
        self.assertIsInstance(mapping, dict)
        self.assertEqual(list(mapping), field_names)
        self.assertEqual(set(mapping), set(field_names))
        self.assertEqual(len(mapping), 23)
        for name, spec in mapping.items():
            self.assertIsInstance(spec["kind"], str, name)
            self.assertTrue(callable(spec["encode"]), name)
            self.assertTrue(callable(spec["decode"]), name)
            self.assertIsInstance(spec.get("legacy_manifest_keys", ()), tuple, name)

        serialized = common.serialize_hw_config_manifest(HardwareConfig(features="FULL"))
        self.assertEqual(list(serialized), field_names)
        self.assertEqual(serialized["features"], "FULL")
        self.assertEqual(serialized["supported_dtypes"], ["INT8", "UINT8", "INT4", "UINT4"])
        for legacy_key in (
            "feature_mask", "dtype_mask", "onchip_arena_kb",
            "vram_bytes_lo", "vram_bytes_hi", "dma_phys_offset_lo", "dma_phys_offset_hi",
        ):
            self.assertNotIn(legacy_key, serialized)

        feature_sources = dict(mapping["features"]["manifest_sources"])
        self.assertIn("feature_mask", feature_sources)
        self.assertIn("features", feature_sources)
        self.assertEqual(mapping["features"]["legacy_manifest_keys"], ("feature_mask",))
        dtype_sources = dict(mapping["supported_dtypes"]["manifest_sources"])
        self.assertIn("dtype_mask", dtype_sources)
        self.assertIn("supported_dtypes", dtype_sources)
        self.assertEqual(mapping["supported_dtypes"]["legacy_manifest_keys"], ("dtype_mask",))
        self.assertEqual(
            mapping["onchip_arena_bytes"]["kb_source"],
            ("onchip_arena_kb", "litenpu_onchip_arena_kb", 1024),
        )
        self.assertEqual(mapping["vram_bytes"]["legacy_manifest_keys"], ("vram_bytes_lo", "vram_bytes_hi"))
        self.assertEqual(
            mapping["dma_phys_offset"]["legacy_manifest_keys"],
            ("dma_phys_offset_lo", "dma_phys_offset_hi"),
        )
        with self.assertRaises(TypeError):
            common.serialize_hw_config_manifest({})


if __name__ == "__main__":
    unittest.main()
