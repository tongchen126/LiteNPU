#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared data types, binary ABI descriptors, and fixed-point quantization helpers for LiteNPU."""

import csv
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import sys
import zlib
from enum import IntEnum, IntFlag
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


# Generated Contract Constants Loader --------------------------------------------------------------

def _load_contract_gen():
    """Load generated contract constants directly by path (avoids compiler package import cycle)."""
    gen_path = Path(__file__).resolve().parent / "compiler" / "_contract_gen.py"
    spec = importlib.util.spec_from_file_location("_litenpu_contract_gen", gen_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load generated contract module {gen_path.name}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_CONTRACT_GEN = _load_contract_gen()

# Environment & Path Helpers -----------------------------------------------------------------------

_ENV_ASSIGN_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.+)$")
_ENV_DEFAULT_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*):-(.*)\}$")
_ENV_ALT_RE = re.compile(
    r"\$\{([A-Za-z_][A-Za-z0-9_]*):\+((?:[^{}]|\$\{[A-Za-z_][A-Za-z0-9_]*\})*)\}"
)
_ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def load_local_env(env_path: Path | str | None = None) -> dict[str, str]:
    """Load simple `export KEY=\"VAL\"` / `KEY=\"${KEY:-VAL}\"` from `.env.local` without overwriting `os.environ`."""
    repo_root = Path(__file__).resolve().parent
    target = Path(env_path) if env_path is not None else (repo_root / ".env.local")

    resolved: dict[str, str] = {}
    if not target.is_file():
        return resolved

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENV_ASSIGN_RE.match(line)
        if not match:
            continue
        key, rhs = match.group(1), match.group(2).strip()
        if len(rhs) >= 2 and ((rhs[0] == rhs[-1] == '"') or (rhs[0] == rhs[-1] == "'")):
            rhs = rhs[1:-1]
        if "$(" in rhs:
            continue

        default_match = _ENV_DEFAULT_RE.match(rhs)
        if default_match:
            ref_key, default_val = default_match.group(1), default_match.group(2)
            existing = os.environ.get(ref_key)
            val = existing if existing else default_val
        else:
            val = _ENV_ALT_RE.sub(
                lambda m: m.group(2) if os.environ.get(m.group(1), resolved.get(m.group(1), "")) else "",
                rhs,
            )

        val = _ENV_REF_RE.sub(
            lambda m: os.environ.get(m.group(1), resolved.get(m.group(1), "")),
            val,
        )
        if key == "PATH":
            cur_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
            merged: list[str] = []
            seen: set[str] = set()
            for p in cur_parts:
                if p not in seen:
                    merged.append(p)
                    seen.add(p)
            for p in val.split(os.pathsep):
                if p and p not in seen:
                    merged.append(p)
                    seen.add(p)
            merged_val = os.pathsep.join(merged)
            os.environ["PATH"] = merged_val
            resolved[key] = merged_val
        else:
            resolved[key] = os.environ.setdefault(key, val)

    return resolved


load_repo_env = load_local_env


def get_vivado_bin() -> Path | None:
    """Check PATH for `xvlog` or `vivado`, else inspect `LITEX_ENV_VIVADO` or `XILINX_VIVADO`."""
    load_repo_env()
    for tool in ("xvlog", "vivado"):
        which_path = shutil.which(tool)
        if which_path:
            p = Path(which_path).resolve().parent
            if (p / "xvlog").is_file() or (p / "vivado").is_file():
                return p

    for var in ("LITEX_ENV_VIVADO", "XILINX_VIVADO"):
        cand = os.environ.get(var)
        if cand:
            p = Path(cand).resolve() / "bin"
            if p.is_dir() and ((p / "xvlog").is_file() or (p / "vivado").is_file()):
                return p
    return None


def get_tool_env(include_vivado: bool = False) -> dict[str, str]:
    """Return an `os.environ` copy with repo tool directories (and optional Vivado/multiarch libs) prepended."""
    load_repo_env()
    env = os.environ.copy()

    path_candidates: list[str] = []

    py_bin = str(Path(sys.executable).resolve().parent)
    if py_bin and os.path.isdir(py_bin):
        path_candidates.append(py_bin)

    if include_vivado:
        viv_bin = get_vivado_bin()
        if viv_bin is not None:
            path_candidates.insert(0, str(viv_bin))

        multiarch_lib = "/usr/lib/x86_64-linux-gnu"
        if os.path.isdir(multiarch_lib):
            prev_lp = env.get("LIBRARY_PATH", "")
            lp_parts = [p for p in prev_lp.split(os.pathsep) if p]
            if multiarch_lib not in lp_parts:
                env["LIBRARY_PATH"] = os.pathsep.join([multiarch_lib, *lp_parts])

    existing_path = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    merged_path: list[str] = []
    for p in [*path_candidates, *existing_path]:
        if p not in merged_path:
            merged_path.append(p)
    env["PATH"] = os.pathsep.join(merged_path)
    return env


def get_build_dir(*parts: str | os.PathLike[str]) -> Path:
    """Return absolute Path for `build` or `$LITENPU_BUILD_DIR` joined with parts."""
    if "LITENPU_BUILD_DIR" not in os.environ:
        load_repo_env()
    build_base = Path(os.environ.get("LITENPU_BUILD_DIR", "build"))
    if not build_base.is_absolute():
        repo_root = Path(__file__).resolve().parent
        build_base = repo_root / build_base
    return build_base.joinpath(*parts)


# Board-Specific Build Metadata --------------------------------------------------------------------

def read_board_constant(hw_dir: Path | str | None, name: str) -> int | str | None:
    """Look up a board constant exported by a LiteX target from a build / bundle directory.

    Searches (in order) `hw_manifest.json` / `bundle_manifest.json` (key `name`, lower-case) and the
    `csr.csv` constant `name` (lower-case) in `hw_dir`, `hw_dir/soc`, and — when `hw_dir` is a file
    such as `fpga.bit` / `csr.csv` — its parent directory. Returns `None` when absent.
    """
    if hw_dir is None:
        return None
    target = Path(hw_dir).expanduser()
    if target.is_file():
        target = target.parent
    if not target.is_dir():
        return None
    key = name.lower()
    for d in (target, target / "soc"):
        for mname in ("hw_manifest.json", "bundle_manifest.json"):
            p = d / mname
            if p.is_file():
                try:
                    val = json.loads(p.read_text(encoding="utf-8")).get(key)
                except (OSError, ValueError):
                    val = None
                if val not in (None, ""):
                    return val
        p = d / "csr.csv"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                for row in csv.reader(line for line in f if line.strip() and not line.startswith("#")):
                    if len(row) >= 3 and row[0] == "constant" and row[1].lower() == key:
                        try:
                            return int(row[2], 0)
                        except ValueError:
                            return row[2]
    return None


def resolve_jtag_cable(cable: str | None, hw_dir: Path | str | None = None) -> str:
    """Resolve the `openFPGALoader` cable: explicit `cable` wins, else the target's `jtag_cable`.

    Board targets export `LITENPU_JTAG_CABLE` (`csr.csv` constant `litenpu_jtag_cable`, copied into
    `hw_manifest.json` / `bundle_manifest.json` as `jtag_cable`). There is intentionally no board
    default: a build without that metadata must be given `--cable` explicitly.
    """
    if cable:
        return str(cable)
    for key in ("jtag_cable", "litenpu_jtag_cable"):
        val = read_board_constant(hw_dir, key)
        if val not in (None, ""):
            return str(val)
    raise ValueError(
        f"Cannot determine the JTAG cable for {hw_dir!s}: no `jtag_cable` in hw_manifest.json / "
        "bundle_manifest.json and no `litenpu_jtag_cable` constant in csr.csv. Rebuild with a current "
        "target or pass --cable explicitly."
    )


# ABI Constants ------------------------------------------------------------------------------------

LITENPU_PKG_MAGIC       = _CONTRACT_GEN.PKG_MAGIC  # Little-endian ASCII "LXNN".
# Two independent ABI versions (never conflate them):
#   HW ABI  (`CAPS0[31:24]`, fixed by RTL)  : tile engine / CSR / HWTileDesc layout.
#   PKG ABI (`PackageHeader.abi_version`)   : binary model package layout (v4: `reserved_u8` = num_io_bindings,
#                                             `flags[15:8]` = simd_k, unified trailer rule; v5: adds
#                                             input-prepack fields in `PackageIOBinding.reserved[1..3]`).
LITENPU_HW_ABI_VERSION  = _CONTRACT_GEN.HW_ABI_VERSION  # HW ABI v3 (64-bit BASE_REG + AddrSpaceID + decoupled REUSE_LUT).
LITENPU_ABI_VERSION     = LITENPU_HW_ABI_VERSION  # Legacy alias: CSR / hw-caps checks ONLY (== HW ABI).
LITENPU_PKG_ABI_VERSION = _CONTRACT_GEN.PKG_ABI_VERSION  # Model package ABI (`PackageHeader.abi_version`).
LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED = _CONTRACT_GEN.PKG_ABI_VERSION_MIN  # New runtime/tools still accept v4 packages (CPU PAD fallback).
LITENPU_ALIGN_BYTES     = _CONTRACT_GEN.GEOMETRY_DEFAULT_ALIGN_BYTES  # Tensor / weight / table byte alignment for cache & burst DMA.
PHYS_ADDR_BITS          = _CONTRACT_GEN.GEOMETRY_DEFAULT_PHYS_ADDR_BITS  # Default physical DMA byte address width (`256 TiB`).
LITENPU_PHYS_ADDR_BITS  = PHYS_ADDR_BITS
LITENPU_DMA_TIMEOUT_DEFAULT = _CONTRACT_GEN.GEOMETRY_DEFAULT_DMA_TIMEOUT  # Default DMA stall watchdog threshold in cycles (`0` = disabled).

LITENPU_PAD64_MIN_STRIDE   = _CONTRACT_GEN.GEOMETRY_DEFAULT_PAD64_MIN_STRIDE  # Minimum row stride in bytes triggering $2^k$ DDR bank-conflict check.
LITENPU_PAD64_CONFLICT_MOD = _CONTRACT_GEN.GEOMETRY_DEFAULT_PAD64_CONFLICT_MOD  # Same-bank page-conflict row-stride modulus (`512B`, `1024B`, `1536B`, `2048B`...).
LITENPU_PAD64_EXTRA_BYTES  = _CONTRACT_GEN.GEOMETRY_DEFAULT_PAD64_EXTRA_BYTES  # Anti-conflict `+64B` row padding (`align_up(row_bytes, 64) + 64`).

LITENPU_JOB_MAGIC       = 0x424A584C  # Little-endian ASCII "LXJB".
LITENPU_JOB_ABI_VERSION = 2           # v2 job scheduler ABI.

LITENPU_SERIAL_SYNC     = 0x4C58534C  # Little-endian ASCII "LXSL".
LITENPU_SERIAL_ACK      = 0x06
LITENPU_SERIAL_NAK      = 0x15

# Format & Operator Enumerations -------------------------------------------------------------------

class DType(IntEnum):
    """Explicit element data types shared across compiler IR, binary ABI, C runtime, and HW_CAPS.

    Implemented today: INT8 / UINT8 activations (HW + CPU), INT32 (accumulator / argmax / multi-IO
    tensors, CPU only), INT4 / UINT4 (packed W4A8 weights, `LOWBIT`). INT16 / FP16 / BF16 / FP32 are
    reserved codes (not executed by the Tile Engine or the C runtime) so adding them later does not
    break the binary ABI or schedule format.
    """
    INT8   = 0x01
    UINT8  = 0x02
    INT16  = 0x03
    INT32  = 0x04
    INT4   = 0x05  # Packed 2x signed 4-bit nibbles per byte (low nibble = even index).
    UINT4  = 0x06  # Packed 2x unsigned 4-bit nibbles per byte.
    FP16   = 0x07
    BF16   = 0x08
    FP32   = 0x09

    @property
    def bitwidth(self) -> int:
        return {
            DType.INT4:  4,
            DType.UINT4: 4,
            DType.INT8:  8,
            DType.UINT8: 8,
            DType.INT16: 16,
            DType.FP16:  16,
            DType.BF16:  16,
            DType.INT32: 32,
            DType.FP32:  32,
        }[self]

    @property
    def qmin_qmax(self) -> tuple[int, int]:
        return {
            DType.INT4:  (-8, 7),
            DType.UINT4: (0, 15),
            DType.INT8:  (-128, 127),
            DType.UINT8: (0, 255),
            DType.INT16: (-32768, 32767),
            DType.INT32: (-2147483648, 2147483647),
        }[self]


class QuantScheme(IntEnum):
    """Quantization scale/zero-point granularity."""
    NONE              = 0
    PER_TENSOR_AFFINE = 1  # Single scale + zero-point for the whole tensor.
    PER_TENSOR_SYM    = 2  # Single scale, zero_point == 0.
    PER_CHANNEL_SYM   = 3  # Per-output-channel scale[n], zero_point == 0 (standard ONNX QDQ weights).
    GROUP_SYM         = 4  # Group-wise symmetric scale along K (INT4 / UINT4 W4A8, `LayerFlags.GROUP_QUANT`).


class OpType(IntEnum):
    """Topological graph operator codes executed by either Hardware Tile Engine or C soft-core."""
    NOP               = 0x00
    # Hardware-accelerated dense / convolutional / matrix operators (lowered to Tile Engine):
    GEMM              = 0x01  # Linear / Gemm / MatMul.
    CONV2D            = 0x02  # 2D Convolution (lowered via NHWC im2col / 1x1 direct GEMM / grouped).
    DEPTHWISE_CONV2D  = 0x03  # Channel-wise spatial convolution (`group == C`).
    CONV_TRANSPOSE2D  = 0x04  # Transposed 2D convolution.
    BATCHED_MATMUL    = 0x05  # Dynamic activation x activation MatMul (`A @ B` or `A @ B^T`).
    # Pointwise, spatial, DMA, normalization & C soft-core fallback operators:
    QUANTIZE_INPUT    = 0x10  # Optional FP32/UINT8 -> INT8 entry quantization.
    DEQUANTIZE_OUTPUT = 0x11  # Optional INT8 -> FP32 exit dequantization.
    MAXPOOL2D         = 0x12
    AVGPOOL2D         = 0x13
    GLOBAL_AVGPOOL2D  = 0x14
    FLATTEN_RESHAPE   = 0x15  # Zero-copy arena alias when contiguous, else memcpy.
    ELEMWISE_ADD      = 0x16  # Residual Add with dual-input requantization.
    ARGMAX            = 0x17
    SOFTMAX_FP32      = 0x18  # Deterministic LUT+integer Softmax (quantized or exit float).
    SOFTMAX           = 0x18
    ELEMWISE_MUL      = 0x19  # Elementwise / broadcast `[1,1,C]` multiply + fixed-point rescale.
    LUT_ACT           = 0x1A  # Standalone 256B programmable activation / rescale lookup table.
    CONCAT            = 0x1B  # Channel / spatial concatenation (per-branch offset write).
    SLICE             = 0x1C  # Strided channel / spatial slice.
    RESIZE_NEAREST    = 0x1D  # Integer-scale nearest-neighbor upsampling (`sh x sw`).
    PAD               = 0x1E  # Constant `pad_val` spatial / channel padding.
    TRANSPOSE_2D      = 0x1F  # 2D matrix transpose `[M, N] -> [N, M]`.
    LAYERNORM         = 0x20  # Row-wise LayerNormalization.
    RMSNORM           = 0x21  # Row-wise RMSNormalization.
    GATHER            = 0x22  # Axis-0 row/embedding table gather (`DMAOpSubMode.GATHER_ROWS`).
    GLOBAL_MAXPOOL2D  = 0x23  # Global 2D MaxPool (reduces HxW -> 1x1).
    RESIZE_BILINEAR   = 0x24  # Deterministic Q16 integer bilinear spatial upsampling.
    DEPTH_TO_SPACE    = 0x25  # PixelShuffle / DepthToSpace & SpaceToDepth (`D2S_FLAG_*`).
    GROUPNORM         = 0x26  # Channel GroupNormalization (`aux_u16 = num_groups`).
    REDUCE_OP         = 0x27  # General tensor reduction (`REDUCE_MODE_*`: MEAN/MAX/MIN/SUM).
    WHERE_SELECT      = 0x28  # Elementwise ternary select (`cond ? x : y`).
    PRELU             = 0x29  # Parametric ReLU (`x >= 0 ? x : alpha * x`).


class ActType(IntEnum):
    """Fused activation / clamp mode applied in the Tile Engine epilogue before clamp(qmin, qmax)."""
    NONE   = 0  # Clamp strictly to [qmin, qmax].
    RELU   = 1  # Clamp to [max(qmin, zp_out), qmax].
    RELU6  = 2  # Clamp to [zp_out, q_six] using layer clamp_min / clamp_max.
    CLAMP  = 3  # Explicit [clamp_min, clamp_max].


# LayerFlags (`uint16`):
class LayerFlags(IntFlag):
    """Per-layer execution and layout flags."""
    NONE            = 0
    HW_ACCELERATED  = 1 << 0   # Dispatch to FPGA Tile Engine (0 = run on VexRiscv C fallback).
    PER_CHANNEL_REQ = 1 << 1   # Read per-output-channel (bias, mult, shift) table from epilogue_off.
    IM2COL_NEEDED   = 1 << 2   # Materialize NHWC im2col patch buffer in scratch arena before GEMM.
    IN_PLACE_ALIAS  = 1 << 3   # Zero-copy view (e.g. Flatten / Reshape).
    FUSED_LUT       = 1 << 4   # Chain 256B programmable activation LUT after epilogue clamp.
    STRIDED_IN      = 1 << 5   # Input tensor rows stored at `align_up(in_c, tile_n)` byte stride.
    STRIDED_OUT     = 1 << 6   # Keep `n_padded` output row stride in arena (elides compact_rows).
    BROADCAST_IN2   = 1 << 7   # Secondary input `in2` broadcasts `[1, 1, C]` across `M = H * W` rows.
    ASYM_WEIGHT_ZP  = 1 << 8   # Non-zero signed weight / RHS zero-point compensated via `row_sum_x`.
    GROUP_QUANT     = 1 << 9   # Group-wise quantization scale along K (`W4A8`).
    TRANSPOSE_B     = 1 << 10  # Dynamic `BATCHED_MATMUL` RHS stored as `[N, K]` (`A @ B^T`).
    SPATIAL_IM2COL  = 1 << 11  # On-the-fly hardware 2D sliding-window im2col (`SPATIAL2D`).
    PAD64_IN        = 1 << 12  # Input 1 physical row stride includes `+64B` anti-conflict padding (`align_up(s, 64) + 64`).
    PAD64_OUT       = 1 << 13  # Output physical row stride includes `+64B` anti-conflict padding (`align_up(s, 64) + 64`).
    TILE_BLOCKED_IN = 1 << 14  # Input 1 stored in `[ceil(M/TM), ceil(K/TK), TM, TK]` contiguous 256B tile blocks.
    TILE_BLOCKED_OUT = 1 << 15 # Output stored in `[ceil(M/TM), ceil(N/TN), TM, TN]` contiguous 256B tile blocks.


# LayerDesc `reserved5` (`sub_flags`) bit definitions:
SUBFLAG_IN2_UINT8        = 1 << 0
SUBFLAG_STRIDED_IN2      = 1 << 1
SUBFLAG_PRE_LUT_UINT8    = 1 << 2
SUBFLAG_POOL_EXCLUDE_PAD = 1 << 3
SUBFLAG_AXIS_H           = 1 << 4
SUBFLAG_AXIS_W           = 1 << 5
SUBFLAG_FLAT_STREAM      = 1 << 6
SUBFLAG_DECONV_INTERLEAVE = 1 << 7

# `window_cfg[7:0]` auxiliary mode bits for `SPATIAL2D` ops:
SPATIAL_AUX_GLOBAL_POOL  = 1 << 0
SPATIAL_AUX_EXCLUDE_PAD  = 1 << 1
SPATIAL_AUX_POOL_BYPASS  = 1 << 2
SPATIAL_AUX_CACHE_RESET  = 1 << 3  # Invalidate `Spatial2DUnit` on-chip Block RAM line buffer before tile.

# `window_cfg[7:0]` auxiliary mode bits for `NormReduceEngine` (`HWOpMode.ROW_SOFTMAX`):
NORM_AUX_CAUSAL_ROW_INC  = 1 << 0  # `row_c_valid(r) = min(max_c_valid, c_valid_base + r)` causal mask.


# `LayerDesc.out_dtype` (`uint16`) high bits `[15:13]` encoding On-Chip Scratchpad (`AddrSpaceID.ONCHIP = 7`):
#   `[7:0] = DType`, `[10:8] = QuantScheme`, `[13] = in_onchip`, `[14] = in2_onchip`, `[15] = out_onchip`.
LAYER_SPACE_IN_ONCHIP  = 1 << 13
LAYER_SPACE_IN2_ONCHIP = 1 << 14
LAYER_SPACE_OUT_ONCHIP = 1 << 15


class AddrSpaceID(IntEnum):
    """3-bit logical address space identifier (`0..7`) in `HWTileDesc` `w15` / `addr_space_cfg`."""
    RAW     = 0  # `BASE_REG[0]` (resets to `0`, compatible with raw physical offsets).
    WEIGHTS = 1  # Resident model weights / parameter tables.
    ARENA   = 2  # Dynamic activation scratch arena.
    INPUT   = 3  # Primary input buffer.
    OUTPUT  = 4  # Primary output buffer.
    AUX_KV  = 5  # Auxiliary / persistent KV-Cache state space.
    LUT     = 6  # Lookup table / auxiliary parameter space.
    ONCHIP  = 7  # On-Chip synchronous Block RAM `OnChipArenaScratchpad` (bypasses external DRAM).


class DescOpcode(IntEnum):
    """4-bit hardware descriptor opcode in `w15[31:28]` (`HWTileDesc.addr_space_cfg`)."""
    TILE         = 0x0  # Execute standard 64B `TileEngine` operator descriptor.
    OP_SET_BASE  = 0x1  # Inline 64-bit `BASE_REG[op_space_id]` update (`w1=lo32`, `w2=hi32`) + cache invalidate.
    OP_NOP_FENCE = 0x2  # No-op barrier pseudo-descriptor (`rptr++`, optional `IRQ_FENCE` after `wr_done`).


# `CommandRing v2` ring sizing, `W1C` IRQ & `HW_TOPOLOGY` self-describing CSR bitfields:
CMDQ_MIN_RING_ORDER     = _CONTRACT_GEN.GEOMETRY_DEFAULT_CMDQ_MIN_RING_ORDER  # Minimum external circular ring order (`2^5  = 32` descriptors = `2 KiB`).
CMDQ_MAX_RING_ORDER     = _CONTRACT_GEN.GEOMETRY_DEFAULT_CMDQ_MAX_RING_ORDER  # Maximum external circular ring order (`2^16 = 65536` descriptors = `4 MiB`).
CMDQ_DEFAULT_RING_ORDER = _CONTRACT_GEN.GEOMETRY_DEFAULT_CMDQ_DEFAULT_RING_ORDER  # Default reset circular ring order (`2^10 = 1024` descriptors = `64 KiB`).

IRQ_FENCE_DONE = 1 << 0  # `irq_status[0]` (`W1C`) / `irq_enable[0]`: `IRQ_FENCE` completed & DMA writes drained.
IRQ_ERR_HALT   = 1 << 1  # `irq_status[1]` (`W1C`) / `irq_enable[1]`: engine or queue halted on error/timeout.

TOPOLOGY_MEM_LOCAL_BIT        = 1 << 0
TOPOLOGY_PHYS_ADDR_BITS_SHIFT = 1
TOPOLOGY_PHYS_ADDR_BITS_MASK  = 0x7F
TOPOLOGY_CMDQ_DEPTH_SHIFT     = 8
TOPOLOGY_CMDQ_DEPTH_MASK      = 0xFF
TOPOLOGY_MAX_RING_ORDER_SHIFT = 16
TOPOLOGY_MAX_RING_ORDER_MASK  = 0x1F
TOPOLOGY_ONCHIP_KB_SHIFT      = 21
TOPOLOGY_ONCHIP_KB_MASK       = 0x7FF


def pack_topology_info(
    mem_is_device_local: bool = False,
    phys_addr_bits:      int  = PHYS_ADDR_BITS,
    cmdq_fifo_depth:     int  = 32,
    max_ring_order:      int  = CMDQ_MAX_RING_ORDER,
    onchip_kb:           int  = 0,
) -> int:
    """Pack 32-bit read-only `topology_info` (`HW_TOPOLOGY`) self-describing CSR word."""
    clamped_kb = min(max(0, int(onchip_kb)), TOPOLOGY_ONCHIP_KB_MASK)
    return (
        (TOPOLOGY_MEM_LOCAL_BIT if mem_is_device_local else 0) |
        ((int(phys_addr_bits)  & TOPOLOGY_PHYS_ADDR_BITS_MASK) << TOPOLOGY_PHYS_ADDR_BITS_SHIFT) |
        ((int(cmdq_fifo_depth) & TOPOLOGY_CMDQ_DEPTH_MASK)     << TOPOLOGY_CMDQ_DEPTH_SHIFT) |
        ((int(max_ring_order)  & TOPOLOGY_MAX_RING_ORDER_MASK) << TOPOLOGY_MAX_RING_ORDER_SHIFT) |
        ((clamped_kb           & TOPOLOGY_ONCHIP_KB_MASK)      << TOPOLOGY_ONCHIP_KB_SHIFT)
    ) & 0xFFFFFFFF


# `HWTileDesc` Word 15 (`addr_space_cfg`) bitfield layout:
W15_IN_SPACE_SHIFT     = 0
W15_WEIGHT_SPACE_SHIFT = 3
W15_EPI_SPACE_SHIFT    = 6
W15_OUT_SPACE_SHIFT    = 9
W15_IN2_SPACE_SHIFT    = 12
W15_LUT_SPACE_SHIFT    = 15
W15_SPACE_MASK         = 0x7
W15_IRQ_FENCE          = 1 << 24
W15_OP_SPACE_ID_SHIFT  = 25
W15_DESC_OPCODE_SHIFT  = 28
W15_DESC_OPCODE_MASK   = 0xF


def pack_addr_space_cfg(
    in_space:     int = int(AddrSpaceID.RAW),
    weight_space: int = int(AddrSpaceID.RAW),
    epi_space:    int = int(AddrSpaceID.RAW),
    out_space:    int = int(AddrSpaceID.RAW),
    in2_space:    int = int(AddrSpaceID.RAW),
    lut_space:    int = int(AddrSpaceID.RAW),
    irq_fence:    int | bool = 0,
    op_space_id:  int = 0,
    desc_opcode:  int = int(DescOpcode.TILE),
) -> int:
    """Pack 32-bit `HWTileDesc` `w15` (`addr_space_cfg`) word."""
    return (
        ((int(in_space)     & W15_SPACE_MASK)       << W15_IN_SPACE_SHIFT) |
        ((int(weight_space) & W15_SPACE_MASK)       << W15_WEIGHT_SPACE_SHIFT) |
        ((int(epi_space)    & W15_SPACE_MASK)       << W15_EPI_SPACE_SHIFT) |
        ((int(out_space)    & W15_SPACE_MASK)       << W15_OUT_SPACE_SHIFT) |
        ((int(in2_space)    & W15_SPACE_MASK)       << W15_IN2_SPACE_SHIFT) |
        ((int(lut_space)    & W15_SPACE_MASK)       << W15_LUT_SPACE_SHIFT) |
        (W15_IRQ_FENCE if irq_fence else 0) |
        ((int(op_space_id)  & W15_SPACE_MASK)       << W15_OP_SPACE_ID_SHIFT) |
        ((int(desc_opcode)  & W15_DESC_OPCODE_MASK) << W15_DESC_OPCODE_SHIFT)
    ) & 0xFFFFFFFF


class TileFlags(IntFlag):
    """Per-tile on-chip table/cache residency & layout flags (`quant_cfg[31:24]`)."""
    NONE            = 0
    REUSE_EPI       = 1 << 24  # `quant_cfg[24]`: reuse resident `EpilogueParamBuffer` when `epi_base` & mode match.
    SP_CACHE_RESET  = 1 << 25  # `quant_cfg[25]`: force `Spatial2DUnit` line-buffer tag invalidation on tile start.
    TILE_BLOCKED_IN = 1 << 26  # `quant_cfg[26]`: step GEMM/BMM input DMA offset by `TM*TK` per K-tile (`row_stride=TK`).
    REUSE_LUT       = 1 << 27  # `quant_cfg[27]`: reuse resident 256B `LutTableBuffer` across tiles (incl. SPATIAL2D).
    WIN_SW_HI       = 1 << 28  # `quant_cfg[28]`: 5th bit (`sw[4]`) of `Spatial2DUnit` stride W (`0..31`).
    WIN_SH_HI       = 1 << 29  # `quant_cfg[29]`: 5th bit (`sh[4]`) of `Spatial2DUnit` stride H (`0..31`).
    WIN_KW_HI       = 1 << 30  # `quant_cfg[30]`: 5th bit (`kw[4]`) of `Spatial2DUnit` kernel W (`0..31`).
    WIN_KH_HI       = 1 << 31  # `quant_cfg[31]`: 5th bit (`kh[4]`) of `Spatial2DUnit` kernel H (`0..31`).


def pack_spatial_window_5b(
    kh: int,
    kw: int,
    sh: int = 1,
    sw: int = 1,
    dh: int = 1,
    dw: int = 1,
    aux: int = 0,
) -> tuple[int, int]:
    """Pack 5-bit `(kh, kw, sh, sw)` in `0..31` into `(window_cfg_u32, quant_cfg_hi_u32)`."""
    for name, val in (("kh", kh), ("kw", kw), ("sh", sh), ("sw", sw)):
        if int(val) < 0 or int(val) > 31:
            raise ValueError(f"5-bit spatial parameter {name}={val} must be in [0..31].")
    ikh, ikw, ish, isw = int(kh), int(kw), int(sh), int(sw)
    window_cfg = (
        ((ikh & 0xF) << 28) |
        ((ikw & 0xF) << 24) |
        ((ish & 0xF) << 20) |
        ((isw & 0xF) << 16) |
        ((int(dh) & 0xF) << 12) |
        ((int(dw) & 0xF) << 8) |
        (int(aux) & 0xFF)
    ) & 0xFFFFFFFF
    quant_cfg_hi = (
        (((ikh >> 4) & 1) << 31) |
        (((ikw >> 4) & 1) << 30) |
        (((ish >> 4) & 1) << 29) |
        (((isw >> 4) & 1) << 28)
    ) & 0xFFFFFFFF
    return window_cfg, quant_cfg_hi


# Deterministic operator sub-mode / attribute constants for CPU & Compiler (`0x1D..0x29`):
REDUCE_MODE_MEAN         = 0
REDUCE_MODE_MAX          = 1
REDUCE_MODE_MIN          = 2
REDUCE_MODE_SUM          = 3

RESIZE_MODE_BILINEAR     = 1
RESIZE_COORD_HALF_PIXEL  = 0
RESIZE_COORD_ALIGN_CORNERS = 2
RESIZE_COORD_ASYMMETRIC  = 4

PAD_MODE_CONSTANT        = 0
PAD_MODE_EDGE            = 1
PAD_MODE_REFLECT         = 2

D2S_FLAG_CRD             = 1
D2S_FLAG_S2D             = 2

# `LayerDesc.reserved0` auxiliary bit on `ELEMWISE_ADD` / `ELEMWISE_MUL` / `BATCHED_MATMUL`:
R0_PAD64_IN2 = 1 << 0  # Secondary input `in2` physical row stride includes `+64B` anti-conflict padding.

# `LayerDesc.reserved0` sub-operation codes for `OpType.TRANSPOSE_2D`:
TRANSPOSE_SUBOP_MAT2D    = 0  # Batched 2D matrix transpose `[B, M, N] -> [B, N, M]`.
TRANSPOSE_SUBOP_SWAP_MID = 1  # 4D middle-axis swap `[B, D1, D2, C] -> [B, D2, D1, C]`.

# `LayerDesc.reserved0` auxiliary bit on `OpType.SOFTMAX`:
SOFTMAX_R0_CAUSAL_MASK   = 1 << 0  # Lower-triangular causal Softmax (`aux_u16` = `c_valid_base` or `0->1`).

# `LayerDesc.reserved0` source/index storage flags on `OpType.GATHER`:
GATHER_R0_WEIGHT_TABLE   = 1 << 0  # Lookup table in `weights_blob + weight_pkg_off`; `int32` indices in `in_arena_off`.
GATHER_R0_CONST_INDICES  = 1 << 1  # Lookup table in `in_arena_off`; constant `int32` indices in `weights_blob + weight_pkg_off`.

# `window_cfg[7:4]` encoding for `W4A8` `GROUP_QUANT` (`flags.modifier_flag == 1` on `GEMM`):
#   `grp_kt_shift = log2(group_size // tile_k)` in `0..4` (`bits[7:4]`; `bits[3:0]` stay 0 for `SPATIAL2D`).
LOWBIT_WIN_GRP_KT_SHIFT_OFF  = _CONTRACT_GEN.GEOMETRY_DEFAULT_LOWBIT_WIN_GRP_KT_SHIFT_OFF
LOWBIT_WIN_GRP_KT_SHIFT_MASK = _CONTRACT_GEN.GEOMETRY_DEFAULT_LOWBIT_WIN_GRP_KT_SHIFT_MASK
LOWBIT_GROUP_ENTRY_BYTES     = _CONTRACT_GEN.GEOMETRY_DEFAULT_LOWBIT_GROUP_ENTRY_BYTES  # 16-bit LE per `(group, channel)`: `[9:0]=g_mult_u10`, `[15:10]=g_wzp_s6`.
LOWBIT_GROUP_MAX_MULT        = _CONTRACT_GEN.GEOMETRY_DEFAULT_LOWBIT_GROUP_MAX_MULT  # 10-bit unsigned group multiplier range `[0 .. 1023]`.
LOWBIT_GROUP_SIZES           = tuple(_CONTRACT_GEN.LOWBIT_GROUP_SIZES)


class HWOpMode(IntEnum):
    """TileEngine `flags.op_mode` (`bits[7:3]`) hardware execution modes."""
    GEMM         = 0
    DW_CONV      = 1
    MAXPOOL      = 2
    AVGPOOL      = 3
    ELEMWISE_ADD = 4
    ELEMWISE_MUL = 5
    LUT_ACT      = 6
    DMA_2D_OP    = 7
    TRANSPOSE_2D = 8
    BMM_DYN      = 9
    LAYERNORM    = 10
    RMSNORM      = 11
    ROW_SOFTMAX  = 12


class DMAOpSubMode(IntEnum):
    """Sub-operation selector (`window_cfg[7:0]`) when `HWOpMode.DMA_2D_OP` is active."""
    COPY_2D     = 0  # 2D strided burst copy (`CONCAT`, `SLICE`, interior `PAD`).
    FILL_CONST  = 1  # 2D strided burst constant fill (`PAD` background `in_zp`).
    RESIZE_NN   = 2  # Integer `sh x sw` nearest-neighbor spatial upsampling.
    GATHER_ROWS = 3  # Streaming indirect row gather by `int32` index table at `in2_base`.


class HWFeature(IntFlag):
    """Orthogonal hardware capability bits & composite presets (single source of truth)."""
    CORE_BASE   = _CONTRACT_GEN.FEATURE_CORE_BASE
    POINTWISE   = _CONTRACT_GEN.HW_FEATURE_POINTWISE  # 0x01: 256B LUT, UINT8/asym ZP, HW ElemwiseAdd/Mul, 2D DMA ops.
    SPATIAL2D   = _CONTRACT_GEN.HW_FEATURE_SPATIAL2D  # 0x02: On-the-fly 2D sliding window (im2col/dilated, DWConv, Pool).
    TRANSFORMER = _CONTRACT_GEN.HW_FEATURE_TRANSFORMER  # 0x04: 2D Transpose, dynamic Act*Act BMM, LayerNorm/RMSNorm/Softmax.
    LOWBIT      = _CONTRACT_GEN.HW_FEATURE_LOWBIT  # 0x08: W4A8 INT4/UINT4 online unpack + group-wise scale.

    # Composite presets in the same namespace:
    CNN    = _CONTRACT_GEN.HW_FEATURE_PRESET_CNN  # 0x03 (Default)
    SEQ_TF = _CONTRACT_GEN.HW_FEATURE_PRESET_SEQ_TF  # 0x05
    VIT    = _CONTRACT_GEN.HW_FEATURE_PRESET_VIT  # 0x07
    FULL   = _CONTRACT_GEN.HW_FEATURE_PRESET_FULL  # 0x0F

    @classmethod
    def parse(cls, value: "HWFeature | int | str") -> "HWFeature":
        """Parse an integer, hex string, preset name, or `+`/`|`/`-` feature expression."""
        if isinstance(value, cls):
            return cls(int(value) & int(cls.FULL))
        if isinstance(value, int) and not isinstance(value, bool):
            if value < 0 or (value & ~int(cls.FULL)) != 0:
                raise ValueError(
                    f"Unsupported HWFeature bitmask 0x{value:x}; valid mask range is 0x0..0x{int(cls.FULL):x}."
                )
            return cls(value)
        if not isinstance(value, str):
            raise TypeError(f"Unsupported HWFeature type {type(value).__name__}: {value!r}")

        raw = value.strip()
        if not raw:
            raise ValueError("Empty HWFeature expression; expected e.g. 'CNN', 'CORE_BASE', or 'FULL'.")

        try:
            as_int = int(raw, 0)
            if as_int < 0 or (as_int & ~int(cls.FULL)) != 0:
                raise ValueError(
                    f"Unsupported HWFeature integer {raw!r}; valid range is 0x0..0x{int(cls.FULL):x}."
                )
            return cls(as_int)
        except ValueError as exc:
            if "valid range" in str(exc):
                raise

        token_map = {
            "0":           cls.CORE_BASE,
            "none":        cls.CORE_BASE,
            "base":        cls.CORE_BASE,
            "core_base":   cls.CORE_BASE,
            "pointwise":   cls.POINTWISE,
            "spatial2d":   cls.SPATIAL2D,
            "transformer": cls.TRANSFORMER,
            "lowbit":      cls.LOWBIT,
            "cnn":         cls.CNN,
            "seq_tf":      cls.SEQ_TF,
            "vit":         cls.VIT,
            "full":        cls.FULL,
        }

        normalized = raw.replace("|", "+").replace(",", "+")
        parts = re.split(r"(\+|\-)", normalized)
        acc = 0
        op = "+"
        saw_token = False
        for part in parts:
            tok = part.strip()
            if not tok:
                continue
            if tok in ("+", "-"):
                op = tok
                continue
            key = tok.lower()
            for prefix in ("litenpu_feat_", "hwfeature.", "feat_"):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    break
            if key in token_map:
                val = int(token_map[key])
            else:
                try:
                    val = int(tok, 0)
                except ValueError as exc:
                    raise ValueError(
                        f"Unknown HWFeature token {tok!r} in {value!r}; "
                        "valid names: CORE_BASE, POINTWISE, SPATIAL2D, TRANSFORMER, LOWBIT, CNN, SEQ_TF, VIT, FULL."
                    ) from exc
                if val < 0 or (val & ~int(cls.FULL)) != 0:
                    raise ValueError(f"Out-of-range HWFeature value {tok!r} in {value!r}.")
            saw_token = True
            if op == "+":
                acc |= val
            else:
                acc &= ~val
            op = "+"

        if not saw_token:
            raise ValueError(f"Invalid HWFeature expression {value!r}.")
        return cls(acc & int(cls.FULL))

    @classmethod
    def format_expr(cls, mask: "HWFeature | int") -> str:
        """Format a feature bitmask into its canonical preset or `+`-joined atomic expression."""
        m = int(mask) & int(cls.FULL)
        presets = {
            int(cls.CORE_BASE): "CORE_BASE",
            int(cls.CNN):       "CNN",
            int(cls.SEQ_TF):    "SEQ_TF",
            int(cls.VIT):       "VIT",
            int(cls.FULL):      "FULL",
        }
        if m in presets:
            return presets[m]
        names = []
        for bit, label in (
            (cls.POINTWISE,   "POINTWISE"),
            (cls.SPATIAL2D,   "SPATIAL2D"),
            (cls.TRANSFORMER, "TRANSFORMER"),
            (cls.LOWBIT,      "LOWBIT"),
        ):
            if m & int(bit):
                names.append(label)
        return "+".join(names) if names else "CORE_BASE"


class ModelSource(IntEnum):
    """Board-agnostic model package transport mechanisms."""
    EMBEDDED_C_ARRAY = 0  # Compiled into firmware / SRAM / simulation RAM init.
    HOST_UPLOAD      = 1  # Uploaded to DDR over JTAG-UART / UART / Wishbone bridge.
    SPI_FLASH_MMAP   = 2  # Memory-mapped SPI NOR flash region via LiteSPI.
    SDCARD_FAT32     = 3  # Loaded from FAT32 SD card via LiteSDCard + libfatfs.
    SERIAL_UART      = 4  # Loaded over LiteX UART (BIOS serialboot or framed LXSL hot-load).


class SerialCmd(IntEnum):
    """Framed runtime UART hot-load & scheduler control commands ('LXSL' protocol)."""
    PING         = 0x01
    LOAD_PKG     = 0x02
    LOAD_IN      = 0x03
    RUN          = 0x04
    WRITE_MEM    = 0x10
    READ_MEM     = 0x11
    ADD_JOB      = 0x12
    REMOVE_JOB   = 0x13
    QUERY_STATUS = 0x14
    SET_TABLE    = 0x15
    REBOOT       = 0x1F
    REPLY        = 0x80


LITENPU_SERIAL_CMD_PING         = int(SerialCmd.PING)
LITENPU_SERIAL_CMD_LOAD_PKG     = int(SerialCmd.LOAD_PKG)
LITENPU_SERIAL_CMD_LOAD_IN      = int(SerialCmd.LOAD_IN)
LITENPU_SERIAL_CMD_RUN          = int(SerialCmd.RUN)
LITENPU_SERIAL_CMD_WRITE_MEM    = int(SerialCmd.WRITE_MEM)
LITENPU_SERIAL_CMD_READ_MEM     = int(SerialCmd.READ_MEM)
LITENPU_SERIAL_CMD_ADD_JOB      = int(SerialCmd.ADD_JOB)
LITENPU_SERIAL_CMD_REMOVE_JOB   = int(SerialCmd.REMOVE_JOB)
LITENPU_SERIAL_CMD_QUERY_STATUS = int(SerialCmd.QUERY_STATUS)
LITENPU_SERIAL_CMD_SET_TABLE    = int(SerialCmd.SET_TABLE)
LITENPU_SERIAL_CMD_REBOOT       = int(SerialCmd.REBOOT)
LITENPU_SERIAL_CMD_REPLY        = int(SerialCmd.REPLY)


class JobState(IntEnum):
    """Job scheduler slot lifecycle states."""
    FREE      = 0
    WRITING   = 1
    PENDING   = 2
    RUNNING   = 3
    DONE      = 4
    ERROR     = 5
    CANCELLED = 6


class JobFlags(IntFlag):
    """Per-job execution and lifecycle flags."""
    NONE        = 0
    AUTO_FREE   = 1 << 0
    NO_CMD_RING = 1 << 1  # Force single-tile CSR dispatch (disables hardware CommandRing for A/B profiling).
    MULTI_IO    = 1 << 2  # Job uses multi-input / multi-output pointer tables (`PackageIOBinding` trailer).


class SchedDebugLevel(IntEnum):
    """Compile-time scheduler console telemetry & profiling verbosity (`LITENPU_SCHED_DEBUG`)."""
    SILENT  = 0  # Suppresses all boot/stage/telemetry text output (pure binary LXSL).
    INFO    = 1  # Default: stage transitions, completion progress & job/batch bottleneck breakdown.
    PROFILE = 2  # Verbose: adds per-layer shape, padding utilization & cycle/stall profiler.

    @classmethod
    def parse(cls, value: "SchedDebugLevel | int | str") -> "SchedDebugLevel":
        if isinstance(value, cls):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            try:
                return cls(value)
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported sched_debug={value!r}; expected 0/silent, 1/info, or 2/profile."
                ) from exc
        raw = str(value).strip().lower()
        alias_map = {
            "0":                           cls.SILENT,
            "silent":                      cls.SILENT,
            "off":                         cls.SILENT,
            "litenpu_sched_debug_silent":  cls.SILENT,
            "1":                           cls.INFO,
            "info":                        cls.INFO,
            "on":                          cls.INFO,
            "litenpu_sched_debug_info":    cls.INFO,
            "2":                           cls.PROFILE,
            "profile":                     cls.PROFILE,
            "verbose":                     cls.PROFILE,
            "litenpu_sched_debug_profile": cls.PROFILE,
        }
        if raw in alias_map:
            return alias_map[raw]
        raise ValueError(
            f"Unsupported sched_debug={value!r}; expected 0/silent, 1/info, or 2/profile."
        )

    @property
    def c_macro_name(self) -> str:
        return {
            SchedDebugLevel.SILENT:  "LITENPU_SCHED_DEBUG_SILENT",
            SchedDebugLevel.INFO:    "LITENPU_SCHED_DEBUG_INFO",
            SchedDebugLevel.PROFILE: "LITENPU_SCHED_DEBUG_PROFILE",
        }[self]


LITENPU_SCHED_DEBUG_SILENT  = int(SchedDebugLevel.SILENT)
LITENPU_SCHED_DEBUG_INFO    = int(SchedDebugLevel.INFO)
LITENPU_SCHED_DEBUG_PROFILE = int(SchedDebugLevel.PROFILE)


# Hardware Capability Descriptor -------------------------------------------------------------------

def _derive_dtypes_for_features(features: HWFeature) -> tuple[DType, ...]:
    dtypes = [DType.INT8]
    if HWFeature.POINTWISE in features:
        dtypes.append(DType.UINT8)
    if HWFeature.LOWBIT in features:
        dtypes.extend([DType.INT4, DType.UINT4])
    return tuple(dtypes)


def _dtypes_from_mask(mask: int) -> tuple[DType, ...]:
    out = []
    for dt in DType:
        if mask & (1 << int(dt)):
            out.append(dt)
    return tuple(out) if out else (DType.INT8,)


@dataclass(frozen=True)
class HardwareConfig:
    """Static parameterization of a synthesized LiteNPU Tile Engine instance."""
    abi_version:         int                        = LITENPU_ABI_VERSION
    tile_m:              int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_M
    tile_n:              int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_N
    tile_k:              int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_K
    simd_k:              int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_SIMD_K
    lanes_n:             int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_LANES_N
    dma_bus_width:       int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_DMA_BUS_WIDTH
    num_engines:         int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_NUM_ENGINES
    features:            HWFeature                  = HWFeature.CNN
    supported_dtypes:    tuple[DType, ...] | None   = None
    sp_linebuf_bytes:    int                        = 16384
    pw_chunk_bytes:      int                        = 1024
    onchip_arena_bytes:  int                        = 0
    phys_addr_width:     int                        = PHYS_ADDR_BITS
    mem_is_device_local: bool                       = False
    vram_bytes:          int                        = 0
    dma_phys_offset:     int                        = 0
    cmdq_fifo_depth:     int                        = 32
    max_ring_order:      int                        = CMDQ_MAX_RING_ORDER
    w4_dsp_lanes:           int | str | None           = "auto"
    small_ram_style:        str                        = "auto"
    norm_max_row_bytes:     int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_NORM_MAX_ROW_BYTES
    resize_max_pixel_bytes: int                        = _CONTRACT_GEN.GEOMETRY_DEFAULT_RESIZE_MAX_PIXEL_BYTES

    def __post_init__(self) -> None:
        parsed_feats = HWFeature.parse(self.features)
        object.__setattr__(self, "features", parsed_feats)
        if self.supported_dtypes is None:
            object.__setattr__(self, "supported_dtypes", _derive_dtypes_for_features(parsed_feats))
        else:
            object.__setattr__(self, "supported_dtypes", tuple(DType(int(d)) for d in self.supported_dtypes))
        w4_dsp = self.w4_dsp_lanes
        if w4_dsp is None:
            object.__setattr__(self, "w4_dsp_lanes", "auto")
        elif isinstance(w4_dsp, str):
            norm_w4 = w4_dsp.strip().lower()
            if norm_w4 == "auto":
                object.__setattr__(self, "w4_dsp_lanes", "auto")
            else:
                try:
                    object.__setattr__(self, "w4_dsp_lanes", int(norm_w4, 0))
                except ValueError as exc:
                    raise ValueError(
                        f"Unsupported w4_dsp_lanes={w4_dsp!r}; expected 'auto' or an integer in [0..lanes_n]."
                    ) from exc
        elif isinstance(w4_dsp, int) and not isinstance(w4_dsp, bool):
            object.__setattr__(self, "w4_dsp_lanes", int(w4_dsp))
        else:
            raise TypeError(f"Unsupported w4_dsp_lanes type {type(w4_dsp).__name__}: {w4_dsp!r}")

        ram_style = str(self.small_ram_style).strip().lower() if self.small_ram_style is not None else "auto"
        if ram_style not in ("auto", "block", "distributed"):
            raise ValueError(
                f"Unsupported small_ram_style={self.small_ram_style!r}; expected 'auto', 'block', or 'distributed'."
            )
        object.__setattr__(self, "small_ram_style", ram_style)

    def validate(self) -> None:
        if self.tile_m <= 0 or self.tile_n <= 0 or self.tile_k <= 0:
            raise ValueError("Tile dimensions (tile_m, tile_n, tile_k) must be positive.")
        if self.num_engines <= 0:
            raise ValueError("num_engines must be >= 1.")
        if self.tile_k % self.simd_k != 0:
            raise ValueError(f"tile_k ({self.tile_k}) must be a multiple of simd_k ({self.simd_k}).")
        if self.tile_n % self.lanes_n != 0:
            raise ValueError(f"tile_n ({self.tile_n}) must be a multiple of lanes_n ({self.lanes_n}).")
        if (self.simd_k * 8) > self.dma_bus_width or self.dma_bus_width not in _CONTRACT_GEN.DMA_BUS_WIDTHS:
            raise ValueError(
                f"dma_bus_width ({self.dma_bus_width}) must be 32/64/128/256 and >= simd_k*8 ({self.simd_k * 8})."
            )
        if HWFeature.LOWBIT in self.features and (self.tile_k % 2) != 0:
            raise ValueError(f"LOWBIT requires even tile_k, got {self.tile_k}.")
        dma_bytes = self.dma_bus_width // 8
        if self.sp_linebuf_bytes < 0 or (self.sp_linebuf_bytes > 0 and (self.sp_linebuf_bytes % dma_bytes) != 0):
            raise ValueError(
                f"sp_linebuf_bytes ({self.sp_linebuf_bytes}) must be 0 or a positive multiple of dma_bytes ({dma_bytes})."
            )
        if self.pw_chunk_bytes <= 0 or (self.pw_chunk_bytes % dma_bytes) != 0:
            raise ValueError(
                f"pw_chunk_bytes ({self.pw_chunk_bytes}) must be a positive multiple of dma_bytes ({dma_bytes})."
            )
        if (
            self.onchip_arena_bytes < 0 or
            (self.onchip_arena_bytes > 0 and (self.onchip_arena_bytes % max(dma_bytes, LITENPU_ALIGN_BYTES)) != 0) or
            self.onchip_arena_bytes > (_CONTRACT_GEN.ONCHIP_ARENA_KB_MAX * 1024)
        ):
            raise ValueError(
                f"onchip_arena_bytes ({self.onchip_arena_bytes}) must be 0 or a 64B-aligned size <= {_CONTRACT_GEN.ONCHIP_ARENA_KB_MAX * 1024}."
            )
        if self.phys_addr_width < _CONTRACT_GEN.PHYS_ADDR_BITS_MIN or self.phys_addr_width > _CONTRACT_GEN.PHYS_ADDR_BITS_MAX:
            raise ValueError(
                f"phys_addr_width ({self.phys_addr_width}) must be in "
                f"[{_CONTRACT_GEN.PHYS_ADDR_BITS_MIN}..{_CONTRACT_GEN.PHYS_ADDR_BITS_MAX}]."
            )
        if self.vram_bytes < 0:
            raise ValueError(f"vram_bytes ({self.vram_bytes}) must be >= 0.")
        if self.dma_phys_offset < 0 or self.dma_phys_offset > 0xFFFFFFFF_FFFFFFFF:
            raise ValueError(f"dma_phys_offset ({self.dma_phys_offset}) must be in [0..2^64-1].")
        if (
            self.cmdq_fifo_depth < _CONTRACT_GEN.CMDQ_FIFO_DEPTH_MIN
            or (self.cmdq_fifo_depth & (self.cmdq_fifo_depth - 1)) != 0
            or self.cmdq_fifo_depth > _CONTRACT_GEN.CMDQ_FIFO_DEPTH_MAX
        ):
            raise ValueError(
                f"cmdq_fifo_depth ({self.cmdq_fifo_depth}) must be a power of two in "
                f"[{_CONTRACT_GEN.CMDQ_FIFO_DEPTH_MIN}..{_CONTRACT_GEN.CMDQ_FIFO_DEPTH_MAX}]."
            )
        if self.max_ring_order < CMDQ_MIN_RING_ORDER or self.max_ring_order > _CONTRACT_GEN.CMDQ_MAX_RING_ORDER_LIMIT:
            raise ValueError(
                f"max_ring_order ({self.max_ring_order}) must be in "
                f"[{CMDQ_MIN_RING_ORDER}..{_CONTRACT_GEN.CMDQ_MAX_RING_ORDER_LIMIT}]."
            )
        if isinstance(self.w4_dsp_lanes, int) and (self.w4_dsp_lanes < 0 or self.w4_dsp_lanes > self.lanes_n):
            raise ValueError(f"w4_dsp_lanes ({self.w4_dsp_lanes}) must be 'auto' or in [0..{self.lanes_n}].")
        if self.small_ram_style not in ("auto", "block", "distributed"):
            raise ValueError(f"small_ram_style ({self.small_ram_style!r}) must be 'auto', 'block', or 'distributed'.")
        if (
            self.norm_max_row_bytes < _CONTRACT_GEN.NORM_MAX_ROW_BYTES_MIN or
            self.norm_max_row_bytes > _CONTRACT_GEN.NORM_MAX_ROW_BYTES_MAX or
            (self.norm_max_row_bytes % dma_bytes) != 0
        ):
            raise ValueError(
                f"norm_max_row_bytes ({self.norm_max_row_bytes}) must be in "
                f"[{_CONTRACT_GEN.NORM_MAX_ROW_BYTES_MIN}..{_CONTRACT_GEN.NORM_MAX_ROW_BYTES_MAX}] "
                f"and a multiple of dma_bytes ({dma_bytes})."
            )
        if (
            self.resize_max_pixel_bytes < _CONTRACT_GEN.RESIZE_MAX_PIXEL_BYTES_MIN or
            self.resize_max_pixel_bytes > _CONTRACT_GEN.RESIZE_MAX_PIXEL_BYTES_MAX or
            (self.resize_max_pixel_bytes % dma_bytes) != 0
        ):
            raise ValueError(
                f"resize_max_pixel_bytes ({self.resize_max_pixel_bytes}) must be in "
                f"[{_CONTRACT_GEN.RESIZE_MAX_PIXEL_BYTES_MIN}..{_CONTRACT_GEN.RESIZE_MAX_PIXEL_BYTES_MAX}] "
                f"and a multiple of dma_bytes ({dma_bytes})."
            )

    @property
    def onchip_arena_kb(self) -> int:
        return self.onchip_arena_bytes // 1024

    @property
    def vram_bytes_lo(self) -> int:
        return int(self.vram_bytes) & 0xFFFFFFFF

    @property
    def vram_bytes_hi(self) -> int:
        return (int(self.vram_bytes) >> 32) & 0xFFFFFFFF

    @property
    def dma_phys_offset_lo(self) -> int:
        return int(self.dma_phys_offset) & 0xFFFFFFFF

    @property
    def dma_phys_offset_hi(self) -> int:
        return (int(self.dma_phys_offset) >> 32) & 0xFFFFFFFF

    @property
    def topology_info_word(self) -> int:
        return pack_topology_info(
            mem_is_device_local = bool(self.mem_is_device_local),
            phys_addr_bits      = self.phys_addr_width,
            cmdq_fifo_depth     = self.cmdq_fifo_depth,
            max_ring_order      = self.max_ring_order,
            onchip_kb           = self.onchip_arena_kb,
        )

    @property
    def feature_mask(self) -> int:
        return int(self.features)

    @property
    def features_expr(self) -> str:
        return HWFeature.format_expr(self.features)

    @property
    def dtype_mask(self) -> int:
        mask = 0
        for dt in self.supported_dtypes:
            mask |= (1 << int(dt))
        return mask

    @property
    def hw_caps_word0(self) -> int:
        """32-bit CSR word 0: [31:24]=abi_version, [23:16]=simd_k, [15:8]=lanes_n, [7:0]=dma_bytes."""
        return (
            ((self.abi_version & 0xFF) << 24) |
            ((self.simd_k & 0xFF) << 16) |
            ((self.lanes_n & 0xFF) << 8) |
            ((self.dma_bus_width // 8) & 0xFF)
        )

    @property
    def hw_caps_word1(self) -> int:
        """32-bit CSR word 1: [31:24]=tile_m, [23:16]=tile_n, [15:8]=tile_k, [7:0]=num_engines."""
        return (
            ((self.tile_m & 0xFF) << 24) |
            ((self.tile_n & 0xFF) << 16) |
            ((self.tile_k & 0xFF) << 8) |
            (self.num_engines & 0xFF)
        )


def load_hw_config_from_dir(soc_or_hw_or_bundle_dir: Path | str) -> HardwareConfig:
    """Auto-discover `HardwareConfig` from a SoC build dir, `hw_manifest.json`, `bundle_manifest.json`, or `csr.csv`."""
    target = Path(soc_or_hw_or_bundle_dir).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Hardware / bundle path does not exist: {target}")

    manifest_obj: dict = {}
    csr_path: Path | None = None

    if target.is_file():
        if target.suffix.lower() == ".json":
            manifest_obj = json.loads(target.read_text(encoding="utf-8"))
        elif target.name.lower().endswith(".csv"):
            csr_path = target
        else:
            raise ValueError(f"Unsupported hardware config file: {target}")
    else:
        for mname in ("hw_manifest.json", "bundle_manifest.json"):
            cand = target / mname
            if cand.is_file():
                manifest_obj = json.loads(cand.read_text(encoding="utf-8"))
                break
        for ccand in (target / "csr.csv", target / "soc" / "csr.csv"):
            if ccand.is_file():
                csr_path = ccand
                break
        if not manifest_obj and csr_path is None:
            raise FileNotFoundError(
                f"Could not find hw_manifest.json, bundle_manifest.json, or csr.csv in {target}"
            )

    constants: dict[str, int | str] = {}
    if csr_path is not None and csr_path.is_file():
        with open(csr_path, "r", encoding="utf-8") as f:
            reader = csv.reader(line for line in f if line.strip() and not line.startswith("#"))
            for row in reader:
                if len(row) >= 3 and row[0] == "constant":
                    k, v = row[1].strip().lower(), row[2]
                    try:
                        constants[k] = int(v, 0)
                    except ValueError:
                        constants[k] = v

    m_cfg = manifest_obj.get("hw_config", manifest_obj if "tile_m" in manifest_obj else {})
    d_cfg = HardwareConfig()

    def _get_int(m_key: str, c_key: str, fallback: int) -> int:
        if m_key in m_cfg and m_cfg[m_key] is not None:
            return int(m_cfg[m_key])
        raw = constants.get(c_key)
        if isinstance(raw, int):
            return raw
        return fallback

    if "feature_mask" in m_cfg and m_cfg["feature_mask"] is not None:
        feats = HWFeature.parse(int(m_cfg["feature_mask"]))
    elif "features" in m_cfg and m_cfg["features"] is not None:
        feats = HWFeature.parse(m_cfg["features"])
    elif isinstance(constants.get("litenpu_feature_mask"), int):
        feats = HWFeature.parse(int(constants["litenpu_feature_mask"]))
    elif "litenpu_features_expr" in constants:
        feats = HWFeature.parse(str(constants["litenpu_features_expr"]).strip('"'))
    elif "dtype_mask" in m_cfg or "litenpu_dtype_mask" in constants:
        # Legacy manifest/csr.csv without explicit feature_mask: infer CORE_BASE if only INT8 is set.
        dm_legacy = _get_int("dtype_mask", "litenpu_dtype_mask", 1 << int(DType.INT8))
        feats = HWFeature.CNN if (dm_legacy & (1 << int(DType.UINT8))) else HWFeature.CORE_BASE
    else:
        feats = d_cfg.features

    dtypes_override: tuple[DType, ...] | None = None
    if "dtype_mask" in m_cfg and m_cfg["dtype_mask"] is not None:
        dtypes_override = _dtypes_from_mask(int(m_cfg["dtype_mask"]))
    elif isinstance(constants.get("litenpu_dtype_mask"), int):
        dtypes_override = _dtypes_from_mask(int(constants["litenpu_dtype_mask"]))

    onchip_bytes_val = _get_int("onchip_arena_bytes", "litenpu_onchip_arena_bytes", -1)
    if onchip_bytes_val < 0:
        onchip_kb_val = _get_int("onchip_arena_kb", "litenpu_onchip_arena_kb", -1)
        onchip_bytes_val = (onchip_kb_val * 1024) if onchip_kb_val >= 0 else d_cfg.onchip_arena_bytes

    vram_lo = _get_int("vram_bytes_lo", "litenpu_vram_bytes_lo", -1)
    vram_hi = _get_int("vram_bytes_hi", "litenpu_vram_bytes_hi", -1)
    if "vram_bytes" in m_cfg and m_cfg["vram_bytes"] is not None:
        vram_bytes_val = int(m_cfg["vram_bytes"])
    elif vram_lo >= 0 or vram_hi >= 0:
        vram_bytes_val = ((max(0, vram_hi) & 0xFFFFFFFF) << 32) | (max(0, vram_lo) & 0xFFFFFFFF)
    else:
        vram_bytes_val = d_cfg.vram_bytes

    dma_off_lo = _get_int("dma_phys_offset_lo", "litenpu_dma_phys_offset_lo", -1)
    dma_off_hi = _get_int("dma_phys_offset_hi", "litenpu_dma_phys_offset_hi", -1)
    if "dma_phys_offset" in m_cfg and m_cfg["dma_phys_offset"] is not None:
        dma_phys_offset_val = int(m_cfg["dma_phys_offset"])
    elif dma_off_lo >= 0 or dma_off_hi >= 0:
        dma_phys_offset_val = ((max(0, dma_off_hi) & 0xFFFFFFFF) << 32) | (max(0, dma_off_lo) & 0xFFFFFFFF)
    else:
        dma_phys_offset_val = d_cfg.dma_phys_offset

    mem_local_val = bool(
        m_cfg["mem_is_device_local"]
        if ("mem_is_device_local" in m_cfg and m_cfg["mem_is_device_local"] is not None) else
        _get_int("mem_is_device_local", "litenpu_mem_is_device_local", int(d_cfg.mem_is_device_local))
    )
    w4_dsp_lanes_val = (
        m_cfg["w4_dsp_lanes"]
        if ("w4_dsp_lanes" in m_cfg and m_cfg["w4_dsp_lanes"] is not None) else
        d_cfg.w4_dsp_lanes
    )
    small_ram_style_val = (
        str(m_cfg["small_ram_style"])
        if ("small_ram_style" in m_cfg and m_cfg["small_ram_style"] is not None) else
        d_cfg.small_ram_style
    )

    cfg = HardwareConfig(
        abi_version         = _get_int("abi_version",      "litenpu_hw_abi_version",   d_cfg.abi_version),
        tile_m              = _get_int("tile_m",           "litenpu_tile_m",           d_cfg.tile_m),
        tile_n              = _get_int("tile_n",           "litenpu_tile_n",           d_cfg.tile_n),
        tile_k              = _get_int("tile_k",           "litenpu_tile_k",           d_cfg.tile_k),
        simd_k              = _get_int("simd_k",           "litenpu_simd_k",           d_cfg.simd_k),
        lanes_n             = _get_int("lanes_n",          "litenpu_lanes_n",          d_cfg.lanes_n),
        dma_bus_width       = _get_int("dma_bus_width",    "litenpu_dma_bus_width",    d_cfg.dma_bus_width),
        num_engines         = _get_int("num_engines",      "litenpu_num_engines",      d_cfg.num_engines),
        features            = feats,
        supported_dtypes    = dtypes_override,
        sp_linebuf_bytes    = _get_int("sp_linebuf_bytes", "litenpu_sp_linebuf_bytes", d_cfg.sp_linebuf_bytes),
        pw_chunk_bytes      = _get_int("pw_chunk_bytes",   "litenpu_pw_chunk_bytes",   d_cfg.pw_chunk_bytes),
        onchip_arena_bytes  = onchip_bytes_val,
        phys_addr_width     = _get_int("phys_addr_width",  "litenpu_phys_addr_bits",   d_cfg.phys_addr_width),
        mem_is_device_local = mem_local_val,
        vram_bytes          = vram_bytes_val,
        dma_phys_offset     = dma_phys_offset_val,
        cmdq_fifo_depth        = _get_int("cmdq_fifo_depth",        "litenpu_cmdq_depth",             d_cfg.cmdq_fifo_depth),
        max_ring_order         = _get_int("max_ring_order",         "litenpu_max_ring_order",         d_cfg.max_ring_order),
        w4_dsp_lanes           = w4_dsp_lanes_val,
        small_ram_style        = small_ram_style_val,
        norm_max_row_bytes     = _get_int("norm_max_row_bytes",     "litenpu_norm_max_row_bytes",     d_cfg.norm_max_row_bytes),
        resize_max_pixel_bytes = _get_int("resize_max_pixel_bytes", "litenpu_resize_max_pixel_bytes", d_cfg.resize_max_pixel_bytes),
    )
    cfg.validate()
    return cfg


# Fixed-Point Requantization Math (TFLite Micro / CMSIS-NN Compatible) -----------------------------

def quantize_multiplier(real_multiplier: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose real positive scale ratio M = (S_x * S_w) / S_y into integer (mult_i32, shift_u8).

    For typical neural network layers where 0 < M < 1:
        M ~= (mult_i32 / 2^31) * 2^(-right_shift)
        with mult_i32 in [2^30, 2^31 - 1] (Q0.31 fixed-point) and total_rshift = 31 + right_shift.

    In general (including M >= 1 when output scale S_y is smaller than S_x * S_w):
        M = frexp(M) = q * 2^exp, with q in [0.5, 1.0)
        mult_i32 = round(q * 2^31)
        total_rshift = 31 - exp   (clamped >= 0; if exp > 31 raises ValueError).

    Returns
    -------
    mult_i32 : np.ndarray (dtype=int32)
    total_rshift_u8 : np.ndarray (dtype=uint8)
        Total right shift applied to `(acc_i64 * mult_i32)` with round-half-away-from-zero /
        round-half-up offset `(1 << (total_rshift - 1))`.
    """
    arr = np.asarray(real_multiplier, dtype=np.float64)
    scalar = arr.ndim == 0
    flat = arr.reshape(-1)

    mult_out  = np.zeros(flat.shape, dtype=np.int32)
    shift_out = np.zeros(flat.shape, dtype=np.uint8)

    for idx, val in enumerate(flat):
        if val < 0.0:
            raise ValueError(f"Quantization scale multiplier must be non-negative, got {val}.")
        if val == 0.0:
            mult_out[idx]  = 0
            shift_out[idx] = 0
            continue

        mantissa, exp = np.frexp(val)  # val = mantissa * 2**exp, mantissa in [0.5, 1.0)
        q_fixed = int(np.floor(mantissa * (1 << 31) + 0.5))
        if q_fixed == (1 << 31):
            q_fixed //= 2
            exp += 1

        total_rshift = 31 - int(exp)
        if total_rshift < 0:
            raise ValueError(
                f"Scale multiplier {val} requires negative total right-shift ({total_rshift}); "
                "check abnormal quantization scales."
            )
        if total_rshift > 62:
            mult_out[idx]  = 0
            shift_out[idx] = 0
        else:
            mult_out[idx]  = np.int32(q_fixed)
            shift_out[idx] = np.uint8(total_rshift)

    if scalar:
        return mult_out.reshape(()), shift_out.reshape(())
    return mult_out.reshape(arr.shape), shift_out.reshape(arr.shape)


def requantize_int32(
    acc_i32: np.ndarray,
    effective_bias_i32: np.ndarray,
    mult_i32: np.ndarray,
    total_rshift_u8: np.ndarray,
    zp_out: int,
    clamp_min: int = -128,
    clamp_max: int = 127,
    out_dtype: np.dtype = np.int8,
) -> np.ndarray:
    """Bit-exact reference epilogue shared by Python Golden Emulator (U3), C Runtime (U6), and RTL (U4).

    Formula per element (64-bit intermediate, zero floating-point operations):
        acc    = int64(acc_i32) + int64(effective_bias_i32)
        prod   = acc * int64(mult_i32)
        nudged = prod + (1 << (rshift - 1))   [if rshift > 0 else prod]
        scaled = (nudged >> rshift) + zp_out
        y      = clamp(scaled, clamp_min, clamp_max)
    """
    acc   = np.asarray(acc_i32, dtype=np.int64) + np.asarray(effective_bias_i32, dtype=np.int64)
    mult  = np.asarray(mult_i32, dtype=np.int64)
    shift = np.asarray(total_rshift_u8, dtype=np.int64)

    prod  = acc * mult
    round_offset = np.where(shift > 0, np.int64(1) << np.maximum(shift - 1, 0), np.int64(0))
    scaled = ((prod + round_offset) >> shift) + np.int64(zp_out)
    clamped = np.clip(scaled, clamp_min, clamp_max)
    return clamped.astype(out_dtype)


# Binary Model Package ABI (64-byte Header + 64-byte Layer Descriptors) ----------------------------

# `PackageHeader.flags` bit layout.
PKG_FLAGS_FEATURES_MASK   = 0xFF    # [7:0]   required HWFeature mask
PKG_FLAGS_SIMD_K_SHIFT    = 8       # [15:8]  simd_k (0 = wildcard, 1..127)
PKG_FLAGS_ONCHIP_KB_SHIFT = 16      # [31:16] required_onchip_kb
PKG_MAX_IO_BINDINGS       = 127


def pack_package_flags(required_features: int = 0, simd_k: int = 0, required_onchip_kb: int = 0) -> int:
    """Build `PackageHeader.flags` = `[7:0]` features | `[15:8]` simd_k | `[31:16]` onchip KiB."""
    feats = int(required_features)
    if feats < 0 or feats > PKG_FLAGS_FEATURES_MASK:
        raise ValueError(f"required_features 0x{feats:x} does not fit in flags[7:0].")
    sk = int(simd_k)
    if sk < 0 or sk > 127:
        raise ValueError(f"simd_k {sk} must be in 0..127 (0 = unspecified).")
    kb = int(required_onchip_kb)
    if kb < 0 or kb > 0xFFFF:
        raise ValueError(f"required_onchip_kb {kb} must fit in 16 bits.")
    return feats | (sk << PKG_FLAGS_SIMD_K_SHIFT) | (kb << PKG_FLAGS_ONCHIP_KB_SHIFT)

@dataclass
class PackageHeader:
    """64-byte little-endian header at offset 0 of `litenpu_pkg.bin` (package ABI v5; v4 accepted).

    `flags` layout: `[7:0]` = required `HWFeature` mask, `[15:8]` = `simd_k` the weights were packed for
    (`0` = unspecified / wildcard, `1..127`), `[31:16]` = `required_onchip_kb`.
    `reserved_u8` (byte offset 39) = `num_io_bindings` (`0` = legacy 1-in/1-out, no trailer; `<= 127`).
    Canonical layout: see `package_trailer_offset()` / `package_expected_bytes()`.
    """
    STRUCT_FMT = "<IIIIIIIIIbbbBBBBBIIIII"
    SIZE_BYTES = _CONTRACT_GEN.PACKAGE_HEADER_BYTES

    magic:            int = LITENPU_PKG_MAGIC
    abi_version:      int = LITENPU_PKG_ABI_VERSION
    flags:            int = 0
    num_layers:       int = 0
    arena_bytes:      int = 0  # Required DDR activation + im2col scratch arena size in bytes.
    input_offset:     int = 0  # Offset inside activation arena for primary model input tensor.
    input_bytes:      int = 0
    output_offset:    int = 0  # Offset inside activation arena for primary model output tensor.
    output_bytes:     int = 0
    tile_m:           int = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_M
    tile_n:           int = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_N
    tile_k:           int = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_K
    reserved_u8:      int = 0  # num_io_bindings (`PackageIOBinding` trailer records), uint8, <= 127.
    input_dtype:      int = int(DType.INT8)
    output_dtype:     int = int(DType.INT8)
    input_zp:         int = 0  # Encoded as 1 byte (int8 for INT8, uint8 mod 256 for UINT8).
    output_zp:        int = 0  # Encoded as 1 byte (int8 for INT8, uint8 mod 256 for UINT8).
    weights_offset:   int = 0  # Layer table always begins immediately at byte offset 64.
    weights_bytes:    int = 0
    epilogue_offset:  int = 0
    epilogue_bytes:   int = 0
    payload_crc32:    int = 0  # IEEE CRC32 over bytes [64 .. end_of_package).

    @property
    def layers_offset(self) -> int:
        return self.SIZE_BYTES

    @property
    def required_features(self) -> HWFeature:
        return HWFeature.parse(int(self.flags) & PKG_FLAGS_FEATURES_MASK)

    @property
    def simd_k(self) -> int:
        """`simd_k` the weight blob was packed for (`flags[15:8]`); `0` = unspecified / wildcard."""
        return (int(self.flags) >> PKG_FLAGS_SIMD_K_SHIFT) & 0xFF

    @property
    def num_io_bindings(self) -> int:
        return int(self.reserved_u8) & 0xFF

    @property
    def required_onchip_kb(self) -> int:
        return (int(self.flags) >> 16) & 0xFFFF

    @property
    def required_onchip_bytes(self) -> int:
        return self.required_onchip_kb * 1024

    def pack(self) -> bytes:
        assert struct.calcsize(self.STRUCT_FMT) == self.SIZE_BYTES
        return struct.pack(
            self.STRUCT_FMT,
            self.magic,
            self.abi_version,
            self.flags,
            self.num_layers,
            self.arena_bytes,
            self.input_offset,
            self.input_bytes,
            self.output_offset,
            self.output_bytes,
            self.tile_m,
            self.tile_n,
            self.tile_k,
            int(self.reserved_u8) & 0xFF,
            self.input_dtype & 0xFF,
            self.output_dtype & 0xFF,
            self.input_zp & 0xFF,
            self.output_zp & 0xFF,
            self.weights_offset,
            self.weights_bytes,
            self.epilogue_offset,
            self.epilogue_bytes,
            self.payload_crc32,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "PackageHeader":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for PackageHeader ({len(buf)} < {cls.SIZE_BYTES}).")
        fields = list(struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES]))
        in_dt  = fields[13] & 0xFF
        out_dt = fields[14] & 0xFF
        # Interpret input_zp / output_zp as uint8 when DType.UINT8, else signed int8 (-128..127).
        if in_dt != int(DType.UINT8):
            fields[15] = struct.unpack("<b", bytes([fields[15]]))[0]
        if out_dt != int(DType.UINT8):
            fields[16] = struct.unpack("<b", bytes([fields[16]]))[0]
        hdr = cls(*fields)
        if hdr.magic != LITENPU_PKG_MAGIC:
            raise ValueError(f"Invalid LiteNPU package magic: 0x{hdr.magic:08x}.")
        if not (LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED <= int(hdr.abi_version) <= LITENPU_PKG_ABI_VERSION):
            raise ValueError(
                f"Unsupported LiteNPU package ABI version {hdr.abi_version} "
                f"(expected {LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED}..{LITENPU_PKG_ABI_VERSION})."
            )
        return hdr


def _to_s8(val: int) -> int:
    b = int(val) & 0xFF
    return b - 256 if b >= 128 else b


def _from_s8_for_dtype(val: int, dt_code: int) -> int:
    if (dt_code & 0xFF) == int(DType.UINT8):
        return int(val) & 0xFF
    return _to_s8(val)


@dataclass
class LayerDesc:
    """64-byte little-endian descriptor per topological layer in `litenpu_pkg.bin`."""
    STRUCT_FMT = "<BBBBHHHHHHHHHHHHIIIIIIhhbbBBBBBB"
    SIZE_BYTES = _CONTRACT_GEN.LAYER_DESC_BYTES

    op_type:          int = int(OpType.GEMM)
    act_type:         int = int(ActType.NONE)
    in_dtype:         int = int(DType.INT8)
    w_dtype:          int = int(DType.INT8)

    out_dtype:        int = int(DType.INT8)     # uint16: [7:0]=DType, [10:8]=QuantScheme, [13]=in_onchip, [14]=in2_onchip, [15]=out_onchip.
    flags:            int = int(LayerFlags.HW_ACCELERATED)
    in_h:             int = 1
    in_w:             int = 1
    in_c:             int = 1                   # Logical input channels / K.
    out_h:            int = 1
    out_w:            int = 1
    out_c:            int = 1                   # Logical output channels / N.
    m_padded:         int = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_M  # Padded M (multiple of tile_m for HW ops).
    n_padded:         int = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_N  # Padded N (multiple of tile_n for HW ops).
    k_padded:         int = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_K  # Padded K (multiple of tile_k for HW ops).
    kernel_packed:    int = 0                   # Low 4b of (kh, kw, sh, sw): [15:12]=kh[3:0], [11:8]=kw[3:0], [7:4]=sh[3:0], [3:0]=sw[3:0]; bit 4 MSB in reserved1[7:4].

    in_arena_off:     int = 0                   # Byte offset in activation arena.
    in2_arena_off:    int = 0                   # Secondary input offset (ELEMWISE_ADD/MUL) or im2col scratch offset.
    out_arena_off:    int = 0                   # Output byte offset in activation arena.
    weight_pkg_off:   int = 0                   # Byte offset from start of weights blob.
    epilogue_pkg_off: int = 0                   # Byte offset from start of epilogue table blob.
    pads_packed:      int = 0                   # [31:24]=pad_t, [23:16]=pad_l, [15:8]=pad_b, [7:0]=pad_r.

    clamp_min:        int = -128
    clamp_max:        int = 127
    in_zp:            int = 0
    out_zp:           int = 0
    reserved0:        int = 0                   # dilation_packed / pool_needs_requant / pre_lut_dtype; REDUCE_OP: reduce_mode (`REDUCE_MODE_*`); WHERE_SELECT: bit0 = x/y are epilogue constants (reserved5 bits 0/1 = 256B LUT each), bit2 = INT32 cond; GATHER/SOFTMAX/TRANSPOSE: sub-mode bits
    reserved1:        int = 0                   # param_u8 (spatial: [7:4]=MSB bit 4 of kh,kw,sh,sw; resize/prelu/lut: param_u8, pre_lut_zp, etc.)
    reserved2:        int = 0                   # in2_zp / pad_val_byte
    reserved3:        int = 0                   # aux_u16 low byte (group, concat/slice c_offset; GROUPNORM: num_groups; WHERE_SELECT: broadcast mask cond[1:0]/x[3:2]/y[5:4])
    reserved4:        int = 0                   # aux_u16 high byte
    reserved5:        int = 0                   # sub_flags (SUBFLAG_IN2_UINT8, SUBFLAG_STRIDED_IN2)

    @property
    def out_dtype_code(self) -> int:
        return self.out_dtype & 0xFF

    @property
    def quant_scheme_code(self) -> int:
        return (self.out_dtype >> 8) & 0x07

    @property
    def in_onchip(self) -> bool:
        return (self.out_dtype & LAYER_SPACE_IN_ONCHIP) != 0

    @property
    def in2_onchip(self) -> bool:
        return (self.out_dtype & LAYER_SPACE_IN2_ONCHIP) != 0

    @property
    def out_onchip(self) -> bool:
        return (self.out_dtype & LAYER_SPACE_OUT_ONCHIP) != 0

    @property
    def in2_dtype_code(self) -> int:
        return int(DType.UINT8) if (self.reserved5 & SUBFLAG_IN2_UINT8) else int(DType.INT8)

    @property
    def in_zp_val(self) -> int:
        return _from_s8_for_dtype(self.in_zp, self.in_dtype)

    @property
    def out_zp_val(self) -> int:
        return _from_s8_for_dtype(self.out_zp, self.out_dtype_code)

    @property
    def in2_zp_val(self) -> int:
        return _from_s8_for_dtype(self.reserved2, self.in2_dtype_code)

    @property
    def aux_u16(self) -> int:
        return (self.reserved3 & 0xFF) | ((self.reserved4 & 0xFF) << 8)

    @staticmethod
    def pack_aux_u16(val: int) -> tuple[int, int]:
        v = int(val) & 0xFFFF
        return v & 0xFF, (v >> 8) & 0xFF

    @staticmethod
    def pack_kernel(kh: int, kw: int, sh: int = 1, sw: int = 1) -> int:
        return ((kh & 0xF) << 12) | ((kw & 0xF) << 8) | ((sh & 0xF) << 4) | (sw & 0xF)

    @staticmethod
    def pack_kernel_ext(kh: int, kw: int, sh: int = 1, sw: int = 1) -> tuple[int, int]:
        """Pack 5-bit `(kh, kw, sh, sw)` in `0..31` into `(kernel_packed_u16, reserved1_hi_nibble_u8)`."""
        for name, val in (("kh", kh), ("kw", kw), ("sh", sh), ("sw", sw)):
            if int(val) < 0 or int(val) > 31:
                raise ValueError(f"5-bit kernel/stride parameter {name}={val} must be in [0..31].")
        ikh, ikw, ish, isw = int(kh), int(kw), int(sh), int(sw)
        kp_u16 = LayerDesc.pack_kernel(ikh, ikw, ish, isw)
        hi_u8 = (
            (((ikh >> 4) & 1) << 7) |
            (((ikw >> 4) & 1) << 6) |
            (((ish >> 4) & 1) << 5) |
            (((isw >> 4) & 1) << 4)
        )
        return kp_u16, hi_u8

    def unpack_kernel(self) -> tuple[int, int, int, int]:
        """Unpack `(kh, kw, sh, sw)` combining `kernel_packed` with `reserved1[7:4]` on spatial ops."""
        kh = (int(self.kernel_packed) >> 12) & 0xF
        kw = (int(self.kernel_packed) >> 8) & 0xF
        sh = (int(self.kernel_packed) >> 4) & 0xF
        sw = int(self.kernel_packed) & 0xF
        if int(self.op_type) in (
            int(OpType.CONV2D),
            int(OpType.DEPTHWISE_CONV2D),
            int(OpType.MAXPOOL2D),
            int(OpType.AVGPOOL2D),
        ):
            hi = int(self.reserved1) & 0xFF
            kh |= ((hi >> 7) & 1) << 4
            kw |= ((hi >> 6) & 1) << 4
            sh |= ((hi >> 5) & 1) << 4
            sw |= ((hi >> 4) & 1) << 4
        return kh, kw, sh, sw

    @staticmethod
    def pack_pads(top: int, left: int, bottom: int, right: int) -> int:
        return (
            ((top & 0xFF) << 24) |
            ((left & 0xFF) << 16) |
            ((bottom & 0xFF) << 8) |
            (right & 0xFF)
        )

    def pack(self) -> bytes:
        assert struct.calcsize(self.STRUCT_FMT) == self.SIZE_BYTES
        return struct.pack(
            self.STRUCT_FMT,
            self.op_type & 0xFF,
            self.act_type & 0xFF,
            self.in_dtype & 0xFF,
            self.w_dtype & 0xFF,
            self.out_dtype & 0xFFFF,
            self.flags & 0xFFFF,
            self.in_h,
            self.in_w,
            self.in_c,
            self.out_h,
            self.out_w,
            self.out_c,
            self.m_padded,
            self.n_padded,
            self.k_padded,
            self.kernel_packed,
            self.in_arena_off,
            self.in2_arena_off,
            self.out_arena_off,
            self.weight_pkg_off,
            self.epilogue_pkg_off,
            self.pads_packed,
            int(self.clamp_min),
            int(self.clamp_max),
            _to_s8(self.in_zp),
            _to_s8(self.out_zp),
            self.reserved0 & 0xFF,
            self.reserved1 & 0xFF,
            self.reserved2 & 0xFF,
            self.reserved3 & 0xFF,
            self.reserved4 & 0xFF,
            self.reserved5 & 0xFF,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "LayerDesc":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for LayerDesc ({len(buf)} < {cls.SIZE_BYTES}).")
        return cls(*struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES]))


@dataclass
class ChannelEpilogue:
    """12-byte little-endian per-output-channel requantization record in epilogue table."""
    STRUCT_FMT = "<iiBbBB"
    SIZE_BYTES = _CONTRACT_GEN.CHANNEL_EPILOGUE_BYTES

    effective_bias: int = 0
    mult:           int = 0
    rshift:         int = 0
    w_zp:           int = 0  # Signed int8 shifted weight zero-point (`z'_w`) when `ASYM_WEIGHT_ZP`.

    def pack(self) -> bytes:
        assert struct.calcsize(self.STRUCT_FMT) == self.SIZE_BYTES
        return struct.pack(
            self.STRUCT_FMT,
            int(self.effective_bias),
            int(self.mult),
            int(self.rshift) & 0xFF,
            _to_s8(self.w_zp),
            0, 0,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "ChannelEpilogue":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for ChannelEpilogue ({len(buf)} < {cls.SIZE_BYTES}).")
        eff_bias, mult, rshift, w_zp, _, _ = struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES])
        return cls(effective_bias=eff_bias, mult=mult, rshift=rshift, w_zp=w_zp)


# Multi-IO Package Trailer ABI (64-byte I/O Binding Records) ----------------------------------------

IO_DIR_INPUT       = 0
IO_DIR_OUTPUT      = 1
IO_DIR_STATE_INOUT = 2

IO_LAYOUT_RAW      = 0  # Row-major / NHWC / sequence / flat (no axis permutation)
IO_LAYOUT_NCHW     = 1  # Logical [N, C, H, W] mapped to internal [N, H, W, C]
IO_LAYOUT_NCL      = 2  # Logical [N, C, L] mapped to internal [N, L, C]

# Package ABI v5 input-prepack kinds (`PackageIOBinding.prepack_kind`, reserved[1]).
IO_PREPACK_NONE             = 0  # No prepack: caller supplies internal-native bytes (legacy v4 behavior).
IO_PREPACK_CH_PAD_NHWC      = 1  # Source rows `[rows, C]` (native NHWC/NLC logical layout) -> internal
                                 # `[rows, row_stride_bytes]` rows, trailing channels filled with
                                 # `prepack_pad_value` (raw input zero-point byte).
IO_PREPACK_KIND_NAMES = {
    IO_PREPACK_NONE:        "NONE",
    IO_PREPACK_CH_PAD_NHWC: "CH_PAD_NHWC",
}


def dtype_element_bytes(dtype: int | DType) -> int:
    """Return unpacked element byte size for IO dtype codes (`INT4/UINT4` packed -> 1)."""
    try:
        dt = DType(int(dtype))
    except (TypeError, ValueError):
        return 0
    if dt in (DType.INT4, DType.UINT4):
        return 1
    return max(1, (int(dt.bitwidth) + 7) // 8)


def io_binding_requires_prepack(b: "PackageIOBinding") -> bool:
    return int(getattr(b, "prepack_kind", IO_PREPACK_NONE)) != IO_PREPACK_NONE


def io_binding_logical_channels(b: "PackageIOBinding") -> int:
    """Return logical channel count for a binding using its declared layout/shape."""
    ndim  = max(1, min(4, int(b.ndim)))
    shape = [int(b.shape0), int(b.shape1), int(b.shape2), int(b.shape3)][:ndim]
    layout = int(b.layout)
    if layout in (IO_LAYOUT_NCHW, IO_LAYOUT_NCL) and ndim >= 2:
        return max(0, shape[1])
    return max(0, shape[-1])


def io_binding_logical_rows(b: "PackageIOBinding") -> int:
    """Return logical row count (`N*H*W` / `N*L` / flattened rows) for a binding."""
    ndim  = max(1, min(4, int(b.ndim)))
    shape = [int(b.shape0), int(b.shape1), int(b.shape2), int(b.shape3)][:ndim]
    layout = int(b.layout)
    if layout == IO_LAYOUT_NCHW and ndim >= 4:
        return max(0, shape[0] * shape[2] * shape[3])
    if layout == IO_LAYOUT_NCHW and ndim == 3:
        return max(0, shape[0] * shape[2])
    if layout == IO_LAYOUT_NCL and ndim >= 3:
        return max(0, shape[0] * shape[2])
    prod = 1
    for v in shape:
        if v <= 0:
            return 0
        prod *= v
    ch = io_binding_logical_channels(b)
    if ch <= 0 or (prod % ch) != 0:
        return 0
    return max(0, prod // ch)


def io_binding_storage_bytes(b: "PackageIOBinding") -> int:
    """Return bytes occupied by this binding inside the internal arena/staging buffer.

    For legacy/no-prepack bindings this equals `byte_size` (logical bytes). For channel-prepack
    bindings it is `rows * row_stride_bytes` (padded channel rows).
    """
    if not io_binding_requires_prepack(b):
        return int(b.byte_size)
    if int(b.prepack_kind) != IO_PREPACK_CH_PAD_NHWC:
        raise ValueError(f"Unsupported IO prepack kind {int(b.prepack_kind)}.")
    if int(b.dtype) not in (int(DType.INT8), int(DType.UINT8)):
        raise ValueError(f"CH_PAD_NHWC prepack requires INT8/UINT8 dtype, got {int(b.dtype)}.")
    elem = dtype_element_bytes(int(b.dtype))
    if elem != 1:
        raise ValueError(f"CH_PAD_NHWC prepack requires 8-bit IO dtype, got {int(b.dtype)}.")
    rows = io_binding_logical_rows(b)
    ch   = io_binding_logical_channels(b)
    rs   = int(b.row_stride_bytes)
    if rows <= 0 or ch <= 0 or rs < ch * elem or rs > 0xFFFFFFFF:
        raise ValueError(
            f"Invalid prepack geometry rows={rows}, logical_ch={ch}, row_stride_bytes={rs}."
        )
    logical_bytes = rows * ch * elem
    if int(b.byte_size) != logical_bytes:
        raise ValueError(
            f"Prepack binding byte_size={int(b.byte_size)} != logical {rows}*{ch}*{elem}={logical_bytes}."
        )
    storage_bytes = rows * rs
    if storage_bytes > 0xFFFFFFFF:
        raise ValueError(f"Prepack storage bytes {storage_bytes} exceeds 32-bit limit.")
    return storage_bytes


def prepack_io_bytes(b: "PackageIOBinding", data: bytes | bytearray | memoryview | np.ndarray) -> bytes:
    """Apply the package ABI v5 input-prepack contract to logical native-layout bytes.

    Returns internal arena bytes (logical bytes for no-prepack bindings; `[rows, row_stride_bytes]`
    with trailing channels filled from `prepack_pad_value` for `CH_PAD_NHWC`).
    """
    raw = np.ascontiguousarray(data).view(np.uint8).reshape(-1).tobytes() if isinstance(data, np.ndarray) else bytes(data)
    if not io_binding_requires_prepack(b):
        return raw
    if len(raw) != int(b.byte_size):
        raise ValueError(f"Prepack input length {len(raw)} != logical byte_size {int(b.byte_size)}.")
    if int(b.prepack_kind) != IO_PREPACK_CH_PAD_NHWC:
        raise ValueError(f"Unsupported IO prepack kind {int(b.prepack_kind)}.")
    if int(b.dtype) not in (int(DType.INT8), int(DType.UINT8)):
        raise ValueError(f"CH_PAD_NHWC prepack requires INT8/UINT8 dtype, got {int(b.dtype)}.")
    elem = dtype_element_bytes(int(b.dtype))
    if elem != 1:
        raise ValueError(f"CH_PAD_NHWC prepack requires 8-bit IO dtype, got {int(b.dtype)}.")
    rows = io_binding_logical_rows(b)
    ch   = io_binding_logical_channels(b)
    rs   = int(b.row_stride_bytes)
    storage_bytes = io_binding_storage_bytes(b)
    pad_b = int(b.prepack_pad_value) & 0xFF
    out = bytearray([pad_b] * storage_bytes)
    logical_row_bytes = ch * elem
    for r in range(rows):
        src_off = r * logical_row_bytes
        dst_off = r * rs
        out[dst_off:dst_off + logical_row_bytes] = raw[src_off:src_off + logical_row_bytes]
    return bytes(out)


@dataclass
class PackageIOBinding:
    """64-byte little-endian I/O tensor binding descriptor stored in the optional package trailer.

    `PackageHeader.reserved_u8` stores `num_io_bindings` (`0` for legacy 1-in/1-out packages without trailer;
    `1..127` places that many 64-byte records at `trailer_off = align_up(max(64 + num_layers*64,
    weights_offset + weights_bytes, epilogue_offset + epilogue_bytes), 64)` (see `package_trailer_layout`),
    inside the CRC32 range. Byte offset 60..63 (`reserved[0..3]`) encode `layout` (`IO_LAYOUT_*`),
    `prepack_kind` (`IO_PREPACK_*`), `prepack_pad_value` (raw fill byte), and `prepack_flags`.
    Package ABI v4 records leave reserved[1..3] zero, which decodes as `IO_PREPACK_NONE`.
    """
    STRUCT_FMT = "<BBBBIIIfIIII24sBBBB"
    SIZE_BYTES = _CONTRACT_GEN.IO_BINDING_BYTES

    direction:        int   = IO_DIR_INPUT
    dtype:            int   = int(DType.INT8)
    zp:               int   = 0
    ndim:             int   = 4
    arena_offset:     int   = 0
    byte_size:        int   = 0
    row_stride_bytes: int   = 0
    scale:            float = 1.0
    shape0:           int   = 1
    shape1:           int   = 1
    shape2:           int   = 1
    shape3:           int   = 1
    name:             str   = ""
    layout:           int   = IO_LAYOUT_RAW
    prepack_kind:     int   = IO_PREPACK_NONE
    prepack_pad_value: int  = 0
    prepack_flags:    int   = 0

    def pack(self) -> bytes:
        assert struct.calcsize(self.STRUCT_FMT) == self.SIZE_BYTES
        dt = int(self.dtype) & 0xFF
        zp_u8 = (int(self.zp) & 0xFF) if dt == int(DType.UINT8) else (_to_s8(self.zp) & 0xFF)
        name_bytes = str(self.name).encode("utf-8")[:24].ljust(24, b"\x00")
        return struct.pack(
            self.STRUCT_FMT,
            int(self.direction) & 0xFF,
            dt,
            zp_u8,
            int(self.ndim) & 0xFF,
            int(self.arena_offset) & 0xFFFFFFFF,
            int(self.byte_size) & 0xFFFFFFFF,
            int(self.row_stride_bytes) & 0xFFFFFFFF,
            float(self.scale),
            int(self.shape0) & 0xFFFFFFFF,
            int(self.shape1) & 0xFFFFFFFF,
            int(self.shape2) & 0xFFFFFFFF,
            int(self.shape3) & 0xFFFFFFFF,
            name_bytes,
            int(self.layout) & 0xFF,
            int(self.prepack_kind) & 0xFF,
            int(self.prepack_pad_value) & 0xFF,
            int(self.prepack_flags) & 0xFF,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "PackageIOBinding":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for PackageIOBinding ({len(buf)} < {cls.SIZE_BYTES}).")
        fields = list(struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES]))
        dt = int(fields[1]) & 0xFF
        fields[2] = _from_s8_for_dtype(fields[2], dt)
        raw_name = fields[12]
        fields[12] = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        fields[13] = int(fields[13]) & 0xFF
        fields[14] = int(fields[14]) & 0xFF
        fields[15] = int(fields[15]) & 0xFF
        fields[16] = int(fields[16]) & 0xFF
        return cls(*fields)


def pack_package_io_bindings(bindings: list[PackageIOBinding] | tuple[PackageIOBinding, ...]) -> bytes:
    """Serialize a sequence of `PackageIOBinding` records into a 64-byte-aligned trailer blob."""
    return b"".join(b.pack() for b in bindings)


def package_trailer_layout(hdr: PackageHeader) -> tuple[int, int, int]:
    """Canonical package layout rule shared by common / packer / emulator / C runtime / C driver.

    Returns `(trailer_off, io_cnt, expected_bytes)` where
        base_end    = max(64 + num_layers*64, weights_offset + weights_bytes, epilogue_offset + epilogue_bytes)
        trailer_off = align_up(base_end, 64)
        io_cnt      = hdr.reserved_u8 & 0xFF  (must be <= 127)
        expected    = trailer_off + io_cnt * 64      (payload CRC32 covers `[64, expected)`)
    Raises `ValueError` for >127 bindings, 32-bit overflow, or blobs overlapping the layer table.
    """
    layers_end = PackageHeader.SIZE_BYTES + int(hdr.num_layers) * LayerDesc.SIZE_BYTES
    w_off, w_bytes = int(hdr.weights_offset), int(hdr.weights_bytes)
    e_off, e_bytes = int(hdr.epilogue_offset), int(hdr.epilogue_bytes)
    if (w_bytes != 0 and w_off < layers_end) or (e_bytes != 0 and e_off < layers_end):
        raise ValueError("Package weights/epilogue blob overlaps the layer descriptor table.")
    base_end = max(layers_end, w_off + w_bytes, e_off + e_bytes)
    trailer_off = align_up(base_end, LITENPU_ALIGN_BYTES)
    io_cnt = int(hdr.reserved_u8) & 0xFF
    if io_cnt > PKG_MAX_IO_BINDINGS:
        raise ValueError(f"Package declares {io_cnt} I/O bindings (max {PKG_MAX_IO_BINDINGS}).")
    expected = trailer_off + io_cnt * PackageIOBinding.SIZE_BYTES
    if expected > 0xFFFFFFFF:
        raise ValueError("Package size exceeds 32-bit limit.")
    return trailer_off, io_cnt, expected


def package_trailer_offset(hdr: PackageHeader) -> int:
    """Byte offset of the `PackageIOBinding` trailer (canonical rule, see `package_trailer_layout`)."""
    return package_trailer_layout(hdr)[0]


def package_expected_bytes(hdr: PackageHeader) -> int:
    """Total package bytes (header + payload + trailer) covered by `[64, n)` CRC32."""
    return package_trailer_layout(hdr)[2]


def unpack_package_io_bindings(pkg_bytes: bytes, hdr: PackageHeader) -> list[PackageIOBinding]:
    """Decode `hdr.reserved_u8` 64-byte `PackageIOBinding` records from a package buffer."""
    trailer_off, count, need_bytes = package_trailer_layout(hdr)
    if count == 0:
        return []
    if len(pkg_bytes) < need_bytes:
        raise ValueError(
            f"Package buffer too short for {count} PackageIOBinding records ({len(pkg_bytes)} < {need_bytes})."
        )
    return [
        PackageIOBinding.unpack(
            pkg_bytes[
                trailer_off + i * PackageIOBinding.SIZE_BYTES :
                trailer_off + (i + 1) * PackageIOBinding.SIZE_BYTES
            ]
        )
        for i in range(count)
    ]


# Binary Job Scheduler ABI (64-byte Table Header + 64-byte Job Descriptors) ------------------------

@dataclass
class JobTableHeader:
    """64-byte little-endian header at offset 0 of a DDR job scheduler table (`litenpu_job_table_t`)."""
    STRUCT_FMT = "<IIIiIIiiIIIIIIII"
    SIZE_BYTES = 64

    magic:               int = LITENPU_JOB_MAGIC
    abi_version:         int = LITENPU_JOB_ABI_VERSION
    capacity:            int = 64
    boot_pending:        int = 0
    default_arena_addr:  int = 0
    default_arena_bytes: int = 0
    active_slot:         int = -1
    active_job_id:       int = -1
    next_seq:            int = 0
    completed_jobs:      int = 0
    failed_jobs:         int = 0
    cancelled_jobs:      int = 0
    flags:               int = 0
    reserved0:           int = 0
    reserved1:           int = 0
    reserved2:           int = 0

    def pack(self) -> bytes:
        assert struct.calcsize(self.STRUCT_FMT) == self.SIZE_BYTES
        return struct.pack(
            self.STRUCT_FMT,
            int(self.magic) & 0xFFFFFFFF,
            int(self.abi_version) & 0xFFFFFFFF,
            int(self.capacity) & 0xFFFFFFFF,
            int(self.boot_pending),
            int(self.default_arena_addr) & 0xFFFFFFFF,
            int(self.default_arena_bytes) & 0xFFFFFFFF,
            int(self.active_slot),
            int(self.active_job_id),
            int(self.next_seq) & 0xFFFFFFFF,
            int(self.completed_jobs) & 0xFFFFFFFF,
            int(self.failed_jobs) & 0xFFFFFFFF,
            int(self.cancelled_jobs) & 0xFFFFFFFF,
            int(self.flags) & 0xFFFFFFFF,
            int(self.reserved0) & 0xFFFFFFFF,
            int(self.reserved1) & 0xFFFFFFFF,
            int(self.reserved2) & 0xFFFFFFFF,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "JobTableHeader":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for JobTableHeader ({len(buf)} < {cls.SIZE_BYTES}).")
        hdr = cls(*struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES]))
        if hdr.magic != LITENPU_JOB_MAGIC:
            raise ValueError(f"Invalid LiteNPU job table magic: 0x{hdr.magic:08x}.")
        if hdr.abi_version != LITENPU_JOB_ABI_VERSION:
            raise ValueError(
                f"Unsupported LiteNPU job table ABI version {hdr.abi_version} "
                f"(expected {LITENPU_JOB_ABI_VERSION})."
            )
        return hdr


@dataclass
class JobDesc:
    """64-byte little-endian per-slot job descriptor (`litenpu_job_desc_t`)."""
    STRUCT_FMT = "<IBbHIIIIIIIIiIQQ"
    SIZE_BYTES = 64

    job_id:          int = 0
    state:           int = int(JobState.FREE)
    priority:        int = 0
    flags:           int = int(JobFlags.NONE)
    submit_seq:      int = 0
    pkg_addr:        int = 0
    pkg_bytes:       int = 0
    input_addr:      int = 0
    output_addr:     int = 0
    arena_addr:      int = 0
    arena_bytes:     int = 0
    max_k_chunk:     int = 0
    result_rc:       int = 0
    cpu_cycles:      int = 0
    hw_cycles:       int = 0
    hw_stall_cycles: int = 0

    def pack(self) -> bytes:
        assert struct.calcsize(self.STRUCT_FMT) == self.SIZE_BYTES
        return struct.pack(
            self.STRUCT_FMT,
            int(self.job_id) & 0xFFFFFFFF,
            int(self.state) & 0xFF,
            int(self.priority),
            int(self.flags) & 0xFFFF,
            int(self.submit_seq) & 0xFFFFFFFF,
            int(self.pkg_addr) & 0xFFFFFFFF,
            int(self.pkg_bytes) & 0xFFFFFFFF,
            int(self.input_addr) & 0xFFFFFFFF,
            int(self.output_addr) & 0xFFFFFFFF,
            int(self.arena_addr) & 0xFFFFFFFF,
            int(self.arena_bytes) & 0xFFFFFFFF,
            int(self.max_k_chunk) & 0xFFFFFFFF,
            int(self.result_rc),
            int(self.cpu_cycles) & 0xFFFFFFFF,
            int(self.hw_cycles) & 0xFFFFFFFFFFFFFFFF,
            int(self.hw_stall_cycles) & 0xFFFFFFFFFFFFFFFF,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "JobDesc":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for JobDesc ({len(buf)} < {cls.SIZE_BYTES}).")
        return cls(*struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES]))


@dataclass(init=False)
class HWTileDesc:
    """64-byte (`16 x uint32`, `512-bit`) little-endian hardware `CommandRing` tile descriptor (`litenpu_hw_tile_desc_t`)."""
    STRUCT_FMT = "<16I"
    SIZE_BYTES = _CONTRACT_GEN.HW_DESC_BYTES

    flags:          int = 0
    in_base:        int = 0
    weight_base:    int = 0
    epi_base:       int = 0
    out_base:       int = 0
    in_row_stride:  int = 0
    out_row_stride: int = 0
    k_len:          int = 0
    quant_cfg:      int = 0
    in2_base:       int = 0
    in2_stride:     int = 0
    spatial_cfg:    int = 0
    window_cfg:     int = 0
    pad_zp_cfg:     int = 0
    tile_coord:     int = 0
    addr_space_cfg: int = 0

    def __init__(
        self,
        flags:          int = 0,
        in_base:        int = 0,
        weight_base:    int = 0,
        epi_base:       int = 0,
        out_base:       int = 0,
        in_row_stride:  int = 0,
        out_row_stride: int = 0,
        k_len:          int = 0,
        quant_cfg:      int = 0,
        in2_base:       int = 0,
        in2_stride:     int = 0,
        spatial_cfg:    int = 0,
        window_cfg:     int = 0,
        pad_zp_cfg:     int = 0,
        tile_coord:     int = 0,
        addr_space_cfg: int = 0,
        *,
        desc_meta:      int | None = None,
    ) -> None:
        self.flags          = int(flags)
        self.in_base        = int(in_base)
        self.weight_base    = int(weight_base)
        self.epi_base       = int(epi_base)
        self.out_base       = int(out_base)
        self.in_row_stride  = int(in_row_stride)
        self.out_row_stride = int(out_row_stride)
        self.k_len          = int(k_len)
        self.quant_cfg      = int(quant_cfg)
        self.in2_base       = int(in2_base)
        self.in2_stride     = int(in2_stride)
        self.spatial_cfg    = int(spatial_cfg)
        self.window_cfg     = int(window_cfg)
        self.pad_zp_cfg     = int(pad_zp_cfg)
        self.tile_coord     = int(tile_coord)
        self.addr_space_cfg = int(addr_space_cfg if desc_meta is None else desc_meta)

    @property
    def desc_meta(self) -> int:
        return self.addr_space_cfg

    @desc_meta.setter
    def desc_meta(self, val: int) -> None:
        self.addr_space_cfg = int(val)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HWTileDesc):
            return NotImplemented
        return self.to_words() == other.to_words()

    def __repr__(self) -> str:
        return (
            f"HWTileDesc(flags=0x{self.flags & 0xFFFFFFFF:08x}, in_base=0x{self.in_base & 0xFFFFFFFF:08x}, "
            f"weight_base=0x{self.weight_base & 0xFFFFFFFF:08x}, epi_base=0x{self.epi_base & 0xFFFFFFFF:08x}, "
            f"out_base=0x{self.out_base & 0xFFFFFFFF:08x}, quant_cfg=0x{self.quant_cfg & 0xFFFFFFFF:08x}, "
            f"window_cfg=0x{self.window_cfg & 0xFFFFFFFF:08x}, addr_space_cfg=0x{self.addr_space_cfg & 0xFFFFFFFF:08x})"
        )

    def to_words(self) -> tuple[int, ...]:
        return (
            int(self.flags) & 0xFFFFFFFF,
            int(self.in_base) & 0xFFFFFFFF,
            int(self.weight_base) & 0xFFFFFFFF,
            int(self.epi_base) & 0xFFFFFFFF,
            int(self.out_base) & 0xFFFFFFFF,
            int(self.in_row_stride) & 0xFFFFFFFF,
            int(self.out_row_stride) & 0xFFFFFFFF,
            int(self.k_len) & 0xFFFFFFFF,
            int(self.quant_cfg) & 0xFFFFFFFF,
            int(self.in2_base) & 0xFFFFFFFF,
            int(self.in2_stride) & 0xFFFFFFFF,
            int(self.spatial_cfg) & 0xFFFFFFFF,
            int(self.window_cfg) & 0xFFFFFFFF,
            int(self.pad_zp_cfg) & 0xFFFFFFFF,
            int(self.tile_coord) & 0xFFFFFFFF,
            int(self.addr_space_cfg) & 0xFFFFFFFF,
        )

    def pack(self) -> bytes:
        assert struct.calcsize(self.STRUCT_FMT) == self.SIZE_BYTES
        return struct.pack(self.STRUCT_FMT, *self.to_words())

    @classmethod
    def unpack(cls, buf: bytes) -> "HWTileDesc":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for HWTileDesc ({len(buf)} < {cls.SIZE_BYTES}).")
        return cls(*struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES]))

    @classmethod
    def make_set_base(
        cls,
        space_id:    int,
        base_addr64: int,
        irq_fence:   bool | int = False,
    ) -> "HWTileDesc":
        """Build an inline 64-bit `OP_SET_BASE` (`w15[31:28] = 0x1`) pseudo-descriptor."""
        addr64 = int(base_addr64) & 0xFFFFFFFFFFFFFFFF
        return cls(
            in_base        = addr64 & 0xFFFFFFFF,
            weight_base    = (addr64 >> 32) & 0xFFFFFFFF,
            addr_space_cfg = pack_addr_space_cfg(
                irq_fence   = irq_fence,
                op_space_id = int(space_id),
                desc_opcode = int(DescOpcode.OP_SET_BASE),
            ),
        )

    @classmethod
    def make_nop_fence(cls, irq_fence: bool | int = True) -> "HWTileDesc":
        """Build an inline `OP_NOP_FENCE` (`w15[31:28] = 0x2`) barrier pseudo-descriptor."""
        return cls(
            addr_space_cfg = pack_addr_space_cfg(
                irq_fence   = irq_fence,
                desc_opcode = int(DescOpcode.OP_NOP_FENCE),
            ),
        )


def pack_job_table(
    header: JobTableHeader,
    jobs: list[JobDesc],
    capacity: int | None = None,
) -> bytes:
    """Serialize a `JobTableHeader` and `capacity` 64-byte `JobDesc` slots into a contiguous image."""
    cap = int(header.capacity) if capacity is None else int(capacity)
    if cap < 0:
        raise ValueError(f"Job table capacity must be non-negative, got {cap}.")
    if len(jobs) > cap:
        raise ValueError(f"Number of jobs ({len(jobs)}) exceeds job table capacity ({cap}).")

    hdr = replace(header, capacity=cap)
    chunks = [hdr.pack()]
    for job in jobs:
        chunks.append(job.pack())
    if len(jobs) < cap:
        empty_slot = JobDesc().pack()
        chunks.append(empty_slot * (cap - len(jobs)))
    return b"".join(chunks)


def unpack_job_table(buf: bytes) -> tuple[JobTableHeader, list[JobDesc]]:
    """Unpack a serialized DDR job table image into `(JobTableHeader, list[JobDesc])`."""
    hdr = JobTableHeader.unpack(buf)
    expected_bytes = JobTableHeader.SIZE_BYTES + hdr.capacity * JobDesc.SIZE_BYTES
    if len(buf) < expected_bytes:
        raise ValueError(
            f"Buffer too short for JobTable capacity={hdr.capacity} ({len(buf)} < {expected_bytes})."
        )
    jobs: list[JobDesc] = []
    for i in range(hdr.capacity):
        off = JobTableHeader.SIZE_BYTES + i * JobDesc.SIZE_BYTES
        jobs.append(JobDesc.unpack(buf[off:off + JobDesc.SIZE_BYTES]))
    return hdr, jobs


def align_up(value: int, alignment: int = LITENPU_ALIGN_BYTES) -> int:
    """Round `value` up to the next multiple of `alignment`."""
    return ((value + alignment - 1) // alignment) * alignment


def needs_anti_conflict_pad64(row_bytes: int) -> bool:
    """Return True when `row_bytes` (`>= 1024` and `% 512 == 0`) triggers DDR same-bank page thrashing."""
    return int(row_bytes) >= LITENPU_PAD64_MIN_STRIDE and (int(row_bytes) % LITENPU_PAD64_CONFLICT_MOD) == 0


def anti_conflict_row_stride(row_bytes: int) -> int:
    """Pad conflict-prone `$2^k$` / `512B`-multiple row strides (`>= 1024B`) by `+64` bytes."""
    rb = int(row_bytes)
    if needs_anti_conflict_pad64(rb):
        return align_up(rb, LITENPU_ALIGN_BYTES) + LITENPU_PAD64_EXTRA_BYTES
    return rb


def compute_crc32(payload: bytes) -> int:
    """Compute unsigned 32-bit IEEE 802.3 CRC32 matching C soft-core verification."""
    return zlib.crc32(payload) & 0xFFFFFFFF


# Deterministic Integer Softmax LUT & Evaluator ----------------------------------------------------

SOFTMAX_EXP_LUT_Q16 = tuple(
    int(math.floor(math.exp(-i / 32.0) * 65536.0 + 0.5))
    for i in range(513)
)


def compute_softmax_lut_quantized(
    x: np.ndarray,
    in_scale: float,
    out_scale: float,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype = np.int8,
    *,
    causal_mask: bool = False,
    causal_base: int = 1,
    seq_rows_per_head: int | None = None,
) -> np.ndarray:
    """Bit-exact deterministic integer Softmax over last axis (shared by U1, U3, and C runtime).

    Uses `exp_mult, exp_shift = quantize_multiplier(in_scale * 32.0)` to map non-negative integer
    differences `diff = q_max - q_i` (`0..255`) into Q5 LUT indices `idx` (`0..512`, clamped),
    evaluates `w_i = SOFTMAX_EXP_LUT_Q16[idx]`, sums `sum_w = sum(w_i)` across channels, and
    scales `p_i = w_i / sum_w` to output quantization `(out_scale, out_zp)` via 64-bit integer
    division with round-half-up:
        num = w_i * inv_out_scale_q16   (where inv_out_scale_q16 = round((1.0 / out_scale) * 65536))
        den = sum_w * 65536
        q_y = ((num + (den >> 1)) // den) + out_zp
    """
    exp_mult_arr, exp_shift_arr = quantize_multiplier(float(in_scale) * 32.0)
    exp_mult  = int(exp_mult_arr)
    exp_shift = int(exp_shift_arr)
    inv_out_q16 = max(1, int(math.floor((1.0 / float(out_scale)) * 65536.0 + 0.5)))
    return eval_softmax_rows_from_params(
        x                 = x,
        exp_mult          = exp_mult,
        exp_rshift        = exp_shift,
        inv_out_q16       = inv_out_q16,
        out_zp            = out_zp,
        clamp_min         = clamp_min,
        clamp_max         = clamp_max,
        out_dtype         = out_dtype,
        causal_mask       = causal_mask,
        causal_base       = causal_base,
        seq_rows_per_head = seq_rows_per_head,
    )


def eval_softmax_rows_from_params(
    x: np.ndarray,
    exp_mult: int,
    exp_rshift: int,
    inv_out_q16: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype = np.int8,
    *,
    causal_mask: bool = False,
    causal_base: int = 1,
    seq_rows_per_head: int | None = None,
) -> np.ndarray:
    """Evaluate row-wise quantized Softmax strictly from integer epilogue parameters (0 float ops)."""
    orig_shape = x.shape
    c_len = int(orig_shape[-1])
    rows = x.reshape(-1, c_len).astype(np.int32)
    lut = np.asarray(SOFTMAX_EXP_LUT_Q16, dtype=np.int64)
    eff_mult = 0 if (int(exp_mult) < 0 or int(exp_rshift) > 62) else int(exp_mult)
    eff_rsh  = int(exp_rshift)

    if not causal_mask:
        r_max = rows.max(axis=1, keepdims=True)
        diffs = (r_max - rows).astype(np.int64)  # >= 0

        prod = diffs * np.int64(eff_mult)
        if 0 < eff_rsh <= 47:
            idx = (prod + (np.int64(1) << (eff_rsh - 1))) >> eff_rsh
        elif eff_rsh == 0:
            idx = prod
        else:
            idx = np.zeros_like(prod)
        idx = np.clip(idx, 0, 512)

        weights = lut[idx]  # [M, C], each in [0..65536], max element has diff=0 -> 65536 >= 1
        sum_w = weights.sum(axis=1, keepdims=True)  # >= 65536

        num = weights * np.int64(inv_out_q16)
        den = sum_w << 16
        q_in = np.minimum((num + (den >> 1)) // den, 512)
        q_scaled = q_in + np.int64(out_zp)
        q_clamped = np.clip(q_scaled, int(clamp_min), int(clamp_max)).astype(out_dtype)
        return q_clamped.reshape(orig_shape)

    tot_rows = int(rows.shape[0])
    s_q = (
        int(seq_rows_per_head)
        if (seq_rows_per_head is not None and int(seq_rows_per_head) > 0)
        else (int(orig_shape[-2]) if len(orig_shape) >= 2 else max(1, tot_rows))
    )
    c_base = max(1, int(causal_base))
    masked_zero_q = int(np.clip(int(out_zp), int(clamp_min), int(clamp_max)))
    out_2d = np.full((tot_rows, c_len), masked_zero_q, dtype=out_dtype)

    for r_idx in range(tot_rows):
        rv = min(c_len, c_base + (r_idx % s_q))
        sub = rows[r_idx, :rv]
        r_m = int(sub.max())
        diffs = (r_m - sub).astype(np.int64)
        prod = diffs * np.int64(eff_mult)
        if 0 < eff_rsh <= 47:
            idx = (prod + (np.int64(1) << (eff_rsh - 1))) >> eff_rsh
        elif eff_rsh == 0:
            idx = prod
        else:
            idx = np.zeros_like(prod)
        idx = np.clip(idx, 0, 512)
        w = lut[idx]
        sum_w = np.int64(w.sum())
        num = w * np.int64(inv_out_q16)
        den = sum_w << 16
        q_in = np.minimum((num + (den >> 1)) // den, 512)
        q_scaled = q_in + np.int64(out_zp)
        out_2d[r_idx, :rv] = np.clip(q_scaled, int(clamp_min), int(clamp_max)).astype(out_dtype)

    return out_2d.reshape(orig_shape)


# Deterministic 0-Float Integer LayerNorm & RMSNorm Evaluators -------------------------------------

def isqrt_u64(val: int) -> int:
    """Exact floor integer square-root for unsigned 64-bit integers (`floor(sqrt(val))`)."""
    v = int(val)
    if v <= 0:
        return 0
    return math.isqrt(v)


def _sdiv_round_half_away(num: np.ndarray, den: int) -> np.ndarray:
    """Exact signed symmetric round-half-away-from-zero integer division by positive `den`."""
    n = np.asarray(num, dtype=np.int64)
    d = np.int64(den)
    half = np.int64(den // 2)
    return np.where(n >= 0, (n + half) // d, -(((-n) + half) // d))


def compute_norm_epilogue_params(
    in_scale: float,
    out_scale: float,
    eps: float = 1e-5,
    gamma: np.ndarray | float | None = None,
    beta: np.ndarray | float | None = None,
    num_channels: int = 1,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Quantize `(eps, gamma, beta)` into deterministic Q16 integer parameters `(eps_q16, gamma_q16, beta_q16)`."""
    if in_scale <= 0.0 or out_scale <= 0.0:
        raise ValueError(f"Norm scales must be positive, got in_scale={in_scale}, out_scale={out_scale}.")
    if num_channels <= 0:
        raise ValueError(f"num_channels must be >= 1, got {num_channels}.")

    raw_eps_q16 = int(math.floor((max(0.0, float(eps)) / (float(in_scale) ** 2)) * 65536.0 + 0.5))
    eps_q16 = min(0x7FFFFFFF, max(1, raw_eps_q16))

    if gamma is None:
        g_vec = np.ones((num_channels,), dtype=np.float64)
    else:
        g_vec = np.broadcast_to(np.asarray(gamma, dtype=np.float64).reshape(-1), (num_channels,))

    if beta is None:
        b_vec = np.zeros((num_channels,), dtype=np.float64)
    else:
        b_vec = np.broadcast_to(np.asarray(beta, dtype=np.float64).reshape(-1), (num_channels,))

    gamma_q16 = np.clip(
        np.floor((g_vec / float(out_scale)) * 65536.0 + 0.5),
        -2147483648,
        2147483647,
    ).astype(np.int32)
    beta_q16 = np.clip(
        np.floor((b_vec / float(out_scale)) * 65536.0 + 0.5),
        -2147483648,
        2147483647,
    ).astype(np.int32)
    return eps_q16, gamma_q16, beta_q16


def _eval_norm_rows_common(
    x: np.ndarray,
    in_zp: int,
    eps_q16: int,
    gamma_q16: np.ndarray | int,
    beta_q16: np.ndarray | int | None,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
    subtract_mean: bool,
) -> np.ndarray:
    """Shared 0-float deterministic integer evaluator for `LAYERNORM` (`subtract_mean=True`) & `RMSNORM`."""
    orig_shape = x.shape
    c_len = int(orig_shape[-1])
    if c_len <= 0:
        raise ValueError(f"Normalization channel dimension must be >= 1, got shape {orig_shape}.")

    rows = x.reshape(-1, c_len).astype(np.int64)
    d = rows - np.int64(int(in_zp))

    if subtract_mean:
        sum_d = d.sum(axis=1, keepdims=True)
        mean_q8 = _sdiv_round_half_away(sum_d << 8, c_len)
    else:
        mean_q8 = np.zeros((rows.shape[0], 1), dtype=np.int64)

    diff_q8 = (d << 8) - mean_q8
    sq_q16 = diff_q8 * diff_q8
    sum_sq = sq_q16.sum(axis=1)

    eff_eps = max(1, int(eps_q16) & 0xFFFFFFFF)
    var_q16 = ((sum_sq + (c_len // 2)) // c_len) + np.int64(eff_eps)
    std_q16 = np.array([max(1, math.isqrt(int(v) << 16)) for v in var_q16], dtype=np.int64)
    inv_std_q20 = (((np.int64(1) << 36) + (std_q16 >> 1)) // std_q16)[:, None]

    prod_norm = diff_q8 * inv_std_q20
    norm_q16 = (prod_norm + np.int64(1 << 11)) >> 12

    g_q16 = np.broadcast_to(np.asarray(gamma_q16, dtype=np.int64).reshape(-1), (c_len,))[None, :]
    if beta_q16 is None:
        b_q16 = np.zeros((1, c_len), dtype=np.int64)
    else:
        b_q16 = np.broadcast_to(np.asarray(beta_q16, dtype=np.int64).reshape(-1), (c_len,))[None, :]

    acc_q32 = norm_q16 * g_q16 + (b_q16 << 16)
    q_scaled = ((acc_q32 + (np.int64(1) << 31)) >> 32) + np.int64(int(out_zp))
    q_clamped = np.clip(q_scaled, int(clamp_min), int(clamp_max)).astype(out_dtype)
    return q_clamped.reshape(orig_shape)


def eval_layernorm_rows_from_params(
    x: np.ndarray,
    in_zp: int,
    eps_q16: int,
    gamma_q16: np.ndarray | int,
    beta_q16: np.ndarray | int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype = np.int8,
) -> np.ndarray:
    """Evaluate row-wise quantized LayerNorm strictly from integer parameters (0 float ops)."""
    return _eval_norm_rows_common(
        x             = x,
        in_zp         = in_zp,
        eps_q16       = eps_q16,
        gamma_q16     = gamma_q16,
        beta_q16      = beta_q16,
        out_zp        = out_zp,
        clamp_min     = clamp_min,
        clamp_max     = clamp_max,
        out_dtype     = out_dtype,
        subtract_mean = True,
    )


def eval_rmsnorm_rows_from_params(
    x: np.ndarray,
    in_zp: int,
    eps_q16: int,
    gamma_q16: np.ndarray | int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype = np.int8,
    beta_q16: np.ndarray | int | None = None,
) -> np.ndarray:
    """Evaluate row-wise quantized RMSNorm strictly from integer parameters (0 float ops)."""
    return _eval_norm_rows_common(
        x             = x,
        in_zp         = in_zp,
        eps_q16       = eps_q16,
        gamma_q16     = gamma_q16,
        beta_q16      = beta_q16,
        out_zp        = out_zp,
        clamp_min     = clamp_min,
        clamp_max     = clamp_max,
        out_dtype     = out_dtype,
        subtract_mean = False,
    )


def compute_layernorm_quantized(
    x: np.ndarray,
    in_scale: float,
    in_zp: int,
    out_scale: float,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    eps: float = 1e-5,
    gamma: np.ndarray | float | None = None,
    beta: np.ndarray | float | None = None,
    out_dtype: np.dtype = np.int8,
) -> np.ndarray:
    """Quantize `(eps, gamma, beta)` and evaluate bit-exact integer LayerNorm over the last axis."""
    eps_q16, gamma_q16, beta_q16 = compute_norm_epilogue_params(
        in_scale     = in_scale,
        out_scale    = out_scale,
        eps          = eps,
        gamma        = gamma,
        beta         = beta,
        num_channels = int(x.shape[-1]),
    )
    return eval_layernorm_rows_from_params(
        x         = x,
        in_zp     = in_zp,
        eps_q16   = eps_q16,
        gamma_q16 = gamma_q16,
        beta_q16  = beta_q16,
        out_zp    = out_zp,
        clamp_min = clamp_min,
        clamp_max = clamp_max,
        out_dtype = out_dtype,
    )


def compute_rmsnorm_quantized(
    x: np.ndarray,
    in_scale: float,
    in_zp: int,
    out_scale: float,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    eps: float = 1e-5,
    gamma: np.ndarray | float | None = None,
    out_dtype: np.dtype = np.int8,
) -> np.ndarray:
    """Quantize `(eps, gamma)` and evaluate bit-exact integer RMSNorm over the last axis."""
    eps_q16, gamma_q16, _ = compute_norm_epilogue_params(
        in_scale     = in_scale,
        out_scale    = out_scale,
        eps          = eps,
        gamma        = gamma,
        beta         = None,
        num_channels = int(x.shape[-1]),
    )
    return eval_rmsnorm_rows_from_params(
        x         = x,
        in_zp     = in_zp,
        eps_q16   = eps_q16,
        gamma_q16 = gamma_q16,
        out_zp    = out_zp,
        clamp_min = clamp_min,
        clamp_max = clamp_max,
        out_dtype = out_dtype,
    )


def pack_norm_epilogue_records(
    eps_q16: int,
    gamma_q16: np.ndarray | int,
    beta_q16: np.ndarray | int | None = None,
    per_channel: bool = True,
    align: int = LITENPU_ALIGN_BYTES,
) -> bytes:
    """Pack `(eps_q16, gamma_q16, beta_q16)` into standard 12-byte `ChannelEpilogue` records.

    Layout at `epi_base`:
      - `Record[0]`: `ChannelEpilogue(effective_bias=eps_q16_i32, mult=0, rshift=0, w_zp=0)`
      - `Record[1 .. K]` (`K = len(gamma_q16)` if `per_channel` else `1`):
        `ChannelEpilogue(effective_bias=beta_q16[c], mult=gamma_q16[c], rshift=0, w_zp=0)`
    """
    eps_u32 = max(1, int(eps_q16) & 0xFFFFFFFF)
    eps_i32 = eps_u32 if eps_u32 < (1 << 31) else (eps_u32 - (1 << 32))

    g_arr = np.asarray(gamma_q16, dtype=np.int32).reshape(-1)
    if g_arr.size == 0:
        raise ValueError("gamma_q16 must contain at least 1 element.")
    k_recs = int(g_arr.size) if per_channel else 1

    if beta_q16 is None:
        b_arr = np.zeros((k_recs,), dtype=np.int32)
    else:
        b_raw = np.asarray(beta_q16, dtype=np.int32).reshape(-1)
        b_arr = np.broadcast_to(b_raw, (k_recs,))

    chunks = [ChannelEpilogue(effective_bias=int(eps_i32), mult=0, rshift=0, w_zp=0).pack()]
    for c in range(k_recs):
        chunks.append(
            ChannelEpilogue(
                effective_bias = int(b_arr[c]),
                mult           = int(g_arr[c]),
                rshift         = 0,
                w_zp           = 0,
            ).pack()
        )
    raw = b"".join(chunks)
    if align > 1:
        pad = align_up(len(raw), int(align)) - len(raw)
        if pad > 0:
            raw = raw + (b"\x00" * pad)
    return raw


# Deterministic 0-Float Low-Bit (`W4A8` INT4/UINT4 & `GROUP_QUANT`) Helpers ------------------------

def is_w4_double_k(cfg: HardwareConfig) -> bool:
    """Return True when `TileEngine` executes 4-bit weights at `2 * simd_k` K-elements per cycle.

    Standard `TM=16, TN=16, TK=16, SIMD_K=8, LANES_N=8, dma_bus_width=128` has:
      - `k_steps = 16 // 8 = 2` (even),
      - `act_chunks_pword = 128 // 64 = 2 >= 2`,
      - `w_step_bits = 8 * 64 = 512 >= 128`,
    yielding `double_k == True` (`8 lanes x 16 K/cycle = 128 MAC/cycle`, `32` cycles per K-tile).
    """
    k_steps = cfg.tile_k // cfg.simd_k
    act_chunks_pword = cfg.dma_bus_width // (cfg.simd_k * 8)
    w_step_bits = cfg.lanes_n * cfg.simd_k * 8
    return ((k_steps % 2) == 0) and (act_chunks_pword >= 2) and (w_step_bits >= cfg.dma_bus_width)


def pack_int4_nibbles(vals: np.ndarray, is_uint4: bool = False) -> np.ndarray:
    """Pack an integer array `[..., K]` of `INT4` (`[-8..7]`) or `UINT4` (`[0..15]`) into `uint8` bytes.

    Follows standard ONNX 4-bit nibble order:
      - `byte & 0x0F`        = even element index `2 * i`
      - `(byte >> 4) & 0x0F` = odd element index `2 * i + 1`
    If `K` is odd, the trailing high nibble of the last byte is padded with `0` (`0x08` if `is_uint4` is
    NOT shifted here — raw nibble `0` is written to match ONNX `TensorProto.INT4`/`UINT4` raw packing).
    """
    arr = np.asarray(vals)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if is_uint4:
        if np.any((arr < 0) | (arr > 15)):
            raise ValueError(f"UINT4 values must be in [0..15], got range [{arr.min()}, {arr.max()}].")
    else:
        if np.any((arr < -8) | (arr > 7)):
            raise ValueError(f"INT4 values must be in [-8..7], got range [{arr.min()}, {arr.max()}].")

    nibs = (arr.astype(np.int16) & 0x0F).astype(np.uint8)
    last_k = nibs.shape[-1]
    if (last_k % 2) != 0:
        pad_shape = (*nibs.shape[:-1], 1)
        nibs = np.concatenate([nibs, np.zeros(pad_shape, dtype=np.uint8)], axis=-1)

    even = nibs[..., 0::2]
    odd  = nibs[..., 1::2]
    return np.ascontiguousarray((even | (odd << 4)).astype(np.uint8))


def unpack_int4_nibbles(
    packed_u8: np.ndarray | bytes | memoryview,
    count: int | None = None,
    is_uint4: bool = False,
) -> np.ndarray:
    """Unpack 2-per-byte `INT4` (`int8` in `[-8..7]`) or `UINT4` (`uint8` in `[0..15]`) nibbles."""
    if isinstance(packed_u8, (bytes, bytearray, memoryview)):
        raw = np.frombuffer(packed_u8, dtype=np.uint8)
    else:
        raw = np.asarray(packed_u8, dtype=np.uint8)

    lo = raw & 0x0F
    hi = (raw >> 4) & 0x0F
    interleaved = np.empty((*raw.shape[:-1], raw.shape[-1] * 2), dtype=np.uint8)
    interleaved[..., 0::2] = lo
    interleaved[..., 1::2] = hi
    if count is not None:
        interleaved = interleaved[..., :int(count)]

    if is_uint4:
        return np.ascontiguousarray(interleaved)
    signed = np.where(interleaved >= 8, interleaved.astype(np.int16) - 16, interleaved.astype(np.int16))
    return np.ascontiguousarray(signed.astype(np.int8))


def pack_group_quant_header(
    g_mult_tn: np.ndarray,
    g_wzp_tn: np.ndarray | int = 0,
    dma_bytes: int = _CONTRACT_GEN.GEOMETRY_DEFAULT_DMA_BYTES,
) -> bytes:
    """Pack one N-tile group header (`TN` x `uint16`: `[9:0]=g_mult_u10`, `[15:10]=g_wzp_s6`)."""
    gm = np.asarray(g_mult_tn, dtype=np.int32).reshape(-1)
    tn = int(gm.size)
    gz = np.broadcast_to(np.asarray(g_wzp_tn, dtype=np.int32).reshape(-1), (tn,))
    if np.any((gm < 0) | (gm > LOWBIT_GROUP_MAX_MULT)):
        raise ValueError(
            f"Group multiplier g_mult must be in [0..{LOWBIT_GROUP_MAX_MULT}], "
            f"got [{gm.min()}, {gm.max()}]."
        )
    if np.any((gz < -32) | (gz > 31)):
        raise ValueError(f"Group shifted w_zp must be in [-32..31], got [{gz.min()}, {gz.max()}].")

    words = ((gm & 0x03FF) | ((gz & 0x3F) << 10)).astype("<u2")
    raw = words.tobytes()
    hdr_bytes = align_up(len(raw), max(1, int(dma_bytes)))
    if hdr_bytes > len(raw):
        raw = raw + (b"\x00" * (hdr_bytes - len(raw)))
    return raw


def unpack_group_quant_header(
    buf: bytes | bytearray | memoryview,
    tile_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `(g_mult_u16[tile_n], g_wzp_i8[tile_n])` from a packed N-tile group header."""
    need = int(tile_n) * LOWBIT_GROUP_ENTRY_BYTES
    if len(buf) < need:
        raise ValueError(f"Buffer too short for group header ({len(buf)} < {need}).")
    words = np.frombuffer(memoryview(buf)[:need], dtype="<u2")
    g_mult = (words & 0x03FF).astype(np.uint16)
    raw6 = ((words >> 10) & 0x3F).astype(np.int16)
    g_wzp = np.where(raw6 >= 32, raw6 - 64, raw6).astype(np.int8)
    return g_mult, g_wzp


def w4_ntile_weight_bytes(
    k_padded: int,
    cfg: HardwareConfig,
    group_size: int = 0,
) -> int:
    """Return exact packed byte size of one `TN`-channel weight N-tile across `k_padded` K-elements."""
    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    dma_bytes = int(cfg.dma_bus_width) // 8
    if k_padded <= 0 or (k_padded % tk) != 0:
        raise ValueError(f"k_padded ({k_padded}) must be a positive multiple of tile_k ({tk}).")
    num_kt = int(k_padded) // tk
    ktile_w4_bytes = (tn * tk) // 2
    if group_size <= 0:
        return num_kt * ktile_w4_bytes
    if group_size not in LOWBIT_GROUP_SIZES or (group_size % tk) != 0:
        raise ValueError(
            f"group_size ({group_size}) must be in {LOWBIT_GROUP_SIZES} and a multiple of tile_k ({tk})."
        )
    num_groups = (int(k_padded) + int(group_size) - 1) // int(group_size)
    grp_hdr_bytes = align_up(LOWBIT_GROUP_ENTRY_BYTES * tn, dma_bytes)
    return num_groups * grp_hdr_bytes + num_kt * ktile_w4_bytes


def pack_w4_ktile_bytes(w_nibbles_tn_tk: np.ndarray, cfg: HardwareConfig) -> bytes:
    """Pack raw 4-bit nibbles (`0..15`) of shape `(tile_n, tile_k)` into one K-tile DMA payload."""
    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    sk = int(cfg.simd_k)
    ln = int(cfg.lanes_n)
    arr = (np.asarray(w_nibbles_tn_tk, dtype=np.int16) & 0x0F).astype(np.uint8)
    if arr.shape != (tn, tk):
        raise ValueError(f"Expected `(tile_n={tn}, tile_k={tk})` nibble tile, got {arr.shape}.")

    k_steps = tk // sk
    n_groups = tn // ln
    if is_w4_double_k(cfg):
        ks_pairs = k_steps // 2
        # Layout: `(ks_pair, ng, lane, half_lo_hi, s)` -> 8 bytes (16 nibbles) per lane per `(ks_pair, ng)`.
        ordered = arr.reshape(n_groups, ln, ks_pairs, 2, sk).transpose(2, 0, 1, 3, 4)
    else:
        # 1x-K fallback layout: `(ks, ng, lane, s)`.
        ordered = arr.reshape(n_groups, ln, k_steps, sk).transpose(2, 0, 1, 3)

    flat = np.ascontiguousarray(ordered).reshape(-1, 2)
    packed = (flat[:, 0] | (flat[:, 1] << 4)).astype(np.uint8)
    return packed.tobytes()


def unpack_w4_ktile_bytes(
    buf: bytes | bytearray | memoryview,
    cfg: HardwareConfig,
    is_uint4: bool = False,
) -> np.ndarray:
    """Inverse of `pack_w4_ktile_bytes`: returns `(tile_n, tile_k)` (`uint8` if `is_uint4` else `int8`)."""
    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    sk = int(cfg.simd_k)
    ln = int(cfg.lanes_n)
    need = (tn * tk) // 2
    if len(buf) < need:
        raise ValueError(f"Buffer too short for W4 K-tile ({len(buf)} < {need}).")

    nibs = unpack_int4_nibbles(memoryview(buf)[:need], count=tn * tk, is_uint4=True)
    k_steps = tk // sk
    n_groups = tn // ln
    if is_w4_double_k(cfg):
        ks_pairs = k_steps // 2
        grid = nibs.reshape(ks_pairs, n_groups, ln, 2, sk).transpose(1, 2, 0, 3, 4).reshape(tn, tk)
    else:
        grid = nibs.reshape(k_steps, n_groups, ln, sk).transpose(1, 2, 0, 3).reshape(tn, tk)

    if is_uint4:
        return np.ascontiguousarray(grid.astype(np.uint8))
    signed = np.where(grid >= 8, grid.astype(np.int16) - 16, grid.astype(np.int16))
    return np.ascontiguousarray(signed.astype(np.int8))


def pack_weights_w4_to_tiles(
    weights_nk: np.ndarray,
    cfg: HardwareConfig,
    is_uint4: bool = False,
    w_zp_raw: np.ndarray | int | None = None,
    group_size: int = 0,
    g_mult_ng: np.ndarray | None = None,
    g_wzp_ng: np.ndarray | int | None = None,
) -> tuple[bytes, int, int]:
    """Pad `[N, K]` 4-bit weights (`INT4` `[-8..7]` or `UINT4` `[0..15]`) and pack for `TileEngine`.

    When `group_size > 0` (`LayerFlags.GROUP_QUANT`), interleaves an aligned `2 * TN`-byte
    `GroupHeader` (`[9:0]=g_mult_u10`, `[15:10]=g_wzp_s6`) immediately ahead of the K-tiles
    of each group within every `TN`-channel output tile `nt`.
    """
    w_arr = np.asarray(weights_nk)
    if w_arr.ndim != 2:
        raise ValueError(f"Expected 2D `[N, K]` weights, got shape {w_arr.shape}.")
    if is_uint4:
        if np.any((w_arr < 0) | (w_arr > 15)):
            raise ValueError(f"UINT4 weights out of [0..15]: [{w_arr.min()}, {w_arr.max()}].")
    else:
        if np.any((w_arr < -8) | (w_arr > 7)):
            raise ValueError(f"INT4 weights out of [-8..7]: [{w_arr.min()}, {w_arr.max()}].")

    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    dma_bytes = int(cfg.dma_bus_width) // 8
    n_orig, k_orig = int(w_arr.shape[0]), int(w_arr.shape[1])
    n_padded = align_up(max(1, n_orig), tn)
    k_padded = align_up(max(1, k_orig), tk)

    neutral_nib = 0x08 if is_uint4 else 0x00
    w_pad_nib = np.full((n_padded, k_padded), neutral_nib, dtype=np.uint8)
    w_pad_nib[:n_orig, :k_orig] = (w_arr.astype(np.int16) & 0x0F).astype(np.uint8)

    if group_size > 0:
        if group_size not in LOWBIT_GROUP_SIZES or (group_size % tk) != 0:
            raise ValueError(
                f"Unsupported group_size={group_size}; expected one of {LOWBIT_GROUP_SIZES} (multiple of {tk})."
            )
        if g_mult_ng is None:
            raise ValueError("g_mult_ng is required when group_size > 0.")
        num_k_groups = (k_padded + group_size - 1) // group_size
        gm_raw = np.asarray(g_mult_ng, dtype=np.uint16)
        if gm_raw.ndim != 2 or gm_raw.shape[0] < n_orig or gm_raw.shape[1] < num_k_groups:
            raise ValueError(
                f"g_mult_ng shape {gm_raw.shape} too small for (n_orig={n_orig}, num_groups={num_k_groups})."
            )
        gm_pad = np.zeros((n_padded, num_k_groups), dtype=np.uint16)
        gm_pad[:n_orig, :] = gm_raw[:n_orig, :num_k_groups]

        gz_pad = np.zeros((n_padded, num_k_groups), dtype=np.int8)
        if g_wzp_ng is not None:
            gz_raw = np.broadcast_to(np.asarray(g_wzp_ng, dtype=np.int8), gm_raw.shape)
            gz_pad[:n_orig, :] = gz_raw[:n_orig, :num_k_groups]

        # Pad `[0:n_orig, k_orig:k_padded]` with each channel's group raw ZP so `w_s4 - g_wzp == 0`.
        if k_padded > k_orig and n_orig > 0:
            for k_col in range(k_orig, k_padded):
                g_idx = k_col // group_size
                raw_zp = (gz_pad[:n_orig, g_idx].astype(np.int16) + 8) if is_uint4 else gz_pad[:n_orig, g_idx].astype(np.int16)
                w_pad_nib[:n_orig, k_col] = (raw_zp & 0x0F).astype(np.uint8)

        kt_per_grp = group_size // tk
        num_ktiles = k_padded // tk
        chunks: list[bytes] = []
        for nt in range(n_padded // tn):
            c0, c1 = nt * tn, (nt + 1) * tn
            for kt in range(num_ktiles):
                if (kt % kt_per_grp) == 0:
                    g_idx = kt // kt_per_grp
                    chunks.append(
                        pack_group_quant_header(
                            gm_pad[c0:c1, g_idx],
                            gz_pad[c0:c1, g_idx],
                            dma_bytes=dma_bytes,
                        )
                    )
                chunks.append(pack_w4_ktile_bytes(w_pad_nib[c0:c1, kt * tk : (kt + 1) * tk], cfg))
        return b"".join(chunks), n_padded, k_padded

    # Per-channel / per-tensor `W4A8`: pad `[0:n_orig, k_orig:k_padded]` with channel raw ZP.
    if w_zp_raw is not None and k_padded > k_orig and n_orig > 0:
        zp_vec = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.int16).reshape(-1), (n_orig,))
        w_pad_nib[:n_orig, k_orig:] = (zp_vec[:, None] & 0x0F).astype(np.uint8)

    chunks = []
    for nt in range(n_padded // tn):
        c0, c1 = nt * tn, (nt + 1) * tn
        for kt in range(k_padded // tk):
            chunks.append(pack_w4_ktile_bytes(w_pad_nib[c0:c1, kt * tk : (kt + 1) * tk], cfg))
    return b"".join(chunks), n_padded, k_padded


def unpack_weights_w4_from_tiles(
    w_packed_bytes: bytes | bytearray | memoryview,
    n_padded: int,
    k_padded: int,
    cfg: HardwareConfig,
    is_uint4: bool = False,
    group_size: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Unpack `[n_padded, k_padded]` 4-bit weights (plus `(g_mult, g_wzp)` when `group_size > 0`)."""
    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    dma_bytes = int(cfg.dma_bus_width) // 8
    nt_count = int(n_padded) // tn
    num_ktiles = int(k_padded) // tk
    ktile_bytes = (tn * tk) // 2
    mv = memoryview(w_packed_bytes)

    out_dt = np.uint8 if is_uint4 else np.int8
    w_out = np.zeros((n_padded, k_padded), dtype=out_dt)

    if group_size > 0:
        kt_per_grp = int(group_size) // tk
        num_k_groups = (int(k_padded) + int(group_size) - 1) // int(group_size)
        grp_hdr_bytes = align_up(LOWBIT_GROUP_ENTRY_BYTES * tn, dma_bytes)
        gm_out = np.zeros((n_padded, num_k_groups), dtype=np.uint16)
        gz_out = np.zeros((n_padded, num_k_groups), dtype=np.int8)
        cursor = 0
        for nt in range(nt_count):
            c0, c1 = nt * tn, (nt + 1) * tn
            for kt in range(num_ktiles):
                if (kt % kt_per_grp) == 0:
                    g_idx = kt // kt_per_grp
                    gm_t, gz_t = unpack_group_quant_header(mv[cursor : cursor + grp_hdr_bytes], tn)
                    gm_out[c0:c1, g_idx] = gm_t
                    gz_out[c0:c1, g_idx] = gz_t
                    cursor += grp_hdr_bytes
                w_out[c0:c1, kt * tk : (kt + 1) * tk] = unpack_w4_ktile_bytes(
                    mv[cursor : cursor + ktile_bytes], cfg, is_uint4=is_uint4
                )
                cursor += ktile_bytes
        return w_out, gm_out, gz_out

    cursor = 0
    for nt in range(nt_count):
        c0, c1 = nt * tn, (nt + 1) * tn
        for kt in range(num_ktiles):
            w_out[c0:c1, kt * tk : (kt + 1) * tk] = unpack_w4_ktile_bytes(
                mv[cursor : cursor + ktile_bytes], cfg, is_uint4=is_uint4
            )
            cursor += ktile_bytes
    return w_out, None, None


def pack_spatial_im2col_weights_w4_to_tiles(
    weights_nhwc_w4: np.ndarray,
    kh: int,
    kw: int,
    c_in_g: int,
    cfg: HardwareConfig,
    is_uint4: bool = False,
    w_zp_raw: np.ndarray | int | None = None,
    group_size: int = 0,
    g_mult_ng: np.ndarray | None = None,
    g_wzp_ng: np.ndarray | int | None = None,
) -> tuple[bytes, int, int]:
    """Pack `[n_orig, kh * kw * c_in_g]` 4-bit Conv weights into `(kh, kw, align_up(c_in_g, TK))` K-tiles."""
    w_arr = np.asarray(weights_nhwc_w4)
    n_orig = int(w_arr.shape[0])
    tk = int(cfg.tile_k)
    c_k_pad = align_up(int(c_in_g), tk)
    w_4d = w_arr.reshape(n_orig, int(kh), int(kw), int(c_in_g))

    neutral_val = 8 if is_uint4 else 0
    w_pad_4d = np.full((n_orig, int(kh), int(kw), c_k_pad), neutral_val, dtype=w_arr.dtype)
    if c_k_pad > c_in_g and n_orig > 0:
        if group_size > 0 and g_wzp_ng is not None:
            gz_arr = np.asarray(g_wzp_ng, dtype=np.int16)
            for t_h in range(int(kh)):
                for t_w in range(int(kw)):
                    tap = t_h * int(kw) + t_w
                    for c_col in range(int(c_in_g), c_k_pad):
                        k_lin = tap * c_k_pad + c_col
                        g_idx = min(k_lin // int(group_size), gz_arr.shape[1] - 1)
                        rz = (gz_arr[:n_orig, g_idx] + 8) if is_uint4 else gz_arr[:n_orig, g_idx]
                        w_pad_4d[:, t_h, t_w, c_col] = rz.astype(w_arr.dtype)
        elif w_zp_raw is not None:
            zp_col = np.broadcast_to(np.asarray(w_zp_raw, dtype=w_arr.dtype).reshape(-1), (n_orig,))
            w_pad_4d[:, :, :, int(c_in_g):] = zp_col[:, None, None, None]
    w_pad_4d[:, :, :, :int(c_in_g)] = w_4d

    return pack_weights_w4_to_tiles(
        w_pad_4d.reshape(n_orig, int(kh) * int(kw) * c_k_pad),
        cfg        = cfg,
        is_uint4   = is_uint4,
        w_zp_raw   = w_zp_raw,
        group_size = group_size,
        g_mult_ng  = g_mult_ng,
        g_wzp_ng   = g_wzp_ng,
    )


def compute_w4_per_channel_params(
    weights_nk: np.ndarray,
    in_scale: float,
    in_zp: int,
    in_dtype: DType,
    w_scales: np.ndarray | float,
    out_scale: float,
    w_zp_raw: np.ndarray | int | None = None,
    bias_fp32: np.ndarray | None = None,
    is_uint4: bool = False,
    n_padded: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize per-channel (or per-tensor) `W4A8` `(eff_bias_i32, mult_i32, rshift_u8, wzp_s8)`."""
    w_arr = np.asarray(weights_nk, dtype=np.int32)
    n_orig, _ = w_arr.shape
    n_pad = int(n_padded) if n_padded is not None else n_orig

    if is_uint4:
        w_s4 = w_arr - 8
        default_zp = 8
    else:
        w_s4 = w_arr
        default_zp = 0

    if w_zp_raw is None:
        zp_raw_vec = np.full((n_orig,), default_zp, dtype=np.int32)
    else:
        zp_raw_vec = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.int32).reshape(-1), (n_orig,))
    wzp_shifted = (zp_raw_vec - 8) if is_uint4 else zp_raw_vec

    ws_vec = np.broadcast_to(np.asarray(w_scales, dtype=np.float64).reshape(-1), (n_orig,))
    eff_scales = (float(in_scale) * ws_vec) / float(out_scale)
    mult_orig, rshift_orig = quantize_multiplier(eff_scales)

    if bias_fp32 is None:
        b_int = np.zeros((n_orig,), dtype=np.int64)
    else:
        b_vec = np.broadcast_to(np.asarray(bias_fp32, dtype=np.float64).reshape(-1), (n_orig,))
        denom = float(in_scale) * ws_vec
        b_int = np.where(denom > 0.0, np.floor((b_vec / np.maximum(denom, 1e-30)) + 0.5), 0.0).astype(np.int64)

    zx_prime = (int(in_zp) - 128) if DType(int(in_dtype)) == DType.UINT8 else int(in_zp)
    w_diff_sum = (w_s4 - wzp_shifted[:, None]).astype(np.int64).sum(axis=1)
    eff_bias_orig = np.clip(b_int - np.int64(zx_prime) * w_diff_sum, -2147483648, 2147483647).astype(np.int32)

    eff_bias_pad = np.zeros((n_pad,), dtype=np.int32)
    mult_pad     = np.zeros((n_pad,), dtype=np.int32)
    rshift_pad   = np.zeros((n_pad,), dtype=np.uint8)
    wzp_pad      = np.zeros((n_pad,), dtype=np.int8)

    eff_bias_pad[:n_orig] = eff_bias_orig
    mult_pad[:n_orig]     = mult_orig
    rshift_pad[:n_orig]   = rshift_orig
    wzp_pad[:n_orig]      = wzp_shifted.astype(np.int8)
    return eff_bias_pad, mult_pad, rshift_pad, wzp_pad


def compute_group_quant_params(
    weights_nk: np.ndarray,
    in_scale: float,
    in_zp: int,
    in_dtype: DType,
    w_scales_ng: np.ndarray,
    out_scale: float,
    group_size: int,
    w_zp_ng: np.ndarray | int | None = None,
    bias_fp32: np.ndarray | None = None,
    is_uint4: bool = False,
    n_padded: int | None = None,
    k_padded: int | None = None,
    tile_k: int = _CONTRACT_GEN.GEOMETRY_DEFAULT_TILE_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompose floating-point group scales `w_scales_ng[N, G]` into deterministic integer parameters.

    Returns
    -------
    eff_bias_i32 : np.ndarray `(n_padded,)` int32
    mult_i32     : np.ndarray `(n_padded,)` int32
    rshift_u8    : np.ndarray `(n_padded,)` uint8
    g_mult_u16   : np.ndarray `(n_padded, num_k_groups)` uint16 (`[0 .. 1023]`)
    g_wzp_s8     : np.ndarray `(n_padded, num_k_groups)` int8 (`[-8 .. 7]` shifted `z'_w`)
    """
    if group_size not in LOWBIT_GROUP_SIZES or (group_size % tile_k) != 0:
        raise ValueError(
            f"group_size ({group_size}) must be in {LOWBIT_GROUP_SIZES} and a multiple of tile_k ({tile_k})."
        )
    w_arr = np.asarray(weights_nk, dtype=np.int32)
    if w_arr.ndim != 2:
        raise ValueError(f"Expected 2D `[N, K]` weights, got {w_arr.shape}.")
    n_orig, k_orig = int(w_arr.shape[0]), int(w_arr.shape[1])
    n_pad = int(n_padded) if n_padded is not None else n_orig
    k_pad = int(k_padded) if k_padded is not None else align_up(max(1, k_orig), tile_k)
    num_orig_groups = (k_orig + group_size - 1) // group_size
    num_k_groups    = (k_pad  + group_size - 1) // group_size

    ws_raw = np.asarray(w_scales_ng, dtype=np.float64)
    if ws_raw.ndim == 1:
        ws_raw = ws_raw[:, None]
    if ws_raw.shape[0] < n_orig or ws_raw.shape[1] < num_orig_groups:
        raise ValueError(
            f"w_scales_ng shape {ws_raw.shape} too small for ({n_orig}, {num_orig_groups})."
        )

    ws_mat = np.zeros((n_orig, num_k_groups), dtype=np.float64)
    ws_mat[:, :num_orig_groups] = ws_raw[:n_orig, :num_orig_groups]

    default_zp = 8 if is_uint4 else 0
    if w_zp_ng is None:
        zp_raw_mat = np.full((n_orig, num_k_groups), default_zp, dtype=np.int32)
    else:
        zp_in = np.asarray(w_zp_ng, dtype=np.int32)
        if zp_in.ndim == 0:
            zp_raw_mat = np.full((n_orig, num_k_groups), int(zp_in), dtype=np.int32)
        elif zp_in.ndim == 1:
            zp_raw_mat = np.broadcast_to(zp_in[:n_orig, None], (n_orig, num_k_groups)).copy()
        else:
            zp_raw_mat = np.full((n_orig, num_k_groups), default_zp, dtype=np.int32)
            zp_raw_mat[:, :min(num_k_groups, zp_in.shape[1])] = zp_in[:n_orig, :min(num_k_groups, zp_in.shape[1])]

    w_s4 = (w_arr - 8) if is_uint4 else w_arr
    gz_mat = (zp_raw_mat - 8) if is_uint4 else zp_raw_mat

    # Compute exact `w_diff[n, k] = w_s4[n, k] - gz_mat[n, k // group_size]` (0 on padded K tail).
    w_diff = np.zeros((n_orig, k_pad), dtype=np.int32)
    for k_idx in range(k_orig):
        g_idx = k_idx // group_size
        w_diff[:, k_idx] = w_s4[:, k_idx] - gz_mat[:, g_idx]

    max_abs_diff = max(8, int(np.max(np.abs(w_diff))) if w_diff.size > 0 else 8)
    safe_q_limit = max(1, (2147483647 - 65536) // max(1, k_pad * 128 * max_abs_diff))
    q_max = min(LOWBIT_GROUP_MAX_MULT, safe_q_limit)

    eff_bias_pad = np.zeros((n_pad,), dtype=np.int32)
    mult_pad     = np.zeros((n_pad,), dtype=np.int32)
    rshift_pad   = np.zeros((n_pad,), dtype=np.uint8)
    g_mult_pad   = np.zeros((n_pad, num_k_groups), dtype=np.uint16)
    g_wzp_pad    = np.zeros((n_pad, num_k_groups), dtype=np.int8)
    g_wzp_pad[:n_orig, :] = np.clip(gz_mat, -32, 31).astype(np.int8)

    zx_prime = (int(in_zp) - 128) if DType(int(in_dtype)) == DType.UINT8 else int(in_zp)
    b_vec = (
        np.zeros((n_orig,), dtype=np.float64)
        if bias_fp32 is None
        else np.broadcast_to(np.asarray(bias_fp32, dtype=np.float64).reshape(-1), (n_orig,))
    )

    for n in range(n_orig):
        s_max = float(np.max(ws_mat[n])) if num_k_groups > 0 else 0.0
        if s_max <= 0.0:
            continue
        s_unit = s_max / float(q_max)
        gm_n = np.clip(np.floor((ws_mat[n] / s_unit) + 0.5), 0, LOWBIT_GROUP_MAX_MULT).astype(np.uint16)
        g_mult_pad[n, :] = gm_n

        m_real = (float(in_scale) * s_unit) / float(out_scale)
        m_i32, r_u8 = quantize_multiplier(m_real)
        mult_pad[n]   = np.int32(m_i32)
        rshift_pad[n] = np.uint8(r_u8)

        b_int = int(math.floor((float(b_vec[n]) / (float(in_scale) * s_unit)) + 0.5))
        weighted_w_sum = 0
        for g in range(num_k_groups):
            k0 = g * group_size
            k1 = min(k_orig, (g + 1) * group_size)
            if k1 > k0:
                weighted_w_sum += int(gm_n[g]) * int(w_diff[n, k0:k1].sum())

        eff_b = b_int - int(zx_prime) * weighted_w_sum
        eff_bias_pad[n] = np.int32(max(-2147483648, min(2147483647, eff_b)))

    return eff_bias_pad, mult_pad, rshift_pad, g_mult_pad, g_wzp_pad


def eval_w4_gemm_from_params(
    x_mk: np.ndarray,
    w_nk: np.ndarray,
    eff_bias_i32: np.ndarray,
    mult_i32: np.ndarray,
    rshift_u8: np.ndarray,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    in_dtype: DType = DType.INT8,
    w_dtype: DType = DType.INT4,
    out_dtype: DType = DType.INT8,
    wzp_s8: np.ndarray | int = 0,
    group_size: int = 0,
    g_mult_u16: np.ndarray | None = None,
    g_wzp_s8: np.ndarray | None = None,
    lut_bytes: bytes | bytearray | memoryview | None = None,
) -> np.ndarray:
    """Bit-exact 0-float reference evaluator for `W4A8` (`INT4`/`UINT4`, Per-Channel & `GROUP_QUANT`)."""
    in_dt  = DType(int(in_dtype))
    w_dt   = DType(int(w_dtype))
    out_dt = DType(int(out_dtype))

    x_raw = np.asarray(x_mk).view(np.uint8)
    x_s8  = ((x_raw ^ 0x80).view(np.int8) if in_dt == DType.UINT8 else x_raw.view(np.int8)).astype(np.int32)
    m_rows, k_cols = x_s8.shape

    w_arr = np.asarray(w_nk, dtype=np.int32)
    n_cols = int(w_arr.shape[0])
    w_s4 = (w_arr - 8) if w_dt == DType.UINT4 else w_arr

    if group_size > 0:
        if g_mult_u16 is None:
            raise ValueError("g_mult_u16 is required when group_size > 0.")
        num_groups = (k_cols + int(group_size) - 1) // int(group_size)
        gm = np.asarray(g_mult_u16, dtype=np.int32)[:n_cols, :num_groups]
        gz = (
            np.zeros((n_cols, num_groups), dtype=np.int32)
            if g_wzp_s8 is None
            else np.asarray(g_wzp_s8, dtype=np.int32)[:n_cols, :num_groups]
        )
        acc = np.zeros((m_rows, n_cols), dtype=np.int32)
        for g in range(num_groups):
            k0 = g * int(group_size)
            k1 = min(k_cols, (g + 1) * int(group_size))
            w_diff_g = w_s4[:, k0:k1] - gz[:, g : g + 1]
            dot_g = x_s8[:, k0:k1] @ w_diff_g.T
            acc = (acc + (dot_g * gm[:, g][None, :])).astype(np.int32)
    else:
        wz = np.broadcast_to(np.asarray(wzp_s8, dtype=np.int32).reshape(-1), (n_cols,))
        row_sum = x_s8.sum(axis=1, dtype=np.int32)
        raw_dot = (x_s8 @ w_s4.T).astype(np.int32)
        acc = (raw_dot - (row_sum[:, None] * wz[None, :])).astype(np.int32)

    out_is_u8 = (out_dt == DType.UINT8)
    zp_s8  = _to_s8((int(out_zp) & 0xFF) ^ 0x80) if out_is_u8 else _to_s8(int(out_zp))
    cmin_s = _to_s8(max(0, min(255, int(clamp_min))) ^ 0x80) if out_is_u8 else max(-128, min(127, int(clamp_min)))
    cmax_s = _to_s8(max(0, min(255, int(clamp_max))) ^ 0x80) if out_is_u8 else max(-128, min(127, int(clamp_max)))

    q_s8 = requantize_int32(
        acc_i32            = acc,
        effective_bias_i32 = np.asarray(eff_bias_i32, dtype=np.int32)[:n_cols][None, :],
        mult_i32           = np.asarray(mult_i32, dtype=np.int32)[:n_cols][None, :],
        total_rshift_u8    = np.asarray(rshift_u8, dtype=np.uint8)[:n_cols][None, :],
        zp_out             = zp_s8,
        clamp_min          = cmin_s,
        clamp_max          = cmax_s,
        out_dtype          = np.int8,
    )
    pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if out_is_u8 else q_s8.view(np.uint8)
    if lut_bytes is not None:
        lut_arr = np.frombuffer(lut_bytes, dtype=np.uint8, count=256)
        pre_u8 = lut_arr[pre_u8]
    return pre_u8.astype(np.uint8) if out_is_u8 else pre_u8.view(np.int8)


def eval_w4_group_gemm_from_params(
    x_mk: np.ndarray,
    w_nk: np.ndarray,
    eff_bias_i32: np.ndarray,
    mult_i32: np.ndarray,
    rshift_u8: np.ndarray,
    g_mult_u16: np.ndarray,
    g_wzp_s8: np.ndarray | None,
    group_size: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    in_dtype: DType = DType.INT8,
    w_dtype: DType = DType.INT4,
    out_dtype: DType = DType.INT8,
    lut_bytes: bytes | bytearray | memoryview | None = None,
) -> np.ndarray:
    """Convenience wrapper around `eval_w4_gemm_from_params` for `GROUP_QUANT` (`0` float ops)."""
    return eval_w4_gemm_from_params(
        x_mk         = x_mk,
        w_nk         = w_nk,
        eff_bias_i32 = eff_bias_i32,
        mult_i32     = mult_i32,
        rshift_u8    = rshift_u8,
        out_zp       = out_zp,
        clamp_min    = clamp_min,
        clamp_max    = clamp_max,
        in_dtype     = in_dtype,
        w_dtype      = w_dtype,
        out_dtype    = out_dtype,
        group_size   = group_size,
        g_mult_u16   = g_mult_u16,
        g_wzp_s8     = g_wzp_s8,
        lut_bytes    = lut_bytes,
    )
