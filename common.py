#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared data types, binary ABI descriptors, and fixed-point quantization helpers for LiteXNN."""

import zlib
import struct
from enum import IntEnum, IntFlag
from dataclasses import dataclass, replace

import numpy as np

# ABI Constants ------------------------------------------------------------------------------------

LITEXNN_PKG_MAGIC       = 0x4E4E584C  # Little-endian ASCII "LXNN".
LITEXNN_ABI_VERSION     = 2           # v2 architecture ABI.
LITEXNN_ALIGN_BYTES     = 64          # Tensor / weight / table byte alignment for cache & burst DMA.

LITEXNN_JOB_MAGIC       = 0x424A584C  # Little-endian ASCII "LXJB".
LITEXNN_JOB_ABI_VERSION = 2           # v2 job scheduler ABI.

LITEXNN_SERIAL_SYNC     = 0x4C58534C  # Little-endian ASCII "LXSL".
LITEXNN_SERIAL_ACK      = 0x06
LITEXNN_SERIAL_NAK      = 0x15

# Format & Operator Enumerations -------------------------------------------------------------------

class DType(IntEnum):
    """Explicit element data types shared across compiler IR, binary ABI, C runtime, and HW_CAPS.

    Tier-1 hardware implements INT8 inputs/weights with INT32 bias/accumulation. Additional types
    are reserved in the ABI from day one so extending to UINT8, INT4 (W4A8), INT16, or FP16/BF16
    does not break binary compatibility or schedule format.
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
    GROUP_SYM         = 4  # Group-wise scale (reserved for INT4 / W4A8).


class OpType(IntEnum):
    """Topological graph operator codes executed by either Hardware Tile Engine or C soft-core."""
    NOP               = 0x00
    # Hardware-accelerated dense / convolutional operators (lowered to Tile Engine):
    GEMM              = 0x01  # Linear / Gemm / MatMul.
    CONV2D            = 0x02  # 2D Convolution (lowered via NHWC im2col / 1x1 direct GEMM).
    # Soft-core C runtime operators & fallbacks:
    QUANTIZE_INPUT    = 0x10  # Optional FP32/UINT8 -> INT8 entry quantization.
    DEQUANTIZE_OUTPUT = 0x11  # Optional INT8 -> FP32 exit dequantization.
    MAXPOOL2D         = 0x12
    AVGPOOL2D         = 0x13
    GLOBAL_AVGPOOL2D  = 0x14
    FLATTEN_RESHAPE   = 0x15  # Zero-copy arena alias when contiguous, else memcpy.
    ELEMWISE_ADD      = 0x16  # Residual Add with dual-input requantization.
    ARGMAX            = 0x17
    SOFTMAX_FP32      = 0x18


class ActType(IntEnum):
    """Fused activation / clamp mode applied in the Tile Engine epilogue before clamp(qmin, qmax)."""
    NONE   = 0  # Clamp strictly to [qmin, qmax].
    RELU   = 1  # Clamp to [max(qmin, zp_out), qmax].
    RELU6  = 2  # Clamp to [zp_out, q_six] using layer clamp_min / clamp_max.
    CLAMP  = 3  # Explicit [clamp_min, clamp_max].


class LayerFlags(IntFlag):
    """Per-layer execution and layout flags."""
    NONE             = 0
    HW_ACCELERATED   = 1 << 0  # Dispatch to FPGA Tile Engine (0 = run on VexRiscv C fallback).
    PER_CHANNEL_REQ  = 1 << 1  # Read per-output-channel (bias, mult, shift) table from epilogue_off.
    IM2COL_NEEDED    = 1 << 2  # Materialize NHWC im2col patch buffer in scratch arena before GEMM.
    IN_PLACE_ALIAS   = 1 << 3  # Zero-copy view (e.g. Flatten / Reshape).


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


LITEXNN_SERIAL_CMD_PING         = int(SerialCmd.PING)
LITEXNN_SERIAL_CMD_LOAD_PKG     = int(SerialCmd.LOAD_PKG)
LITEXNN_SERIAL_CMD_LOAD_IN      = int(SerialCmd.LOAD_IN)
LITEXNN_SERIAL_CMD_RUN          = int(SerialCmd.RUN)
LITEXNN_SERIAL_CMD_WRITE_MEM    = int(SerialCmd.WRITE_MEM)
LITEXNN_SERIAL_CMD_READ_MEM     = int(SerialCmd.READ_MEM)
LITEXNN_SERIAL_CMD_ADD_JOB      = int(SerialCmd.ADD_JOB)
LITEXNN_SERIAL_CMD_REMOVE_JOB   = int(SerialCmd.REMOVE_JOB)
LITEXNN_SERIAL_CMD_QUERY_STATUS = int(SerialCmd.QUERY_STATUS)
LITEXNN_SERIAL_CMD_SET_TABLE    = int(SerialCmd.SET_TABLE)
LITEXNN_SERIAL_CMD_REBOOT       = int(SerialCmd.REBOOT)
LITEXNN_SERIAL_CMD_REPLY        = int(SerialCmd.REPLY)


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
    NONE      = 0
    AUTO_FREE = 1 << 0


class SchedDebugLevel(IntEnum):
    """Compile-time scheduler console telemetry & profiling verbosity (`LITEXNN_SCHED_DEBUG`)."""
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
            "litexnn_sched_debug_silent":  cls.SILENT,
            "1":                           cls.INFO,
            "info":                        cls.INFO,
            "on":                          cls.INFO,
            "litexnn_sched_debug_info":    cls.INFO,
            "2":                           cls.PROFILE,
            "profile":                     cls.PROFILE,
            "verbose":                     cls.PROFILE,
            "litexnn_sched_debug_profile": cls.PROFILE,
        }
        if raw in alias_map:
            return alias_map[raw]
        raise ValueError(
            f"Unsupported sched_debug={value!r}; expected 0/silent, 1/info, or 2/profile."
        )

    @property
    def c_macro_name(self) -> str:
        return {
            SchedDebugLevel.SILENT:  "LITEXNN_SCHED_DEBUG_SILENT",
            SchedDebugLevel.INFO:    "LITEXNN_SCHED_DEBUG_INFO",
            SchedDebugLevel.PROFILE: "LITEXNN_SCHED_DEBUG_PROFILE",
        }[self]


LITEXNN_SCHED_DEBUG_SILENT  = int(SchedDebugLevel.SILENT)
LITEXNN_SCHED_DEBUG_INFO    = int(SchedDebugLevel.INFO)
LITEXNN_SCHED_DEBUG_PROFILE = int(SchedDebugLevel.PROFILE)


# Hardware Capability Descriptor -------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareConfig:
    """Static parameterization of a synthesized LiteXNN Tile Engine instance."""
    abi_version:      int = LITEXNN_ABI_VERSION
    tile_m:           int = 16
    tile_n:           int = 16
    tile_k:           int = 16
    simd_k:           int = 8
    lanes_n:          int = 8
    dma_bus_width:    int = 128
    num_engines:      int = 1
    supported_dtypes: tuple[DType, ...] = (DType.INT8,)

    def validate(self) -> None:
        if self.tile_m <= 0 or self.tile_n <= 0 or self.tile_k <= 0:
            raise ValueError("Tile dimensions (tile_m, tile_n, tile_k) must be positive.")
        if self.num_engines <= 0:
            raise ValueError("num_engines must be >= 1.")
        if self.tile_k % self.simd_k != 0:
            raise ValueError(f"tile_k ({self.tile_k}) must be a multiple of simd_k ({self.simd_k}).")
        if self.tile_n % self.lanes_n != 0:
            raise ValueError(f"tile_n ({self.tile_n}) must be a multiple of lanes_n ({self.lanes_n}).")
        if (self.simd_k * 8) > self.dma_bus_width or self.dma_bus_width not in (32, 64, 128, 256):
            raise ValueError(
                f"dma_bus_width ({self.dma_bus_width}) must be 32/64/128/256 and >= simd_k*8 ({self.simd_k * 8})."
            )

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

@dataclass
class PackageHeader:
    """64-byte little-endian header at offset 0 of `litexnn_pkg.bin`."""
    STRUCT_FMT = "<IIIIIIIIIbbbbBBBBIIIII"
    SIZE_BYTES = 64

    magic:            int = LITEXNN_PKG_MAGIC
    abi_version:      int = LITEXNN_ABI_VERSION
    flags:            int = 0
    num_layers:       int = 0
    arena_bytes:      int = 0  # Required DDR activation + im2col scratch arena size in bytes.
    input_offset:     int = 0  # Offset inside activation arena for primary model input tensor.
    input_bytes:      int = 0
    output_offset:    int = 0  # Offset inside activation arena for primary model output tensor.
    output_bytes:     int = 0
    tile_m:           int = 16
    tile_n:           int = 16
    tile_k:           int = 16
    reserved_u8:      int = 0
    input_dtype:      int = int(DType.INT8)
    output_dtype:     int = int(DType.INT8)
    input_zp:         int = 0  # Signed int8 zero-point.
    output_zp:        int = 0  # Signed int8 zero-point.
    weights_offset:   int = 0  # Layer table always begins immediately at byte offset 64.
    weights_bytes:    int = 0
    epilogue_offset:  int = 0
    epilogue_bytes:   int = 0
    payload_crc32:    int = 0  # IEEE CRC32 over bytes [64 .. end_of_package).

    @property
    def layers_offset(self) -> int:
        return self.SIZE_BYTES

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
            self.reserved_u8,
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
        # Interpret input_zp / output_zp as signed int8 (-128..127).
        fields[15] = struct.unpack("<b", bytes([fields[15]]))[0]
        fields[16] = struct.unpack("<b", bytes([fields[16]]))[0]
        hdr = cls(*fields)
        if hdr.magic != LITEXNN_PKG_MAGIC:
            raise ValueError(f"Invalid LiteXNN package magic: 0x{hdr.magic:08x}.")
        if hdr.abi_version != LITEXNN_ABI_VERSION:
            raise ValueError(
                f"Unsupported LiteXNN ABI version {hdr.abi_version} (expected {LITEXNN_ABI_VERSION})."
            )
        return hdr


@dataclass
class LayerDesc:
    """64-byte little-endian descriptor per topological layer in `litexnn_pkg.bin`."""
    STRUCT_FMT = "<BBBBHHHHHHHHHHHHIIIIIIhhbbBBBBBB"
    SIZE_BYTES = 64

    op_type:          int = int(OpType.GEMM)
    act_type:         int = int(ActType.NONE)
    in_dtype:         int = int(DType.INT8)
    w_dtype:          int = int(DType.INT8)

    out_dtype:        int = int(DType.INT8)     # uint16 (low byte DType, high byte QuantScheme).
    flags:            int = int(LayerFlags.HW_ACCELERATED)
    in_h:             int = 1
    in_w:             int = 1
    in_c:             int = 1                   # Logical input channels / K.
    out_h:            int = 1
    out_w:            int = 1
    out_c:            int = 1                   # Logical output channels / N.
    m_padded:         int = 16                  # Padded M (multiple of tile_m for HW ops).
    n_padded:         int = 16                  # Padded N (multiple of tile_n for HW ops).
    k_padded:         int = 16                  # Padded K (multiple of tile_k for HW ops).
    kernel_packed:    int = 0                   # [15:12]=kh, [11:8]=kw, [7:4]=sh, [3:0]=sw.

    in_arena_off:     int = 0                   # Byte offset in activation arena.
    in2_arena_off:    int = 0                   # Secondary input offset (ELEMWISE_ADD) or im2col scratch offset.
    out_arena_off:    int = 0                   # Output byte offset in activation arena.
    weight_pkg_off:   int = 0                   # Byte offset from start of weights blob.
    epilogue_pkg_off: int = 0                   # Byte offset from start of epilogue table blob.
    pads_packed:      int = 0                   # [31:24]=pad_t, [23:16]=pad_l, [15:8]=pad_b, [7:0]=pad_r.

    clamp_min:        int = -128
    clamp_max:        int = 127
    in_zp:            int = 0
    out_zp:           int = 0
    reserved0:        int = 0
    reserved1:        int = 0
    reserved2:        int = 0
    reserved3:        int = 0
    reserved4:        int = 0
    reserved5:        int = 0

    @staticmethod
    def pack_kernel(kh: int, kw: int, sh: int = 1, sw: int = 1) -> int:
        return ((kh & 0xF) << 12) | ((kw & 0xF) << 8) | ((sh & 0xF) << 4) | (sw & 0xF)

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
            self.clamp_min,
            self.clamp_max,
            self.in_zp,
            self.out_zp,
            self.reserved0,
            self.reserved1,
            self.reserved2,
            self.reserved3,
            self.reserved4,
            self.reserved5,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "LayerDesc":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for LayerDesc ({len(buf)} < {cls.SIZE_BYTES}).")
        return cls(*struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES]))


@dataclass
class ChannelEpilogue:
    """12-byte little-endian per-output-channel requantization record in epilogue table."""
    STRUCT_FMT = "<iiBBBB"
    SIZE_BYTES = 12

    effective_bias: int = 0
    mult:           int = 0
    rshift:         int = 0

    def pack(self) -> bytes:
        assert struct.calcsize(self.STRUCT_FMT) == self.SIZE_BYTES
        return struct.pack(
            self.STRUCT_FMT,
            int(self.effective_bias),
            int(self.mult),
            int(self.rshift) & 0xFF,
            0, 0, 0,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "ChannelEpilogue":
        if len(buf) < cls.SIZE_BYTES:
            raise ValueError(f"Buffer too short for ChannelEpilogue ({len(buf)} < {cls.SIZE_BYTES}).")
        eff_bias, mult, rshift, _, _, _ = struct.unpack(cls.STRUCT_FMT, buf[:cls.SIZE_BYTES])
        return cls(effective_bias=eff_bias, mult=mult, rshift=rshift)


# Binary Job Scheduler ABI (64-byte Table Header + 64-byte Job Descriptors) ------------------------

@dataclass
class JobTableHeader:
    """64-byte little-endian header at offset 0 of a DDR job scheduler table (`litexnn_job_table_t`)."""
    STRUCT_FMT = "<IIIiIIiiIIIIIIII"
    SIZE_BYTES = 64

    magic:               int = LITEXNN_JOB_MAGIC
    abi_version:         int = LITEXNN_JOB_ABI_VERSION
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
        if hdr.magic != LITEXNN_JOB_MAGIC:
            raise ValueError(f"Invalid LiteXNN job table magic: 0x{hdr.magic:08x}.")
        if hdr.abi_version != LITEXNN_JOB_ABI_VERSION:
            raise ValueError(
                f"Unsupported LiteXNN job table ABI version {hdr.abi_version} "
                f"(expected {LITEXNN_JOB_ABI_VERSION})."
            )
        return hdr


@dataclass
class JobDesc:
    """64-byte little-endian per-slot job descriptor (`litexnn_job_desc_t`)."""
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


def align_up(value: int, alignment: int = LITEXNN_ALIGN_BYTES) -> int:
    """Round `value` up to the next multiple of `alignment`."""
    return ((value + alignment - 1) // alignment) * alignment


def compute_crc32(payload: bytes) -> int:
    """Compute unsigned 32-bit IEEE 802.3 CRC32 matching C soft-core verification."""
    return zlib.crc32(payload) & 0xFFFFFFFF
