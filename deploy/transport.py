#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Host-side SoC metadata parser, DDR memory stager, SFL/SDCard/JTAG loaders, legacy LXSL client & debug CLI.

NOTE: The framed `LXSL` serial client/helpers (`LXSLClient`, `encode_lxsl_frame`,
`parse_scheduler_serial_log`, etc.) are a LEGACY/DEPRECATED debug path retained only for
transitional verification and board bring-up; do not build new production flows on them.
"""

import argparse
import csv
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import serial

_LITENPU_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _LITENPU_ROOT not in sys.path:
    sys.path.insert(0, _LITENPU_ROOT)
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", os.path.join(_LITENPU_ROOT, "__init__.py"), submodule_search_locations=[_LITENPU_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    LITENPU_SERIAL_ACK,
    LITENPU_SERIAL_NAK,
    LITENPU_SERIAL_SYNC,
    HardwareConfig,
    JobDesc,
    SchedDebugLevel,
    SerialCmd,
    align_up,
    compute_crc32,
    load_hw_config_from_dir,
    read_board_constant,
    resolve_jtag_cable,
)

# LiteX BIOS SerialBoot (SFL) Constants & CRC16-CCITT ---------------------------------------------

SFL_MAGIC_REQ   = b"sL5DdSMmkekro\n"
SFL_MAGIC_ACK   = b"z6IHG7cYDID6o\n"
SFL_CMD_ABORT   = 0x00
SFL_CMD_LOAD    = 0x01
SFL_CMD_JUMP    = 0x02
SFL_ACK_SUCCESS = b"K"
SFL_ACK_CRCERR  = b"C"
SFL_ACK_ERROR   = b"E"

CRC16_TABLE = [
    0x0000, 0x1021, 0x2042, 0x3063, 0x4084, 0x50A5, 0x60C6, 0x70E7,
    0x8108, 0x9129, 0xA14A, 0xB16B, 0xC18C, 0xD1AD, 0xE1CE, 0xF1EF,
    0x1231, 0x0210, 0x3273, 0x2252, 0x52B5, 0x4294, 0x72F7, 0x62D6,
    0x9339, 0x8318, 0xB37B, 0xA35A, 0xD3BD, 0xC39C, 0xF3FF, 0xE3DE,
    0x2462, 0x3443, 0x0420, 0x1401, 0x64E6, 0x74C7, 0x44A4, 0x5485,
    0xA56A, 0xB54B, 0x8528, 0x9509, 0xE5EE, 0xF5CF, 0xC5AC, 0xD58D,
    0x3653, 0x2672, 0x1611, 0x0630, 0x76D7, 0x66F6, 0x5695, 0x46B4,
    0xB75B, 0xA77A, 0x9719, 0x8738, 0xF7DF, 0xE7FE, 0xD79D, 0xC7BC,
    0x48C4, 0x58E5, 0x6886, 0x78A7, 0x0840, 0x1861, 0x2802, 0x3823,
    0xC9CC, 0xD9ED, 0xE98E, 0xF9AF, 0x8948, 0x9969, 0xA90A, 0xB92B,
    0x5AF5, 0x4AD4, 0x7AB7, 0x6A96, 0x1A71, 0x0A50, 0x3A33, 0x2A12,
    0xDBFD, 0xCBDC, 0xFBBF, 0xEB9E, 0x9B79, 0x8B58, 0xBB3B, 0xAB1A,
    0x6CA6, 0x7C87, 0x4CE4, 0x5CC5, 0x2C22, 0x3C03, 0x0C60, 0x1C41,
    0xEDAE, 0xFD8F, 0xCDEC, 0xDDCD, 0xAD2A, 0xBD0B, 0x8D68, 0x9D49,
    0x7E97, 0x6EB6, 0x5ED5, 0x4EF4, 0x3E13, 0x2E32, 0x1E51, 0x0E70,
    0xFF9F, 0xEFBE, 0xDFDD, 0xCFFC, 0xBF1B, 0xAF3A, 0x9F59, 0x8F78,
    0x9188, 0x81A9, 0xB1CA, 0xA1EB, 0xD10C, 0xC12D, 0xF14E, 0xE16F,
    0x1080, 0x00A1, 0x30C2, 0x20E3, 0x5004, 0x4025, 0x7046, 0x6067,
    0x83B9, 0x9398, 0xA3FB, 0xB3DA, 0xC33D, 0xD31C, 0xE37F, 0xF35E,
    0x02B1, 0x1290, 0x22F3, 0x32D2, 0x4235, 0x5214, 0x6277, 0x7256,
    0xB5EA, 0xA5CB, 0x95A8, 0x8589, 0xF56E, 0xE54F, 0xD52C, 0xC50D,
    0x34E2, 0x24C3, 0x14A0, 0x0481, 0x7466, 0x6447, 0x5424, 0x4405,
    0xA7DB, 0xB7FA, 0x8799, 0x97B8, 0xE75F, 0xF77E, 0xC71D, 0xD73C,
    0x26D3, 0x36F2, 0x0691, 0x16B0, 0x6657, 0x7676, 0x4615, 0x5634,
    0xD94C, 0xC96D, 0xF90E, 0xE92F, 0x99C8, 0x89E9, 0xB98A, 0xA9AB,
    0x5844, 0x4865, 0x7806, 0x6827, 0x18C0, 0x08E1, 0x3882, 0x28A3,
    0xCB7D, 0xDB5C, 0xEB3F, 0xFB1E, 0x8BF9, 0x9BD8, 0xABBB, 0xBB9A,
    0x4A75, 0x5A54, 0x6A37, 0x7A16, 0x0AF1, 0x1AD0, 0x2AB3, 0x3A92,
    0xFD2E, 0xED0F, 0xDD6C, 0xCD4D, 0xBDAA, 0xAD8B, 0x9DE8, 0x8DC9,
    0x7C26, 0x6C07, 0x5C64, 0x4C45, 0x3CA2, 0x2C83, 0x1CE0, 0x0CC1,
    0xEF1F, 0xFF3E, 0xCF5D, 0xDF7C, 0xAF9B, 0xBFBA, 0x8FD9, 0x9FF8,
    0x6E17, 0x7E36, 0x4E55, 0x5E74, 0x2E93, 0x3EB2, 0x0ED1, 0x1EF0,
]

ANSI_RE        = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PROMPT_RE      = re.compile(r"litex[^>]*>\s*$")
SCHED_READY_RE = re.compile(r"\[LITENPU_SCHED_READY\]\s*(\{[^\r\n]*\})")
HW_CAPS_RE     = re.compile(r"\[HW_CAPS\]\s*(\{[^\r\n]*\})")
SCHED_LINE_RE  = re.compile(r"^\[SCHED\]\s*(.*)$", re.MULTILINE)
SCHED_STAGE_RE = re.compile(r"\[SCHED\]\s+stage=([A-Z0-9_]+)")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def sfl_crc16(data: bytes) -> int:
    crc = 0
    for b in data:
        crc = CRC16_TABLE[((crc >> 8) ^ b) & 0xFF] ^ (crc << 8)
    return crc & 0xFFFF


def encode_sfl_frame(cmd: int, payload: bytes) -> bytes:
    if len(payload) > 255:
        raise ValueError(f"SFL payload exceeds 255 bytes ({len(payload)}).")
    body = bytes([cmd]) + payload
    crc  = sfl_crc16(body)
    return bytes([len(payload)]) + crc.to_bytes(2, "big") + body


def encode_lxsl_frame(cmd: int, payload: bytes = b"", seq: int = 0) -> bytes:
    """Encode a legacy/deprecated framed runtime 'LXSL' packet with IEEE CRC32."""
    hdr = struct.pack(
        "<IBHII",
        LITENPU_SERIAL_SYNC,
        int(cmd) & 0xFF,
        int(seq) & 0xFFFF,
        len(payload),
        len(payload),
    )
    return hdr + payload + struct.pack("<I", compute_crc32(payload))


# DDR Memory Layout Planner ------------------------------------------------------------------------

class DDRMemoryStager:
    """Plans non-overlapping 64B-aligned DDR segments for models, I/O tensors, and JobTable."""

    def __init__(
        self,
        main_ram_base: int       = 0x40000000,
        table_addr: int          = 0x40040000,
        default_arena_addr: int  = 0x40080000,
        default_arena_bytes: int = 0x00080000,
        payload_base: int        = 0x40100000,
    ):
        self.main_ram_base       = main_ram_base
        self.table_addr          = table_addr
        self.default_arena_addr  = default_arena_addr
        self.default_arena_bytes = default_arena_bytes
        self.payload_base        = align_up(payload_base, LITENPU_ALIGN_BYTES)
        self.cursor              = self.payload_base
        self.named_segments: list[tuple[str, int, bytes]] = []

    def stage_bytes(self, name: str, data: bytes, align: int = LITENPU_ALIGN_BYTES) -> int:
        addr = align_up(self.cursor, align)
        self.named_segments.append((name, addr, bytes(data)))
        self.cursor = align_up(addr + max(1, len(data)), LITENPU_ALIGN_BYTES)
        return addr

    def alloc_buffer(
        self,
        name: str,
        length: int,
        fill: int = 0x00,
        align: int = LITENPU_ALIGN_BYTES,
    ) -> int:
        return self.stage_bytes(name, bytes([fill & 0xFF]) * length, align=align)

    @property
    def sfl_segments(self) -> list[tuple[int, bytes]]:
        return [(addr, data) for _name, addr, data in self.named_segments]

    def pack_contiguous_payload(self) -> tuple[int, bytes]:
        """Pack all staged payload segments into a single 64B-aligned contiguous byte image."""
        if not self.named_segments:
            return self.payload_base, b""
        min_addr  = min(addr for _n, addr, _b in self.named_segments)
        max_end   = max(addr + len(b) for _n, addr, b in self.named_segments)
        base_addr = min(self.payload_base, min_addr)
        total_len = align_up(max(0, max_end - base_addr), LITENPU_ALIGN_BYTES)
        buf       = bytearray(total_len)
        for _name, addr, blob in self.named_segments:
            off = addr - base_addr
            buf[off : off + len(blob)] = blob
        return base_addr, bytes(buf)


# SoC Metadata & FPGA Bitstream Helpers ------------------------------------------------------------

def parse_csr_csv(csr_csv_path: Path | str) -> tuple[dict[str, int], dict[str, int | str]]:
    csrs: dict[str, int]           = {}
    constants: dict[str, int | str] = {}
    with open(csr_csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(line for line in f if line.strip() and not line.startswith("#"))
        for row in reader:
            if len(row) < 3:
                continue
            kind, name, val = row[0], row[1], row[2]
            if kind == "csr_register":
                csrs[name] = int(val, 16)
            elif kind == "constant":
                try:
                    constants[name] = int(val, 0)
                except ValueError:
                    constants[name] = val
    return csrs, constants


def parse_csr_regions(csr_csv_path: Path | str) -> dict[str, tuple[int, int]]:
    regions: dict[str, tuple[int, int]] = {}
    with open(csr_csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(line for line in f if line.strip() and not line.startswith("#"))
        for row in reader:
            if len(row) >= 4 and row[0] == "memory_region":
                regions[row[1]] = (int(row[2], 0), int(row[3], 0))
    return regions


def _first_existing(candidates: list[Path]) -> str | None:
    for p in candidates:
        if p.is_file():
            return str(p.resolve())
    return None


def parse_soc_metadata(soc_or_hw_dir: Path | str) -> dict:
    """Inspect a `build_hw.py` output dir or LiteX SoC `--output-dir` without importing board code."""
    root = Path(soc_or_hw_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Hardware / SoC directory does not exist: {root}")

    hw_manifest_path = root / "hw_manifest.json"
    hw_manifest      = (
        json.loads(hw_manifest_path.read_text(encoding="utf-8"))
        if hw_manifest_path.is_file() else {}
    )

    build_info_path = root / "build_info.json"
    if not build_info_path.is_file() and (root / "soc" / "build_info.json").is_file():
        build_info_path = root / "soc" / "build_info.json"
    build_info = (
        json.loads(build_info_path.read_text(encoding="utf-8"))
        if build_info_path.is_file() else {}
    )

    csr_csv_candidates = [root / "csr.csv", root / "soc" / "csr.csv"]
    csr_csv_str        = _first_existing(csr_csv_candidates)
    constants: dict    = {}
    regions: dict      = {}
    if csr_csv_str is not None:
        _csrs, constants = parse_csr_csv(csr_csv_str)
        regions          = parse_csr_regions(csr_csv_str)

    if hw_manifest_path.is_file() or csr_csv_str is not None:
        hw_cfg = load_hw_config_from_dir(root)
    else:
        hw_cfg = HardwareConfig()

    if "dma_mode" in hw_manifest:
        dma_mode = str(hw_manifest["dma_mode"])
    elif "litenpu_dma_wishbone" in constants:
        dma_mode = "wishbone"
    else:
        dma_mode = "native"

    main_ram_base, main_ram_size = regions.get(
        "main_ram",
        (
            int(hw_manifest.get("main_ram_base", 0x40000000)),
            int(hw_manifest.get("main_ram_size", 0x10000000)),
        ),
    )
    sys_clk_freq = int(
        hw_manifest.get("sys_clk_freq")
        or constants.get("config_clock_frequency")
        or build_info.get("soc", {}).get("sys_clk_freq")
        or 100_000_000
    )
    npu_clk_freq = int(
        hw_manifest.get("npu_clk_freq")
        or constants.get("litenpu_npu_clk_freq")
        or sys_clk_freq
    )
    clock_domain = str(
        hw_manifest.get("clock_domain")
        or str(constants.get("litenpu_clock_domain", "sys")).strip('"')
        or "sys"
    )
    platform_name = str(
        hw_manifest.get("platform_name")
        or constants.get("config_platform_name")
        or build_info.get("platform", {}).get("name")
        or root.name
    )
    device = str(
        hw_manifest.get("device")
        or build_info.get("platform", {}).get("device")
        or ""
    )

    gateware_bits = sorted((root / "gateware").glob("*.bit")) if (root / "gateware").is_dir() else []
    soc_gw_bits   = sorted((root / "soc" / "gateware").glob("*.bit")) if (root / "soc" / "gateware").is_dir() else []
    gateware_bins = sorted((root / "gateware").glob("*.bin")) if (root / "gateware").is_dir() else []
    soc_gw_bins   = sorted((root / "soc" / "gateware").glob("*.bin")) if (root / "soc" / "gateware").is_dir() else []

    bitstream_path = _first_existing([root / "fpga.bit", *gateware_bits, *soc_gw_bits])
    spi_bit_path   = _first_existing([root / "fpga.bin", *gateware_bins, *soc_gw_bins])
    bios_bin_path  = _first_existing([
        root / "bios.bin",
        root / "software" / "bios" / "bios.bin",
        root / "soc" / "software" / "bios" / "bios.bin",
    ])
    sched_fw_path  = _first_existing([
        root / "litenpu_scheduler_fw.bin",
        root / "firmware" / "litenpu_scheduler_fw.bin",
    ])

    return {
        "platform_name":      platform_name,
        "device":             device,
        "sys_clk_freq":       sys_clk_freq,
        "npu_clk_freq":       npu_clk_freq,
        "clock_domain":       clock_domain,
        "dma_mode":           dma_mode,
        "main_ram_base":      main_ram_base,
        "main_ram_size":      main_ram_size,
        "hw_config":          hw_cfg,
        "sched_debug":        int(SchedDebugLevel.parse(hw_manifest.get("sched_debug", SchedDebugLevel.INFO))),
        "csr_csv_path":       csr_csv_str,
        "bitstream_path":     bitstream_path,
        "spi_bitstream_path": spi_bit_path,
        "bios_bin_path":      bios_bin_path,
        "scheduler_fw_path":  sched_fw_path,
    }


def load_sram_bitstream(bit_or_dir: Path | str, cable: str | None = None) -> Path:
    """Load an FPGA `.bit` file (given directly or inside a bundle/build directory) into SRAM.

    `cable=None` resolves the `openFPGALoader` cable from the target's exported `jtag_cable`
    (`hw_manifest.json` / `bundle_manifest.json` / `csr.csv` `litenpu_jtag_cable`) next to the bitstream;
    builds without that metadata require an explicit `cable`.
    """
    target = Path(bit_or_dir).resolve()
    if target.is_file():
        bit_path = target
    elif target.is_dir():
        candidates = [target / "fpga.bit"]
        if (target / "gateware").is_dir():
            candidates.extend(sorted((target / "gateware").glob("*.bit")))
        if (target / "soc" / "gateware").is_dir():
            candidates.extend(sorted((target / "soc" / "gateware").glob("*.bit")))
        found = _first_existing(candidates)
        if found is None:
            raise FileNotFoundError(f"No SRAM .bit file found in {target}")
        bit_path = Path(found)
    else:
        raise FileNotFoundError(f"Bitstream path not found: {target}")

    if not cable:
        # Metadata lives beside `fpga.bit` (bundle / hw dir), or one level above a raw `gateware/<top>.bit`.
        hw_dirs = list(dict.fromkeys([target if target.is_dir() else target.parent, bit_path.parent, bit_path.parent.parent]))
        for hw_dir in hw_dirs:
            if read_board_constant(hw_dir, "jtag_cable") or read_board_constant(hw_dir, "litenpu_jtag_cable"):
                cable = resolve_jtag_cable(None, hw_dir)
                break
        else:
            cable = resolve_jtag_cable(None, hw_dirs[0])  # Raises the "pass --cable explicitly" error.
    loader_bin = shutil.which("openFPGALoader") or "openFPGALoader"
    print(f"[LOAD] Programming FPGA volatile SRAM via openFPGALoader ({cable}): {bit_path}")
    subprocess.run([loader_bin, "-c", cable, str(bit_path)], check=True)
    return bit_path


# LiteX BIOS SerialBoot & `boot.json` Bundle Helpers -----------------------------------------------

def export_boot_json(
    output_dir: Path | str,
    image_entries: list[tuple[str, int]],
    boot_addr: int = 0x40000000,
) -> Path:
    """Write a LiteX `boot.json` compatible with BOTH `litex_term --images` and SDCard/TFTP BIOS boot."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {}
    for filename, addr in image_entries:
        manifest[filename] = f"0x{int(addr):08x}"
    manifest["bootargs"] = {"addr": f"0x{int(boot_addr):08x}"}
    manifest_path = out / "boot.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def export_sdcard_bundle(
    output_dir: Path | str,
    fw_bytes: bytes,
    named_segments: list[tuple[str, int, bytes]],
    boot_addr: int = 0x40000000,
) -> Path:
    """Export FAT32 SDCard `boot.json` + binary segments (compacting large lists under 1024B limit)."""
    if len(fw_bytes) > 0x00100000:
        raise ValueError(
            f"Boot firmware size ({len(fw_bytes)} B) exceeds 0x00100000-byte payload split window."
        )
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    image_entries: list[tuple[str, int]] = []
    split_addr = int(boot_addr) + 0x00100000

    if len(named_segments) <= 8:
        for seg_name, addr, blob in named_segments:
            fname = f"{seg_name}.bin"
            (out / fname).write_bytes(blob)
            image_entries.append((fname, addr))
    else:
        sorted_segs = sorted(named_segments, key=lambda item: item[1])
        low_segs    = [s for s in sorted_segs if s[1] < split_addr]
        high_segs   = [s for s in sorted_segs if s[1] >= split_addr]
        for seg_name, addr, blob in low_segs:
            fname = f"{seg_name}.bin"
            (out / fname).write_bytes(blob)
            image_entries.append((fname, addr))
        if high_segs:
            base_addr = high_segs[0][1]
            max_end   = max(a + len(b) for _n, a, b in high_segs)
            buf       = bytearray(align_up(max_end - base_addr, LITENPU_ALIGN_BYTES))
            for _n, addr, blob in high_segs:
                off = addr - base_addr
                buf[off : off + len(blob)] = blob
            (out / "payload.bin").write_bytes(bytes(buf))
            image_entries.append(("payload.bin", base_addr))

    (out / "boot.bin").write_bytes(fw_bytes)
    image_entries.append(("boot.bin", boot_addr))
    return export_boot_json(out, image_entries, boot_addr=boot_addr)


def load_boot_json_segments(boot_json_path: Path | str) -> tuple[list[tuple[int, bytes]], int]:
    """Parse a `boot.json` file and load its `(addr, bytes)` segments + jump address."""
    p       = Path(boot_json_path).resolve()
    raw_obj = json.loads(p.read_text(encoding="utf-8"))
    base    = p.parent

    bootargs  = raw_obj.pop("bootargs", None)
    top_addr  = raw_obj.pop("addr", None)
    segments: list[tuple[int, bytes]] = []
    last_addr = 0x40000000

    for rel_file, addr_val in raw_obj.items():
        if rel_file in ("r1", "r2", "r3"):
            continue
        addr_int  = int(str(addr_val), 0)
        blob      = (base / rel_file).read_bytes()
        segments.append((addr_int, blob))
        last_addr = addr_int

    if isinstance(bootargs, dict) and "addr" in bootargs:
        boot_addr = int(str(bootargs["addr"]), 0)
    elif top_addr is not None:
        boot_addr = int(str(top_addr), 0)
    else:
        boot_addr = last_addr

    return segments, boot_addr


def sync_bios_prompt(ser, timeout: float = 25.0) -> str:
    """Synchronize with LiteX BIOS `litex>` prompt (reboots running scheduler cleanly if active)."""
    ser.reset_input_buffer()
    ser.write(encode_lxsl_frame(SerialCmd.REBOOT) + b"\r\n")
    ser.flush()

    buf      = ""
    deadline = time.monotonic() + timeout
    next_cr  = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf += chunk.decode("utf-8", errors="replace")
            clean = strip_ansi(buf)
            if PROMPT_RE.search(clean):
                return clean
        elif time.monotonic() >= next_cr:
            ser.write(b"\r\n")
            ser.flush()
            next_cr = time.monotonic() + 2.0
    raise TimeoutError(f"Timed out waiting for LiteX BIOS prompt. Tail:\n{strip_ansi(buf)[-600:]}")


def upload_segments_and_boot_sfl(
    ser,
    segments: list[tuple[int, bytes]],
    jump_addr: int = 0x40000000,
    chunk_size: int = 240,
) -> float:
    """Upload multiple `(ddr_addr, data)` segments via BIOS `serialboot` (SFL) and jump to `jump_addr`."""
    ser.reset_input_buffer()
    ser.write(b"serialboot\r\n")
    ser.flush()

    rx_window = bytearray()
    deadline  = time.monotonic() + 6.0
    matched   = False
    while time.monotonic() < deadline:
        b = ser.read(1)
        if b:
            rx_window.extend(b)
            if rx_window.endswith(SFL_MAGIC_REQ):
                ser.write(SFL_MAGIC_ACK)
                ser.flush()
                matched = True
                break
    if not matched:
        raise RuntimeError(
            f"Did not receive SFL_MAGIC_REQ from BIOS. Received: {bytes(rx_window[-120:])!r}"
        )

    def send_frame_checked(cmd: int, payload: bytes, retries: int = 8) -> None:
        pkt = encode_sfl_frame(cmd, payload)
        for attempt in range(retries):
            ser.write(pkt)
            ser.flush()
            ack = ser.read(1)
            if ack == SFL_ACK_SUCCESS:
                return
            if ack in (SFL_ACK_CRCERR, SFL_ACK_ERROR):
                continue
            raise RuntimeError(
                f"SFL frame cmd=0x{cmd:02x} failed on attempt {attempt + 1}: reply={ack!r}"
            )
        raise RuntimeError(f"SFL frame cmd=0x{cmd:02x} exceeded {retries} CRC retries.")

    old_timeout = ser.timeout
    ser.timeout = 1.5
    t0 = time.monotonic()
    try:
        for base_addr, blob in segments:
            for off in range(0, len(blob), chunk_size):
                piece   = blob[off : off + chunk_size]
                payload = (base_addr + off).to_bytes(4, "big") + piece
                send_frame_checked(SFL_CMD_LOAD, payload)
        send_frame_checked(SFL_CMD_JUMP, jump_addr.to_bytes(4, "big"))
    finally:
        ser.timeout = old_timeout

    return time.monotonic() - t0


def parse_scheduler_serial_log(raw_text: str) -> dict:
    """Parse scheduler boot banner, `[HW_CAPS]`, `[LITENPU_SCHED_READY]`, and `[SCHED]` stage lines."""
    clean   = strip_ansi(raw_text)
    m_caps  = HW_CAPS_RE.search(clean)
    m_ready = SCHED_READY_RE.search(clean)
    return {
        "boot_seen":    "[LITENPU_SCHED_BOOT]" in clean,
        "hw_caps":      json.loads(m_caps.group(1)) if m_caps else {},
        "sched_ready":  json.loads(m_ready.group(1)) if m_ready else {},
        "sched_lines":  [m.strip() for m in SCHED_LINE_RE.findall(clean)],
        "sched_stages": SCHED_STAGE_RE.findall(clean),
    }


def wait_scheduler_ready(
    ser,
    timeout: float = 15.0,
    echo: bool = True,
    sched_debug: SchedDebugLevel | int | str = SchedDebugLevel.INFO,
) -> dict:
    """Capture scheduler startup banner until `[LITENPU_SCHED_READY] {...}` (or PING in silent mode)."""
    dbg_level = SchedDebugLevel.parse(sched_debug)
    if dbg_level == SchedDebugLevel.SILENT:
        deadline = time.monotonic() + timeout
        client   = LXSLClient(ser, cmd_timeout=0.5)
        while time.monotonic() < deadline:
            try:
                if client.ping() == b"PONG":
                    return {
                        "raw_log":     "",
                        "hw_caps":     {},
                        "sched_ready": {"debug": int(SchedDebugLevel.SILENT), "silent": True},
                    }
            except Exception:
                time.sleep(0.05)
        raise TimeoutError("Timed out waiting for silent LiteNPU scheduler (`LITENPU_SCHED_DEBUG_SILENT`) PING reply.")

    buf      = ""
    deadline = time.monotonic() + timeout
    ready_nl = re.compile(r"\[LITENPU_SCHED_READY\]\s*(\{[^\n]*\})\r?\n")

    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            text = chunk.decode("utf-8", errors="replace")
            if echo:
                sys.stdout.write(text)
                sys.stdout.flush()
            buf += text
            clean = strip_ansi(buf)
            if ready_nl.search(clean):
                parsed = parse_scheduler_serial_log(clean)
                return {
                    "raw_log":     clean,
                    "hw_caps":     parsed["hw_caps"],
                    "sched_ready": parsed["sched_ready"],
                }
    raise TimeoutError(
        f"Timed out waiting for [LITENPU_SCHED_READY]. Captured:\n{strip_ansi(buf)[-800:]}"
    )


# Framed "LXSL" Runtime Scheduler Client (LEGACY / DEPRECATED debug path) --------------------------

class LXSLClient:
    """Legacy/deprecated host serial client for the persistent soft-core LiteNPU scheduler."""

    def __init__(self, ser, cmd_timeout: float = 3.0, echo_console: bool = False):
        self.ser          = ser
        self.cmd_timeout  = cmd_timeout
        self.echo_console = echo_console
        self.console_log  = ""
        self._seq         = 0

    def _read_exact(self, nbytes: int, timeout: float) -> bytes:
        out      = bytearray()
        deadline = time.monotonic() + timeout
        while len(out) < nbytes and time.monotonic() < deadline:
            chunk = self.ser.read(nbytes - len(out))
            if chunk:
                out.extend(chunk)
        if len(out) != nbytes:
            raise TimeoutError(f"LXSL timed out reading {nbytes} bytes (got {len(out)}).")
        return bytes(out)

    def _recv_reply_frame(self, timeout: float) -> bytes:
        sync_bytes = struct.pack("<I", LITENPU_SERIAL_SYNC)
        win        = bytearray()
        deadline   = time.monotonic() + timeout
        while time.monotonic() < deadline:
            b = self.ser.read(1)
            if b:
                win.extend(b)
                if len(win) > 4:
                    del win[:-4]
                if bytes(win) == sync_bytes:
                    break
        else:
            raise TimeoutError("Timed out waiting for LXSL reply sync header.")

        meta = self._read_exact(11, timeout)
        cmd, _seq, chunk_len, _tot = struct.unpack("<BHII", meta)
        if cmd != int(SerialCmd.REPLY):
            raise RuntimeError(f"Unexpected LXSL reply cmd=0x{cmd:02x} (expected 0x80).")

        payload = self._read_exact(chunk_len, timeout) if chunk_len > 0 else b""
        (rx_crc,) = struct.unpack("<I", self._read_exact(4, timeout))
        calc_crc = compute_crc32(payload)
        if rx_crc != calc_crc:
            raise RuntimeError(
                f"LXSL reply CRC32 mismatch: expected 0x{calc_crc:08x}, got 0x{rx_crc:08x}."
            )
        return payload

    def send_command(
        self,
        cmd: SerialCmd | int,
        payload: bytes = b"",
        expect_reply: bool = True,
        retries: int = 3,
    ) -> bytes:
        seq = self._seq & 0xFFFF
        self._seq += 1
        frame = encode_lxsl_frame(int(cmd), payload, seq=seq)

        for attempt in range(retries):
            self.ser.write(frame)
            self.ser.flush()

            deadline = time.monotonic() + self.cmd_timeout
            ack_byte = None
            pre_text = bytearray()
            while time.monotonic() < deadline:
                b = self.ser.read(1)
                if not b:
                    continue
                if b[0] in (LITENPU_SERIAL_ACK, LITENPU_SERIAL_NAK):
                    ack_byte = b[0]
                    break
                pre_text.extend(b)

            if pre_text:
                decoded = pre_text.decode("utf-8", errors="replace")
                self.console_log += decoded
                if self.echo_console:
                    sys.stdout.write(decoded)
                    sys.stdout.flush()

            if ack_byte == LITENPU_SERIAL_ACK:
                if not expect_reply:
                    return b""
                return self._recv_reply_frame(self.cmd_timeout)
            if ack_byte == LITENPU_SERIAL_NAK and attempt + 1 < retries:
                continue
            raise RuntimeError(
                f"LXSL command 0x{int(cmd):02x} failed on attempt {attempt + 1} (ack={ack_byte!r})."
            )
        raise RuntimeError(f"LXSL command 0x{int(cmd):02x} exhausted retries.")

    def ping(self) -> bytes:
        return self.send_command(SerialCmd.PING)

    def query_status(self) -> dict:
        raw = self.send_command(SerialCmd.QUERY_STATUS)
        pending, act_slot, act_job, comp, fail, canc, tbl_base = struct.unpack("<iiiIIII", raw)
        return {
            "pending":        pending,
            "active_slot":    act_slot,
            "active_job_id":  act_job,
            "completed_jobs": comp,
            "failed_jobs":    fail,
            "cancelled_jobs": canc,
            "table_base":     tbl_base,
        }

    def write_mem(self, addr: int, data: bytes, chunk_size: int = 512) -> None:
        if chunk_size <= 0 or chunk_size > 1024:
            raise ValueError("LXSL write_mem chunk_size must be in 1..1024.")
        for off in range(0, len(data), chunk_size):
            piece   = data[off : off + chunk_size]
            payload = struct.pack("<I", (addr + off) & 0xFFFFFFFF) + piece
            self.send_command(SerialCmd.WRITE_MEM, payload, expect_reply=False)

    def read_mem(self, addr: int, length: int, chunk_size: int = 512) -> bytes:
        if chunk_size <= 0 or chunk_size > 1024:
            raise ValueError("LXSL read_mem chunk_size must be in 1..1024.")
        out = bytearray()
        for off in range(0, length, chunk_size):
            req_len = min(chunk_size, length - off)
            payload = struct.pack("<II", (addr + off) & 0xFFFFFFFF, req_len)
            out.extend(self.send_command(SerialCmd.READ_MEM, payload, expect_reply=True))
        return bytes(out)

    def add_job(self, job: JobDesc) -> tuple[int, int, int]:
        raw = self.send_command(SerialCmd.ADD_JOB, job.pack(), expect_reply=True)
        return struct.unpack("<iii", raw)

    def remove_job(self, job_id: int) -> tuple[int, int, int]:
        raw = self.send_command(SerialCmd.REMOVE_JOB, struct.pack("<I", job_id & 0xFFFFFFFF), expect_reply=True)
        return struct.unpack("<iii", raw)

    def set_table(self, table_addr: int, max_bytes: int = 0) -> tuple[int, int, int]:
        payload = struct.pack("<II", table_addr & 0xFFFFFFFF, max_bytes & 0xFFFFFFFF)
        raw = self.send_command(SerialCmd.SET_TABLE, payload, expect_reply=True)
        return struct.unpack("<iii", raw)

    def wait_until_idle(self, timeout: float = 30.0, poll_interval: float = 0.01) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            st = self.query_status()
            if st["pending"] == 0 and st["active_slot"] < 0:
                return st
            time.sleep(poll_interval)
        raise TimeoutError("Timed out waiting for LiteNPU scheduler pending queue to drain.")

    def read_xadc(self, csr_or_dir: Path | str) -> dict[str, float | int]:
        return read_xadc_telemetry(self, csr_or_dir)

    def reboot(self) -> None:
        self.send_command(SerialCmd.REBOOT, b"", expect_reply=False)


# System Monitor Live Telemetry Helper (7-Series XADC / UltraScale(+) SYSMON via `LXSLClient.read_mem`) ---

def convert_xadc_raw_sample(
    raw_temp: int,
    raw_vccint: int | None = None,
    raw_vccaux: int | None = None,
    raw_vccbram: int | None = None,
    *,
    temp_divisor: int,
    voltage_divisor: int,
    temp_scale: float,
    temp_offset: float,
    voltage_scale: float,
) -> dict[str, float | int]:
    """Convert raw Xilinx System Monitor codes into Celsius & Volts.

    There are intentionally no board defaults: pass the target's `xadc_hwmon_*` values (`csr.csv`),
    scaled to degrees C / volts (`temp_scale = xadc_hwmon_temp_scale / 1000`, `temp_offset =
    xadc_hwmon_temp_offset / 1000`, `voltage_scale = xadc_hwmon_voltage_scale / 1000`). For reference,
    the 12-bit 7-Series `S7SystemMonitor` uses `4096, 4096, 503.975, 273.15, 3.0` and the 10-bit
    UltraScale+ `SYSMONE4` uses `1024, 1024, 507.592, 279.427, 3.0`.
    """
    if int(temp_divisor) < 1 or int(voltage_divisor) < 1:
        raise ValueError(f"System Monitor divisors must be >= 1 (got temp={temp_divisor}, voltage={voltage_divisor}).")
    t_mask = int(temp_divisor) - 1
    v_mask = int(voltage_divisor) - 1
    t_code = int(raw_temp) & t_mask
    out: dict[str, float | int] = {
        "raw_temperature": t_code,
        "temp_c":          round((float(t_code) * float(temp_scale) / float(temp_divisor)) - float(temp_offset), 2),
    }
    for key, val in (("vccint", raw_vccint), ("vccaux", raw_vccaux), ("vccbram", raw_vccbram)):
        if val is not None:
            v_code = int(val) & v_mask
            out[f"raw_{key}"] = v_code
            out[f"{key}_v"]   = round((float(v_code) * float(voltage_scale)) / float(voltage_divisor), 4)
    return out


def read_xadc_telemetry(client: LXSLClient, csr_or_dir: Path | str) -> dict[str, float | int]:
    """Read live FPGA die temperature & `VCCINT/VCCAUX/VCCBRAM` over `LXSL` using `csr.csv` MMIO addresses."""
    target = Path(csr_or_dir).expanduser().resolve()
    if target.is_dir():
        csr_p = _first_existing([target / "csr.csv", target / "soc" / "csr.csv"])
        if csr_p is None:
            raise FileNotFoundError(f"Could not find csr.csv in {target}")
        csr_path = Path(csr_p)
    else:
        csr_path = target

    csrs, consts = parse_csr_csv(csr_path)
    if "xadc_temperature" not in csrs:
        raise KeyError(f"`xadc_temperature` CSR not present in {csr_path}; build SoC with XADC enabled.")

    # No 7-Series fallbacks: the target must export every `xadc_hwmon_*` constant (written by LiteX for
    # each 7-Series / UltraScale(+) System Monitor).
    hwmon_keys = (
        "xadc_hwmon_temp_scale",
        "xadc_hwmon_temp_divisor",
        "xadc_hwmon_temp_offset",
        "xadc_hwmon_voltage_scale",
        "xadc_hwmon_voltage_divisor",
    )
    missing = [k for k in hwmon_keys if k not in consts]
    if missing:
        raise KeyError(
            f"{csr_path} lacks System Monitor conversion constants {missing}; rebuild the SoC with a "
            "System Monitor (`XilinxSystemMonitor.expose_hwmon()` / `add_xadc`) enabled."
        )
    try:
        t_div    = int(consts["xadc_hwmon_temp_divisor"])
        v_div    = int(consts["xadc_hwmon_voltage_divisor"])
        t_scale  = float(consts["xadc_hwmon_temp_scale"])    / 1000.0
        t_offset = float(consts["xadc_hwmon_temp_offset"])   / 1000.0
        v_scale  = float(consts["xadc_hwmon_voltage_scale"]) / 1000.0
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric System Monitor `xadc_hwmon_*` constant in {csr_path}: {exc}") from exc

    # Single burst `read_mem` across `[min_addr .. max_addr + 4)` when XADC CSRs are contiguous!
    reg_names = [n for n in ("xadc_temperature", "xadc_vccint", "xadc_vccaux", "xadc_vccbram") if n in csrs]
    addrs     = [csrs[n] for n in reg_names]
    min_a     = min(addrs)
    span_b    = (max(addrs) - min_a) + 4
    vals: dict[str, int] = {}
    def _read_with_live_mmio_retry(addr: int, length: int, retries: int = 4) -> bytes:
        for attempt in range(retries):
            try:
                return client.read_mem(addr, length)
            except RuntimeError:
                if attempt + 1 >= retries:
                    raise
                if getattr(client, "ser", None) is not None and hasattr(client.ser, "reset_input_buffer"):
                    client.ser.reset_input_buffer()
        raise RuntimeError("Unreachable XADC read retry exit.")

    if span_b <= 64:
        block = _read_with_live_mmio_retry(min_a, span_b)
        for n in reg_names:
            off     = csrs[n] - min_a
            vals[n] = int(struct.unpack_from("<I", block, off)[0])
    else:
        for n in reg_names:
            vals[n] = int(struct.unpack("<I", _read_with_live_mmio_retry(csrs[n], 4))[0])

    return convert_xadc_raw_sample(
        vals["xadc_temperature"],
        vals.get("xadc_vccint"),
        vals.get("xadc_vccaux"),
        vals.get("xadc_vccbram"),
        temp_divisor    = t_div,
        voltage_divisor = v_div,
        temp_scale      = t_scale,
        temp_offset     = t_offset,
        voltage_scale   = v_scale,
    )


# Manual Bring-Up & Debug Command Formatter --------------------------------------------------------

def format_debug_commands(
    bundle_or_hw_dir: Path | str,
    *,
    port: str | None = None,
    baud: int = 115200,
    cable: str | None = None,
    has_bitstream: bool = True,
    is_bundle: bool = True,
) -> str:
    """Return copy-pasteable manual bring-up, UART terminal, and debug helper commands.

    `cable=None` resolves the `openFPGALoader` cable from the target's exported `jtag_cable` in
    `bundle_or_hw_dir`; if the build carries no such metadata, a `<CABLE>` placeholder is printed.
    """
    if port is None:
        port = "/dev/ttyUSB0"
    d     = Path(bundle_or_hw_dir).resolve()
    bit_p = d / "fpga.bit"
    lines: list[str] = []

    if has_bitstream:
        # Display-only helper: never fail a build/bundle summary over missing cable metadata.
        try:
            cable = resolve_jtag_cable(cable, d)
        except ValueError:
            cable = "<CABLE>"
        lines.extend([
            "  1) Load FPGA bitstream into volatile SRAM (JTAG):",
            f"     openFPGALoader -c {cable} {bit_p}",
            "",
        ])

    if is_bundle:
        boot_json = d / "boot.json"
        lines.extend([
            "  2) Manual upload + interactive UART console (upstream LiteX terminal):",
            f"     litex_term {port} --speed {baud} --images {boot_json}",
            "     (Tip: at 'litex>' prompt type 'serialboot' + Enter to upload & boot; Ctrl+C twice to exit)",
            "",
            "  3) Scripted one-shot load & live scheduler status query (auto-reboots if running):",
            f"     python3 deploy/transport.py load --bundle {d}{f' --load-bitstream --cable {cable}' if has_bitstream else ''} --port {port} --baud {baud}",
            f"     python3 deploy/transport.py status --port {port} --baud {baud}",
            "",
            "  4) Attach raw UART console only (without re-uploading):",
            f"     litex_term {port} --speed {baud}",
            "",
            "  5) Run full automated verification & performance benchmark on this bundle:",
            f"     python3 bench/run_hw_test.py --bundle {d}{f' --load --cable {cable}' if has_bitstream else ''} --port {port} --baud {baud}",
        ])
    else:
        lines.extend([
            "  2) Open interactive LiteX BIOS UART console:",
            f"     litex_term {port} --speed {baud}",
            "",
            "  3) Package bitstream + scheduler FW + ONNX model into a ready-to-load bundle:",
            f"     python3 deploy/bundle.py --hw-dir {d} --model <model.onnx> --output-dir build/bundle_out",
        ])

    return "\n".join(lines)


# Manual Board Control CLI (`deploy/transport.py`) -------------------------------------------------

def build_ctl_parser() -> argparse.ArgumentParser:
    default_port = "/dev/ttyUSB0"
    p = argparse.ArgumentParser(
        description = "Manual board bring-up, bundle loader & live LXSL debug tool for LiteNPU.",
    )
    sub = p.add_subparsers(dest="subcmd", required=True)

    p_load = sub.add_parser("load", help="Upload a deployment bundle over BIOS serialboot and boot scheduler.")
    p_load.add_argument("--bundle",         required=True, type=Path, help="Deployment bundle directory containing `boot.json`.")
    p_load.add_argument("--load-bitstream", action="store_true",      help="Program `<bundle>/fpga.bit` into SRAM via openFPGALoader first.")
    p_load.add_argument("--cable",          default=None,             help="openFPGALoader cable name (default: the bundle's exported `jtag_cable`).")
    p_load.add_argument("--port",           default=default_port,     help="Serial UART device.")
    p_load.add_argument("--baud",           default=115200, type=int, help="Serial UART baudrate.")

    p_st = sub.add_parser("status", help="Ping running scheduler and print queue/slot status over LXSL.")
    p_st.add_argument("--port", default=default_port,     help="Serial UART device.")
    p_st.add_argument("--baud", default=115200, type=int, help="Serial UART baudrate.")

    p_rm = sub.add_parser("read-mem", help="Read DDR bytes from running scheduler over LXSL.")
    p_rm.add_argument("--port",   default=default_port,                help="Serial UART device.")
    p_rm.add_argument("--baud",   default=115200, type=int,            help="Serial UART baudrate.")
    p_rm.add_argument("--addr",   required=True, type=lambda x: int(x, 0), help="Physical DDR address (e.g. 0x40040000).")
    p_rm.add_argument("--length", required=True, type=lambda x: int(x, 0), help="Number of bytes to read.")
    p_rm.add_argument("--out",    default=None, type=Path,             help="Optional output file path.")

    p_rb = sub.add_parser("reboot", help="Send LXSL REBOOT frame to return soft-core to LiteX BIOS.")
    p_rb.add_argument("--port", default=default_port,     help="Serial UART device.")
    p_rb.add_argument("--baud", default=115200, type=int, help="Serial UART baudrate.")

    p_cmd = sub.add_parser("commands", help="Print manual debug & bring-up commands for a bundle or hw directory.")
    p_cmd.add_argument("--dir",   required=True, type=Path, help="Deployment bundle or hardware build directory.")
    p_cmd.add_argument("--port",  default=default_port)
    p_cmd.add_argument("--baud",  default=115200, type=int)
    p_cmd.add_argument("--cable", default=None, help="openFPGALoader cable name (default: the directory's exported `jtag_cable`).")

    p_xa = sub.add_parser("xadc", help="Read live System Monitor (7-Series XADC / UltraScale(+) SYSMON) die temperature & VCCINT/VCCAUX/VCCBRAM over LXSL.")
    p_xa.add_argument("--dir",  required=True, type=Path, help="Hardware/SoC/bundle directory or `csr.csv` path.")
    p_xa.add_argument("--port", default=default_port,     help="Serial UART device.")
    p_xa.add_argument("--baud", default=115200, type=int, help="Serial UART baudrate.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_ctl_parser().parse_args(argv)

    if args.subcmd == "commands":
        d = args.dir.resolve()
        is_bundle = (d / "boot.json").is_file()
        has_bit   = (d / "fpga.bit").is_file()
        print(format_debug_commands(d, port=args.port, baud=args.baud, cable=args.cable, has_bitstream=has_bit, is_bundle=is_bundle))
        return 0

    if args.subcmd == "load":
        bdir        = args.bundle.resolve()
        bman_path   = bdir / "bundle_manifest.json"
        bman        = json.loads(bman_path.read_text(encoding="utf-8")) if bman_path.is_file() else {}
        dbg_level   = SchedDebugLevel.parse(bman.get("sched_debug", SchedDebugLevel.INFO))
        segs, boot_addr = load_boot_json_segments(bdir / "boot.json")
        ser = serial.Serial(args.port, args.baud, timeout=0.05, write_timeout=2.0)
        try:
            if args.load_bitstream:
                ser.reset_input_buffer()
                load_sram_bitstream(bdir, cable=args.cable)
            sync_bios_prompt(ser, timeout=25.0)
            up_sec    = upload_segments_and_boot_sfl(ser, segs, jump_addr=boot_addr)
            boot_info = wait_scheduler_ready(ser, timeout=15.0, sched_debug=dbg_level)
            st        = LXSLClient(ser, echo_console=(dbg_level >= SchedDebugLevel.INFO)).query_status()
        finally:
            ser.close()
        print(json.dumps({
            "upload_seconds": round(up_sec, 3),
            "hw_caps":        boot_info["hw_caps"],
            "sched_ready":    boot_info["sched_ready"],
            "status":         st,
        }, indent=2))
        return 0

    ser = serial.Serial(args.port, args.baud, timeout=0.05, write_timeout=2.0)
    try:
        client = LXSLClient(ser)
        if args.subcmd == "status":
            pong = client.ping().decode("ascii", errors="replace")
            st   = client.query_status()
            print(json.dumps({"ping": pong, **st}, indent=2))
        elif args.subcmd == "read-mem":
            data = client.read_mem(args.addr, args.length)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_bytes(data)
                print(f"Wrote {len(data)} bytes from 0x{args.addr:08x} to {args.out}")
            else:
                print(data.hex())
        elif args.subcmd == "reboot":
            client.reboot()
            print("Sent REBOOT frame.")
        elif args.subcmd == "xadc":
            print(json.dumps(read_xadc_telemetry(client, args.dir), indent=2))
    finally:
        ser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
