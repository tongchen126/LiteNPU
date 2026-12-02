#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Host-side DDR memory staging, BIOS SFL/SDCard boot loaders, and live LXSL client."""

import csv
import json
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    LITEXNN_SERIAL_ACK,
    LITEXNN_SERIAL_NAK,
    LITEXNN_SERIAL_SYNC,
    JobDesc,
    SerialCmd,
    align_up,
    compute_crc32,
)

# LiteX BIOS SerialBoot (SFL) Constants & CRC16-CCITT ---------------------------------------------

SFL_MAGIC_REQ   = b"sL5DdSMmkekro\n"
SFL_MAGIC_ACK   = b"z6IHG7cYDID6o\n"
SFL_CMD_ABORT   = 0x00
SFL_CMD_LOAD    = 0x01
SFL_CMD_JUMP    = 0x02
SFL_ACK_SUCCESS = b"K"
SFL_ACK_CRCERR  = b"C"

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

ANSI_RE   = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PROMPT_RE = re.compile(r"litex[^>]*>\s*$")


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
    """Encode a framed runtime 'LXSL' packet with IEEE CRC32."""
    hdr = struct.pack(
        "<IBHII",
        LITEXNN_SERIAL_SYNC,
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
        main_ram_base: int      = 0x40000000,
        table_addr: int         = 0x40040000,
        default_arena_addr: int = 0x40080000,
        default_arena_bytes: int = 0x00080000,
        payload_base: int       = 0x40100000,
    ):
        self.main_ram_base       = main_ram_base
        self.table_addr          = table_addr
        self.default_arena_addr  = default_arena_addr
        self.default_arena_bytes = default_arena_bytes
        self.cursor              = align_up(payload_base, LITEXNN_ALIGN_BYTES)
        self.named_segments: list[tuple[str, int, bytes]] = []

    def stage_bytes(self, name: str, data: bytes, align: int = LITEXNN_ALIGN_BYTES) -> int:
        addr = align_up(self.cursor, align)
        self.named_segments.append((name, addr, bytes(data)))
        self.cursor = align_up(addr + max(1, len(data)), LITEXNN_ALIGN_BYTES)
        return addr

    def alloc_buffer(
        self,
        name: str,
        length: int,
        fill: int = 0x00,
        align: int = LITEXNN_ALIGN_BYTES,
    ) -> int:
        return self.stage_bytes(name, bytes([fill & 0xFF]) * length, align=align)

    @property
    def sfl_segments(self) -> list[tuple[int, bytes]]:
        return [(addr, data) for _name, addr, data in self.named_segments]


# SoC Metadata & FPGA Bitstream Helpers ------------------------------------------------------------

def parse_csr_csv(csr_csv_path: Path) -> tuple[dict, dict]:
    csrs      = {}
    constants = {}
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


def load_sram_bitstream(build_dir: Path, cable: str = "digilent_hs2") -> None:
    gateware_dir = build_dir / "gateware"
    bits = sorted(gateware_dir.glob("*.bit"))
    if not bits:
        raise FileNotFoundError(f"No SRAM .bit file found in {gateware_dir}")
    bit_path = bits[0]
    print(f"[LOAD] Programming FPGA volatile SRAM via openFPGALoader ({cable}): {bit_path}")
    subprocess.run(["/usr/bin/openFPGALoader", "-c", cable, str(bit_path)], check=True)


# LiteX BIOS SerialBoot & SDCard Bundle Helpers ----------------------------------------------------

def sync_bios_prompt(ser, timeout: float = 25.0) -> str:
    """Synchronize with LiteX BIOS `litex>` prompt (reboots running scheduler cleanly if active)."""
    ser.reset_input_buffer()
    # Send LXSL REBOOT frame first in case the persistent scheduler daemon is currently active.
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
            if ack == SFL_ACK_CRCERR:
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


def wait_scheduler_ready(ser, timeout: float = 15.0, echo: bool = True) -> dict:
    """Capture scheduler startup banner until `[LITEXNN_SCHED_READY] {...}` newline."""
    buf      = ""
    deadline = time.monotonic() + timeout
    ready_re = re.compile(r"\[LITEXNN_SCHED_READY\]\s*(\{[^\n]*\})\r?\n")
    caps_re  = re.compile(r"\[HW_CAPS\]\s*(\{[^\n]*\})")

    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            text = chunk.decode("utf-8", errors="replace")
            if echo:
                sys.stdout.write(text)
                sys.stdout.flush()
            buf += text
            clean = strip_ansi(buf)
            m_ready = ready_re.search(clean)
            if m_ready:
                m_caps = caps_re.search(clean)
                return {
                    "raw_log":     clean,
                    "hw_caps":     json.loads(m_caps.group(1)) if m_caps else {},
                    "sched_ready": json.loads(m_ready.group(1)),
                }
    raise TimeoutError(
        f"Timed out waiting for [LITEXNN_SCHED_READY]. Captured:\n{strip_ansi(buf)[-800:]}"
    )


def export_sdcard_bundle(
    output_dir: Path,
    fw_bytes: bytes,
    named_segments: list[tuple[str, int, bytes]],
    boot_addr: int = 0x40000000,
) -> Path:
    """Export FAT32 SDCard `boot.json` + binary segments matching LiteX BIOS SDCard boot format."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    boot_manifest: dict[str, str] = {}
    for seg_name, addr, blob in named_segments:
        fname = f"{seg_name}.bin"
        (output_dir / fname).write_bytes(blob)
        boot_manifest[fname] = f"0x{addr:08x}"

    # Place `boot.bin` last in `boot.json` so LiteX BIOS jumps to `boot_addr` after loading segments.
    (output_dir / "boot.bin").write_bytes(fw_bytes)
    boot_manifest["boot.bin"] = f"0x{boot_addr:08x}"
    boot_manifest["addr"]     = f"0x{boot_addr:08x}"

    manifest_path = output_dir / "boot.json"
    manifest_path.write_text(json.dumps(boot_manifest, indent=2), encoding="utf-8")
    return manifest_path


# Framed "LXSL" Runtime Scheduler Client -----------------------------------------------------------

class LXSLClient:
    """Host serial client for interacting with the persistent soft-core LiteXNN scheduler."""

    def __init__(self, ser, cmd_timeout: float = 3.0):
        self.ser         = ser
        self.cmd_timeout = cmd_timeout
        self._seq        = 0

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
        sync_bytes = struct.pack("<I", LITEXNN_SERIAL_SYNC)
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
            while time.monotonic() < deadline:
                b = self.ser.read(1)
                if not b:
                    continue
                if b[0] in (LITEXNN_SERIAL_ACK, LITEXNN_SERIAL_NAK):
                    ack_byte = b[0]
                    break

            if ack_byte == LITEXNN_SERIAL_ACK:
                if not expect_reply:
                    return b""
                return self._recv_reply_frame(self.cmd_timeout)
            if ack_byte == LITEXNN_SERIAL_NAK and attempt + 1 < retries:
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
        raise TimeoutError("Timed out waiting for LiteXNN scheduler pending queue to drain.")

    def reboot(self) -> None:
        self.send_command(SerialCmd.REBOOT, b"", expect_reply=False)
