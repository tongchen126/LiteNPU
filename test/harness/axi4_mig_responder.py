#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared fast cycle-bounded AXI4 / MIG multi-outstanding responder and protocol monitor.

Reusable across:
- Migen / LiteX AXI4 interfaces (`AXIInterface`, `MIGAXIAdapter`, `TensorDMAAXI`,
  `VRAMDMAAXIBridge`) via :class:`MigenAXI4MIGResponder` (lazy `migen` import).
- Pure-Python behavioral stimulus and Vivado `xsim` / SystemVerilog bus traces via
  :class:`AXI4MIGResponder`, :class:`AXI4ProtocolMonitor`, :func:`parse_sv_trace_csv`,
  and :func:`parse_sv_trace_jsonl`.
- Multi-master arbitration fairness / anti-starvation verification (e.g. `core0`,
  `core1`, `vram_dma`, `cpu_mem_bridge`) via :class:`BurstQuantumFairnessMonitor`.

Layer purity: this module NEVER imports `targets/` and never embeds absolute paths.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import io
import json
import random
from typing import Any, Callable, Iterable, Sequence


# AXI4 Protocol Constants --------------------------------------------------------------------------
# Values match AMBA AXI4 and `litex.soc.interconnect.axi` (`BURST_*`, `RESP_*`).

DEFAULT_MAX_CYCLES = 2000

AXI_BURST_FIXED = 0b00
AXI_BURST_INCR  = 0b01
AXI_BURST_WRAP  = 0b10

AXI_RESP_OKAY   = 0b00  # 0
AXI_RESP_EXOKAY = 0b01  # 1
AXI_RESP_SLVERR = 0b10  # 2
AXI_RESP_DECERR = 0b11  # 3

VALID_DATA_WIDTHS = (32, 64, 128, 256)
COMMON_ADDR_WIDTHS = (31, 32, 48)


class CycleCapExceededError(RuntimeError):
    """Raised when a bounded simulation exceeds its configured `max_cycles` cap."""


# Violation Records --------------------------------------------------------------------------------

@dataclass(frozen=True)
class ProtocolViolation:
    """Structured AXI4 protocol or fairness violation record."""

    cycle: int
    code: str
    channel: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def format_short(self) -> str:
        return f"[cycle {self.cycle}][{self.channel}][{self.code}] {self.message}"


# Backpressure & Error Injection -------------------------------------------------------------------

class BackpressureSchedule:
    """Deterministic single-channel ready/valid backpressure schedule."""

    VALID_MODES = ("always_ready", "periodic", "random", "pattern")

    def __init__(
        self,
        mode: str = "always_ready",
        *,
        on_cycles: int = 1,
        off_cycles: int = 0,
        phase: int = 0,
        ready_prob: float = 1.0,
        seed: int = 0,
        pattern: Sequence[int | bool] = (),
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported backpressure mode {mode!r}; expected one of {self.VALID_MODES}")
        if mode == "periodic":
            if on_cycles < 1 or off_cycles < 0:
                raise ValueError("periodic mode requires on_cycles >= 1 and off_cycles >= 0")
        elif mode == "random":
            if not (0.0 < float(ready_prob) <= 1.0):
                raise ValueError("random mode requires 0.0 < ready_prob <= 1.0")
        elif mode == "pattern":
            if not pattern or not any(bool(x) for x in pattern):
                raise ValueError("pattern mode requires a non-empty sequence with at least one truthy entry")

        self.mode = mode
        self.on_cycles = int(on_cycles)
        self.off_cycles = int(off_cycles)
        self.phase = int(phase)
        self.ready_prob = float(ready_prob)
        self.seed = int(seed)
        self.pattern = tuple(1 if bool(x) else 0 for x in pattern)
        self._rng = random.Random(self.seed)

    def clone(self) -> BackpressureSchedule:
        return BackpressureSchedule(
            self.mode,
            on_cycles=self.on_cycles,
            off_cycles=self.off_cycles,
            phase=self.phase,
            ready_prob=self.ready_prob,
            seed=self.seed,
            pattern=self.pattern,
        )

    def next_allow(self, cycle: int) -> bool:
        if self.mode == "always_ready":
            return True
        if self.mode == "periodic":
            period = self.on_cycles + self.off_cycles
            return ((int(cycle) + self.phase) % period) < self.on_cycles
        if self.mode == "pattern":
            return bool(self.pattern[(int(cycle) + self.phase) % len(self.pattern)])
        return self._rng.random() < self.ready_prob


@dataclass
class ChannelBackpressure:
    """Per-channel backpressure configuration for all 5 AXI4 channels."""

    ar: BackpressureSchedule = field(default_factory=lambda: BackpressureSchedule("always_ready"))
    aw: BackpressureSchedule = field(default_factory=lambda: BackpressureSchedule("always_ready"))
    w: BackpressureSchedule = field(default_factory=lambda: BackpressureSchedule("always_ready"))
    r: BackpressureSchedule = field(default_factory=lambda: BackpressureSchedule("always_ready"))
    b: BackpressureSchedule = field(default_factory=lambda: BackpressureSchedule("always_ready"))

    @classmethod
    def always_ready(cls) -> ChannelBackpressure:
        return cls()

    @classmethod
    def periodic(
        cls,
        *,
        on_cycles: int = 2,
        off_cycles: int = 1,
        stagger: bool = True,
    ) -> ChannelBackpressure:
        phases = (0, 1, 2, 0, 1) if stagger else (0, 0, 0, 0, 0)
        return cls(
            ar=BackpressureSchedule("periodic", on_cycles=on_cycles, off_cycles=off_cycles, phase=phases[0]),
            aw=BackpressureSchedule("periodic", on_cycles=on_cycles, off_cycles=off_cycles, phase=phases[1]),
            w=BackpressureSchedule("periodic", on_cycles=on_cycles, off_cycles=off_cycles, phase=phases[2]),
            r=BackpressureSchedule("periodic", on_cycles=on_cycles, off_cycles=off_cycles, phase=phases[3]),
            b=BackpressureSchedule("periodic", on_cycles=on_cycles, off_cycles=off_cycles, phase=phases[4]),
        )

    @classmethod
    def random(cls, *, seed: int = 1, ready_prob: float = 0.65) -> ChannelBackpressure:
        base = int(seed)
        return cls(
            ar=BackpressureSchedule("random", ready_prob=ready_prob, seed=base + 11),
            aw=BackpressureSchedule("random", ready_prob=ready_prob, seed=base + 23),
            w=BackpressureSchedule("random", ready_prob=ready_prob, seed=base + 37),
            r=BackpressureSchedule("random", ready_prob=ready_prob, seed=base + 53),
            b=BackpressureSchedule("random", ready_prob=ready_prob, seed=base + 71),
        )

    def clone(self) -> ChannelBackpressure:
        return ChannelBackpressure(
            ar=self.ar.clone(),
            aw=self.aw.clone(),
            w=self.w.clone(),
            r=self.r.clone(),
            b=self.b.clone(),
        )


@dataclass(frozen=True)
class ErrorInjectionRule:
    """Declarative SLVERR/DECERR injection matcher for read or write responses."""

    resp: int
    tx_index: int | None = None
    beat_idx: int | None = None
    addr_min: int | None = None
    addr_max: int | None = None
    match_id: int | None = None

    def __post_init__(self) -> None:
        if self.resp not in (AXI_RESP_OKAY, AXI_RESP_EXOKAY, AXI_RESP_SLVERR, AXI_RESP_DECERR):
            raise ValueError(f"Invalid AXI4 RESP encoding: {self.resp}")

    def matches(self, tx: dict[str, Any], beat_idx: int | None = None) -> bool:
        if self.tx_index is not None and int(tx["index"]) != self.tx_index:
            return False
        if self.beat_idx is not None and beat_idx is not None and int(beat_idx) != self.beat_idx:
            return False
        if self.match_id is not None and int(tx["id"]) != self.match_id:
            return False
        addr = int(tx["addr"])
        if self.addr_min is not None and addr < self.addr_min:
            return False
        if self.addr_max is not None and addr >= self.addr_max:
            return False
        return True


# Sparse Byte-Addressed Memory ---------------------------------------------------------------------

class SparseByteMemory:
    """Sparse byte-addressed memory supporting full 48/64-bit address spaces."""

    def __init__(self, initial: bytes | bytearray | dict[int, int] | None = None, *, default_byte: int = 0):
        self.default_byte = int(default_byte) & 0xFF
        self._bytes: dict[int, int] = {}
        if isinstance(initial, dict):
            for addr, val in initial.items():
                self._bytes[int(addr)] = int(val) & 0xFF
        elif isinstance(initial, (bytes, bytearray)):
            self.write_bytes(0, initial)

    def write_bytes(self, addr: int, data: bytes | bytearray) -> None:
        base = int(addr)
        for i, byte in enumerate(data):
            self._bytes[base + i] = int(byte) & 0xFF

    def read_bytes(self, addr: int, length: int) -> bytes:
        base = int(addr)
        default = self.default_byte
        return bytes(self._bytes.get(base + i, default) for i in range(int(length)))

    def write_word(self, beat_addr: int, data: int, strb: int, bus_bytes: int) -> None:
        """Apply AXI4 byte-lane strobed write onto the aligned bus word covering `beat_addr`."""
        aligned_base = int(beat_addr) & ~(int(bus_bytes) - 1)
        for lane in range(int(bus_bytes)):
            if (strb >> lane) & 1:
                self._bytes[aligned_base + lane] = (data >> (8 * lane)) & 0xFF

    def read_word(self, beat_addr: int, bus_bytes: int) -> int:
        """Read the aligned AXI4 bus word covering `beat_addr` (little-endian byte lanes)."""
        aligned_base = int(beat_addr) & ~(int(bus_bytes) - 1)
        default = self.default_byte
        val = 0
        for lane in range(int(bus_bytes)):
            val |= self._bytes.get(aligned_base + lane, default) << (8 * lane)
        return val

    def clone(self) -> SparseByteMemory:
        return SparseByteMemory(dict(self._bytes), default_byte=self.default_byte)

    def __len__(self) -> int:
        return len(self._bytes)


# Channel Signal Containers ------------------------------------------------------------------------

@dataclass(frozen=True)
class ARSignals:
    valid: int = 0
    ready: int = 0
    addr: int = 0
    len: int = 0
    size: int = 0
    burst: int = AXI_BURST_INCR
    id: int = 0


@dataclass(frozen=True)
class RSignals:
    valid: int = 0
    ready: int = 0
    data: int = 0
    resp: int = AXI_RESP_OKAY
    last: int = 0
    id: int = 0
    tx_tag: int | None = None


@dataclass(frozen=True)
class AWSignals:
    valid: int = 0
    ready: int = 0
    addr: int = 0
    len: int = 0
    size: int = 0
    burst: int = AXI_BURST_INCR
    id: int = 0


@dataclass(frozen=True)
class WSignals:
    valid: int = 0
    ready: int = 0
    data: int = 0
    strb: int = 0
    last: int = 0


@dataclass(frozen=True)
class BSignals:
    valid: int = 0
    ready: int = 0
    resp: int = AXI_RESP_OKAY
    id: int = 0
    tx_tag: int | None = None


@dataclass(frozen=True)
class SlaveOutputs:
    """Registered slave-driven AXI4 channel outputs visible during a cycle."""

    ar_ready: int = 0
    aw_ready: int = 0
    w_ready: int = 0
    r: RSignals = field(default_factory=RSignals)
    b: BSignals = field(default_factory=BSignals)


@dataclass(frozen=True)
class AXICycleSignals:
    """Complete single-cycle snapshot of all 5 AXI4 channels plus optional abort flag."""

    ar: ARSignals = field(default_factory=ARSignals)
    r: RSignals = field(default_factory=RSignals)
    aw: AWSignals = field(default_factory=AWSignals)
    w: WSignals = field(default_factory=WSignals)
    b: BSignals = field(default_factory=BSignals)
    abort: bool = False
    cycle: int | None = None


# Responder / Monitor Configuration ----------------------------------------------------------------

@dataclass
class AXI4ResponderConfig:
    """Configuration for :class:`AXI4ProtocolMonitor` and :class:`AXI4MIGResponder`."""

    addr_width: int = 48
    mem_addr_bits: int | None = 31
    data_width: int = 256
    id_width: int = 1
    vram_bytes: int | None = None
    max_rd_outstanding: int = 4
    max_wr_outstanding: int = 4
    read_latency: int = 2
    write_b_latency: int = 1
    oob_resp: int = AXI_RESP_DECERR
    allow_narrow_bursts: bool = True
    require_full_beat_alignment: bool = False
    allow_w_before_aw: bool = True
    enforce_outstanding_limit: bool = True
    enforce_oob_resp_check: bool = True
    max_cycles: int = DEFAULT_MAX_CYCLES
    enforce_cycle_cap: bool = True
    backpressure: ChannelBackpressure = field(default_factory=ChannelBackpressure.always_ready)
    r_error_rules: tuple[ErrorInjectionRule, ...] = ()
    b_error_rules: tuple[ErrorInjectionRule, ...] = ()
    r_resp_injector: Callable[[dict[str, Any], int], int | None] | None = None
    b_resp_injector: Callable[[dict[str, Any]], int | None] | None = None
    r_ooo_mode: str = "fifo"
    b_ooo_mode: str = "fifo"
    ooo_seed: int = 0
    read_latency_fn: Callable[[dict[str, Any]], int] | None = None
    write_b_latency_fn: Callable[[dict[str, Any]], int] | None = None

    def __post_init__(self) -> None:
        if self.data_width not in VALID_DATA_WIDTHS:
            raise ValueError(
                f"data_width ({self.data_width}) must be one of {VALID_DATA_WIDTHS}"
            )
        if not (12 <= int(self.addr_width) <= 64):
            raise ValueError(f"addr_width ({self.addr_width}) must be in [12..64]")
        if self.mem_addr_bits is not None:
            if not (12 <= int(self.mem_addr_bits) <= int(self.addr_width)):
                raise ValueError(
                    f"mem_addr_bits ({self.mem_addr_bits}) must be in [12..addr_width({self.addr_width})]"
                )
        if int(self.id_width) < 1 or int(self.id_width) > 16:
            raise ValueError(f"id_width ({self.id_width}) must be in [1..16]")
        if int(self.max_rd_outstanding) < 1:
            raise ValueError("max_rd_outstanding must be >= 1")
        if int(self.max_wr_outstanding) < 1:
            raise ValueError("max_wr_outstanding must be >= 1")
        if int(self.read_latency) < 0 or int(self.write_b_latency) < 0:
            raise ValueError("read_latency and write_b_latency must be >= 0")
        if self.oob_resp not in (AXI_RESP_SLVERR, AXI_RESP_DECERR):
            raise ValueError(f"oob_resp ({self.oob_resp}) must be SLVERR (2) or DECERR (3)")
        if self.r_ooo_mode not in ("fifo", "rr_beat", "reverse_id", "random_beat"):
            raise ValueError(
                f"r_ooo_mode ({self.r_ooo_mode!r}) must be one of "
                "('fifo', 'rr_beat', 'reverse_id', 'random_beat')"
            )
        if self.b_ooo_mode not in ("fifo", "rr", "reverse_id", "random"):
            raise ValueError(
                f"b_ooo_mode ({self.b_ooo_mode!r}) must be one of "
                "('fifo', 'rr', 'reverse_id', 'random')"
            )
        if int(self.max_cycles) < 1:
            raise ValueError("max_cycles must be >= 1")
        if self.enforce_cycle_cap and int(self.max_cycles) > DEFAULT_MAX_CYCLES:
            raise ValueError(
                f"max_cycles ({self.max_cycles}) exceeds bounded cap {DEFAULT_MAX_CYCLES}; "
                "use bounded micro-tests or xsim for larger workloads"
            )
        if self.vram_bytes is not None and int(self.vram_bytes) <= 0:
            raise ValueError("vram_bytes must be > 0 when specified")

    @property
    def bytes_per_beat(self) -> int:
        return self.data_width // 8

    @property
    def beat_shift(self) -> int:
        return self.bytes_per_beat.bit_length() - 1

    @property
    def max_id(self) -> int:
        return (1 << self.id_width) - 1

    @property
    def full_strb_mask(self) -> int:
        return (1 << self.bytes_per_beat) - 1

    @property
    def effective_vram_bytes(self) -> int:
        if self.vram_bytes is not None:
            return int(self.vram_bytes)
        if self.mem_addr_bits is not None:
            return 1 << int(self.mem_addr_bits)
        return 1 << int(self.addr_width)

    def is_oob(self, addr: int, beats: int, axsize: int) -> bool:
        """Check whether an AXI4 transaction crosses target `mem_addr_bits` or `vram_bytes`."""
        addr_i = int(addr)
        if addr_i < 0:
            return True
        shift = min(max(int(axsize), 0), self.beat_shift)
        beat_bytes = 1 << shift
        aligned_start = addr_i & ~(beat_bytes - 1)
        span = max(int(beats), 1) * beat_bytes
        end_byte = aligned_start + span - 1

        if self.mem_addr_bits is not None:
            if (addr_i >> self.mem_addr_bits) != 0 or (end_byte >> self.mem_addr_bits) != 0:
                return True
        limit = self.effective_vram_bytes
        if addr_i >= limit or end_byte >= limit:
            return True
        return False


# Burst-Quantum Fairness & Starvation Monitor ------------------------------------------------------

class BurstQuantumFairnessMonitor:
    """Tracks multi-master arbitration fairness, burst-quantum bounds, and starvation wait cycles.

    Directly reusable for `RW-1.1` 2-core (`core0`, `core1`) + PCIe `vram_dma` + `cpu_mem_bridge`
    non-starvation verification under `AXIInterconnectShared` drain-all arbitration.
    """

    def __init__(
        self,
        *,
        master_names: Sequence[str] = ("core0", "core1", "vram_dma", "cpu_mem_bridge"),
        max_wait_cycles: int = 128,
        max_burst_quantum: int | None = 16,
        per_master_max_wait: dict[str, int] | None = None,
    ):
        if max_wait_cycles < 1:
            raise ValueError("max_wait_cycles must be >= 1")
        if max_burst_quantum is not None and max_burst_quantum < 1:
            raise ValueError("max_burst_quantum must be >= 1 or None")

        self.master_names = tuple(master_names)
        self.default_max_wait = int(max_wait_cycles)
        self.max_burst_quantum = int(max_burst_quantum) if max_burst_quantum is not None else None
        self.per_master_max_wait = {k: int(v) for k, v in (per_master_max_wait or {}).items()}

        self.current_wait: dict[str, int] = {m: 0 for m in self.master_names}
        self.max_wait_observed: dict[str, int] = {m: 0 for m in self.master_names}
        self.total_wait_cycles: dict[str, int] = {m: 0 for m in self.master_names}
        self.grants: dict[str, int] = {m: 0 for m in self.master_names}
        self.max_consecutive_grants: dict[str, int] = {m: 0 for m in self.master_names}
        self.max_contended_consecutive_grants: dict[str, int] = {m: 0 for m in self.master_names}

        self._last_granted: str | None = None
        self._consecutive_grants: int = 0
        self._contended_consecutive_grants: int = 0
        self._starved_reported: set[str] = set()
        self._quantum_reported_streak: bool = False
        self.violations: list[ProtocolViolation] = []

    def _ensure_master(self, name: str) -> None:
        if name not in self.current_wait:
            self.current_wait[name] = 0
            self.max_wait_observed[name] = 0
            self.total_wait_cycles[name] = 0
            self.grants[name] = 0
            self.max_consecutive_grants[name] = 0
            self.max_contended_consecutive_grants[name] = 0

    def wait_bound_for(self, master: str) -> int:
        return self.per_master_max_wait.get(master, self.default_max_wait)

    def observe(
        self,
        cycle: int,
        requesting_masters: Iterable[str],
        granted_master: str | None = None,
    ) -> list[ProtocolViolation]:
        """Record one arbitration cycle and return any newly triggered fairness violations."""
        req_set = set(requesting_masters)
        for m in req_set:
            self._ensure_master(m)
        if granted_master is not None:
            self._ensure_master(granted_master)

        new_violations: list[ProtocolViolation] = []

        # Track per-master wait cycles and starvation detection.
        for m in list(self.current_wait.keys()):
            if m == granted_master:
                self.grants[m] += 1
                self.current_wait[m] = 0
                self._starved_reported.discard(m)
            elif m in req_set:
                self.current_wait[m] += 1
                self.total_wait_cycles[m] += 1
                if self.current_wait[m] > self.max_wait_observed[m]:
                    self.max_wait_observed[m] = self.current_wait[m]
                bound = self.wait_bound_for(m)
                if self.current_wait[m] > bound and m not in self._starved_reported:
                    self._starved_reported.add(m)
                    v = ProtocolViolation(
                        cycle=int(cycle),
                        code="FAIRNESS_STARVATION",
                        channel="ARB",
                        message=(
                            f"master {m!r} starved: waited {self.current_wait[m]} cycles "
                            f"(bound={bound}) while granted={granted_master!r}"
                        ),
                        details={
                            "master": m,
                            "wait_cycles": self.current_wait[m],
                            "bound": bound,
                            "granted_master": granted_master,
                        },
                    )
                    self.violations.append(v)
                    new_violations.append(v)
            else:
                self.current_wait[m] = 0
                self._starved_reported.discard(m)

        # Track consecutive burst-quantum grants under contention.
        if granted_master is not None:
            other_waiting = any(m != granted_master for m in req_set)
            if granted_master == self._last_granted:
                self._consecutive_grants += 1
                if other_waiting:
                    self._contended_consecutive_grants += 1
                else:
                    self._contended_consecutive_grants = 0
                    self._quantum_reported_streak = False
            else:
                self._last_granted = granted_master
                self._consecutive_grants = 1
                self._contended_consecutive_grants = 1 if other_waiting else 0
                self._quantum_reported_streak = False

            if self._consecutive_grants > self.max_consecutive_grants[granted_master]:
                self.max_consecutive_grants[granted_master] = self._consecutive_grants
            if (
                self._contended_consecutive_grants
                > self.max_contended_consecutive_grants[granted_master]
            ):
                self.max_contended_consecutive_grants[granted_master] = (
                    self._contended_consecutive_grants
                )

            if (
                self.max_burst_quantum is not None
                and self._contended_consecutive_grants > self.max_burst_quantum
                and not self._quantum_reported_streak
            ):
                self._quantum_reported_streak = True
                waiting_others = sorted(m for m in req_set if m != granted_master)
                v = ProtocolViolation(
                    cycle=int(cycle),
                    code="FAIRNESS_QUANTUM_EXCEEDED",
                    channel="ARB",
                    message=(
                        f"master {granted_master!r} held {self._contended_consecutive_grants} "
                        f"consecutive contended grants (quantum={self.max_burst_quantum}) "
                        f"while {waiting_others} waited"
                    ),
                    details={
                        "master": granted_master,
                        "contended_consecutive_grants": self._contended_consecutive_grants,
                        "max_burst_quantum": self.max_burst_quantum,
                        "waiting_masters": waiting_others,
                    },
                )
                self.violations.append(v)
                new_violations.append(v)

        return new_violations

    def summary(self) -> dict[str, Any]:
        return {
            "grants": dict(self.grants),
            "max_wait_observed": dict(self.max_wait_observed),
            "total_wait_cycles": dict(self.total_wait_cycles),
            "max_consecutive_grants": dict(self.max_consecutive_grants),
            "max_contended_consecutive_grants": dict(self.max_contended_consecutive_grants),
            "violation_count": len(self.violations),
        }

    def assert_fair(self) -> None:
        if self.violations:
            lines = "\n".join(v.format_short() for v in self.violations)
            raise AssertionError(f"Fairness violations detected:\n{lines}")


# AXI4 Protocol Compliance Monitor -----------------------------------------------------------------

@dataclass
class _MonRdTx:
    index: int
    tx_tag: int
    cycle: int
    addr: int
    len: int
    beats: int
    size: int
    burst: int
    id: int
    is_oob: bool
    beats_received: int = 0


@dataclass
class _MonWrTx:
    index: int
    tx_tag: int
    cycle: int
    addr: int
    len: int
    beats: int
    size: int
    burst: int
    id: int
    is_oob: bool
    beats_received: int = 0
    w_completed: bool = False


class AXI4ProtocolMonitor:
    """Cycle-accurate AXI4 / MIG compliance monitor (active or passive trace mode).

    Checks Plan §1.4 invariants:
    - `INCR` burst only (`burst == 1`), `AxLEN <= 255` (`<= 256` beats), 4 KiB boundary
      non-crossing, beat/narrow alignment, address-width & ID-width bounds.
    - `VALID` & payload stability across all 5 channels (`AR`, `R`, `AW`, `W`, `B`).
    - Exact `WLAST` / `RLAST` beat count matching `AxLEN + 1` with independent `AW`/`W`.
    - Same-ID strict in-order `R` and `B` completion (detects out-of-order and illegal
      same-ID beat interleaving via explicit `tx_tag` and/or reference memory verification).
    - Out-of-range (`addr >= vram_bytes` or upper bits above `mem_addr_bits`) `RESP_DECERR`
      verification for reads (`ARLEN + 1` beats + `RLAST`) and writes (all `W` drained + `B`).
    - Outstanding transaction accounting, drain check (`in_flight == 0`), and `abort` /
      `soft_reset` zero-strobe (`WSTRB == 0`) & no-new-command enforcement.
    """

    def __init__(
        self,
        config: AXI4ResponderConfig,
        *,
        ref_mem: SparseByteMemory | None = None,
    ):
        self.config = config
        self.ref_mem = ref_mem

        self.violations: list[ProtocolViolation] = []
        self.cycles_observed: int = 0

        self._next_rd_index: int = 0
        self._next_wr_index: int = 0
        self._rd_by_id: dict[int, list[_MonRdTx]] = {}
        self._wr_by_id: dict[int, list[_MonWrTx]] = {}
        self._aw_awaiting_w: list[_MonWrTx] = []
        self._w_unmatched: list[tuple[int, int, int, int]] = []  # (data, strb, last, cycle)

        self._stalled: dict[str, tuple[Any, ...] | None] = {
            "AR": None,
            "R": None,
            "AW": None,
            "W": None,
            "B": None,
        }
        self._abort_active: bool = False
        self._abort_exempt_stalled_w: bool = False

        self.rd_completed: int = 0
        self.wr_completed: int = 0
        self.max_rd_outstanding_observed: int = 0
        self.max_wr_outstanding_observed: int = 0

    @property
    def rd_outstanding(self) -> int:
        return sum(len(q) for q in self._rd_by_id.values())

    @property
    def wr_outstanding(self) -> int:
        return sum(len(q) for q in self._wr_by_id.values())

    @property
    def in_flight(self) -> int:
        return self.rd_outstanding + self.wr_outstanding + len(self._w_unmatched)

    def _record(
        self,
        cycle: int,
        code: str,
        channel: str,
        message: str,
        **details: Any,
    ) -> ProtocolViolation:
        v = ProtocolViolation(
            cycle=int(cycle),
            code=code,
            channel=channel,
            message=message,
            details=details,
        )
        self.violations.append(v)
        return v

    def enter_abort(self, cycle: int | None = None) -> None:
        """Mark entry into abort / soft_reset drain phase.

        If `WVALID && !WREADY` was already stalled before abort asserted, that single
        already-presented beat is exempt from the `WSTRB == 0` rule so the master can
        preserve AXI4 `VALID`/payload stability; every newly presented `W` beat during
        abort must have `WSTRB == 0`.
        """
        if not self._abort_active:
            self._abort_active = True
            self._abort_exempt_stalled_w = self._stalled["W"] is not None

    def exit_abort(self, cycle: int | None = None) -> list[ProtocolViolation]:
        """Exit abort / soft_reset drain phase and verify all in-flight transactions drained."""
        new_v: list[ProtocolViolation] = []
        if self._abort_active:
            self._abort_active = False
            self._abort_exempt_stalled_w = False
            new_v.extend(self.check_drained(cycle=cycle))
        return new_v

    def check_drained(self, cycle: int | None = None) -> list[ProtocolViolation]:
        """Assert `in_flight == 0`; records `INFLIGHT_NOT_DRAINED` violation if non-zero."""
        c = self.cycles_observed if cycle is None else int(cycle)
        if self.in_flight > 0:
            v = self._record(
                c,
                "INFLIGHT_NOT_DRAINED",
                "CTRL",
                (
                    f"transactions remain in flight: rd={self.rd_outstanding}, "
                    f"wr={self.wr_outstanding}, unmatched_w={len(self._w_unmatched)}"
                ),
                rd_outstanding=self.rd_outstanding,
                wr_outstanding=self.wr_outstanding,
                unmatched_w=len(self._w_unmatched),
            )
            return [v]
        return []

    def _check_valid_stability(
        self,
        cycle: int,
        channel: str,
        valid: int,
        ready: int,
        payload: tuple[Any, ...],
    ) -> None:
        prev = self._stalled[channel]
        if prev is not None:
            if not valid:
                self._record(
                    cycle,
                    "VALID_DROPPED_BEFORE_READY",
                    channel,
                    f"{channel}VALID dropped before {channel}READY handshake",
                    previous_payload=prev,
                )
            elif payload != prev:
                self._record(
                    cycle,
                    "PAYLOAD_CHANGED_WHILE_STALLED",
                    channel,
                    f"{channel} payload changed while {channel}VALID=1 and {channel}READY=0",
                    previous_payload=prev,
                    current_payload=payload,
                )

        if valid and ready:
            self._stalled[channel] = None
        elif valid and not ready:
            self._stalled[channel] = payload
        else:
            self._stalled[channel] = None

    def _check_ax_fields(
        self,
        cycle: int,
        channel: str,
        addr: int,
        axlen: int,
        axsize: int,
        burst: int,
        axid: int,
    ) -> None:
        cfg = self.config
        if burst != AXI_BURST_INCR:
            self._record(
                cycle,
                "BURST_TYPE_NOT_INCR",
                channel,
                f"{channel}BURST={burst} is not INCR (1)",
                burst=burst,
                addr=addr,
            )
        if axlen < 0 or axlen > 255:
            self._record(
                cycle,
                "AXLEN_EXCEEDS_255",
                channel,
                f"{channel}LEN={axlen} violates AXI4 limit [0..255] (<= 256 beats)",
                len=axlen,
                addr=addr,
            )
        if axsize < 0 or axsize > cfg.beat_shift:
            self._record(
                cycle,
                "AXSIZE_EXCEEDS_BUS_WIDTH",
                channel,
                f"{channel}SIZE={axsize} exceeds bus beat shift {cfg.beat_shift} ({cfg.bytes_per_beat}B)",
                size=axsize,
                beat_shift=cfg.beat_shift,
            )
        elif (not cfg.allow_narrow_bursts) and (axsize != cfg.beat_shift):
            self._record(
                cycle,
                "NARROW_BURST_DISALLOWED",
                channel,
                f"{channel}SIZE={axsize} narrow burst disallowed (expected {cfg.beat_shift})",
                size=axsize,
                beat_shift=cfg.beat_shift,
            )

        if axid < 0 or axid > cfg.max_id:
            self._record(
                cycle,
                "ID_OUT_OF_RANGE",
                channel,
                f"{channel}ID={axid} exceeds id_width={cfg.id_width} (max {cfg.max_id})",
                id=axid,
                id_width=cfg.id_width,
            )

        if addr < 0 or addr >= (1 << cfg.addr_width):
            self._record(
                cycle,
                "ADDR_EXCEEDS_BUS_WIDTH",
                channel,
                f"{channel}ADDR=0x{addr:x} exceeds {cfg.addr_width}-bit AXI address width",
                addr=addr,
                addr_width=cfg.addr_width,
            )

        # Beat alignment & 4 KiB boundary non-crossing check.
        eff_shift = min(max(axsize, 0), cfg.beat_shift)
        beat_bytes = 1 << eff_shift
        align_bytes = cfg.bytes_per_beat if cfg.require_full_beat_alignment else beat_bytes
        if (addr % align_bytes) != 0:
            self._record(
                cycle,
                "UNALIGNED_ADDR",
                channel,
                f"{channel}ADDR=0x{addr:x} not aligned to {align_bytes} bytes (size={axsize})",
                addr=addr,
                align_bytes=align_bytes,
                size=axsize,
            )

        beats = max(axlen + 1, 1)
        aligned_start = addr & ~(beat_bytes - 1)
        end_byte = aligned_start + beats * beat_bytes - 1
        if (addr >> 12) != (end_byte >> 12):
            self._record(
                cycle,
                "FOUR_KIB_BOUNDARY_CROSS",
                channel,
                (
                    f"{channel} burst addr=0x{addr:x} beats={beats} size={axsize} "
                    f"(end=0x{end_byte:x}) crosses 4 KiB boundary"
                ),
                addr=addr,
                end_byte=end_byte,
                beats=beats,
                size=axsize,
            )

    def _expected_beat_addr(self, tx: _MonRdTx | _MonWrTx, beat_idx: int) -> int:
        eff_shift = min(max(tx.size, 0), self.config.beat_shift)
        beat_bytes = 1 << eff_shift
        aligned_start = tx.addr & ~(beat_bytes - 1)
        return aligned_start + beat_idx * beat_bytes

    def _pair_aw_and_w(self, cycle: int) -> None:
        cfg = self.config
        while self._aw_awaiting_w and self._w_unmatched:
            aw = self._aw_awaiting_w[0]
            data, strb, last, w_cycle = self._w_unmatched.pop(0)
            beat_idx = aw.beats_received
            expected_last = beat_idx == (aw.beats - 1)

            if last and not expected_last:
                self._record(
                    w_cycle,
                    "WLAST_PREMATURE",
                    "W",
                    f"WLAST asserted early on AW#{aw.index} beat {beat_idx + 1}/{aw.beats}",
                    aw_index=aw.index,
                    beat_idx=beat_idx,
                    expected_beats=aw.beats,
                )
            elif (not last) and expected_last:
                self._record(
                    w_cycle,
                    "WLAST_MISSING",
                    "W",
                    f"WLAST missing on final beat {beat_idx + 1}/{aw.beats} of AW#{aw.index}",
                    aw_index=aw.index,
                    beat_idx=beat_idx,
                    expected_beats=aw.beats,
                )

            if self.ref_mem is not None and not aw.is_oob:
                beat_addr = self._expected_beat_addr(aw, beat_idx)
                self.ref_mem.write_word(beat_addr, data, strb, cfg.bytes_per_beat)

            aw.beats_received += 1
            if expected_last or last:
                aw.w_completed = True
                self._aw_awaiting_w.pop(0)

    def observe_cycle(self, sig: AXICycleSignals) -> list[ProtocolViolation]:
        """Observe one clock cycle of all 5 AXI4 channels and return new violations."""
        cycle = self.cycles_observed if sig.cycle is None else int(sig.cycle)
        start_v = len(self.violations)
        cfg = self.config

        if cfg.enforce_cycle_cap and self.cycles_observed >= cfg.max_cycles:
            self._record(
                cycle,
                "CYCLE_CAP_EXCEEDED",
                "SIM",
                f"observed cycles ({self.cycles_observed + 1}) exceeded max_cycles={cfg.max_cycles}",
                max_cycles=cfg.max_cycles,
            )
            return self.violations[start_v:]

        # Track abort entry / exit transitions from cycle signals.
        if sig.abort and not self._abort_active:
            self.enter_abort(cycle)
        elif (not sig.abort) and self._abort_active:
            self.exit_abort(cycle)

        # 1. Check VALID & payload stability on all 5 channels.
        ar, r, aw, w, b = sig.ar, sig.r, sig.aw, sig.w, sig.b
        self._check_valid_stability(
            cycle, "AR", ar.valid, ar.ready, (ar.addr, ar.len, ar.size, ar.burst, ar.id)
        )
        self._check_valid_stability(
            cycle, "R", r.valid, r.ready, (r.data, r.resp, r.last, r.id)
        )
        self._check_valid_stability(
            cycle, "AW", aw.valid, aw.ready, (aw.addr, aw.len, aw.size, aw.burst, aw.id)
        )
        self._check_valid_stability(
            cycle, "W", w.valid, w.ready, (w.data, w.strb, w.last)
        )
        self._check_valid_stability(
            cycle, "B", b.valid, b.ready, (b.resp, b.id)
        )

        # 2. Process R response beat handshake (before AR accept so same-cycle retirement works).
        if r.valid and r.ready:
            q = self._rd_by_id.get(r.id)
            if not q:
                self._record(
                    cycle,
                    "R_UNEXPECTED_RESPONSE",
                    "R",
                    f"R beat with RID={r.id} received with no matching outstanding AR",
                    id=r.id,
                    resp=r.resp,
                    last=r.last,
                )
            else:
                head = q[0]
                beat_idx = head.beats_received

                # Same-ID strict in-order & illegal beat-interleave detection.
                order_violated = False
                if r.tx_tag is not None and int(r.tx_tag) != head.tx_tag:
                    order_violated = True
                    if beat_idx > 0:
                        self._record(
                            cycle,
                            "SAME_ID_ILLEGAL_BEAT_INTERLEAVE",
                            "R",
                            (
                                f"illegal same-ID={r.id} R beat interleave: expected tx_tag="
                                f"{head.tx_tag} beat {beat_idx}/{head.beats}, got tx_tag={r.tx_tag}"
                            ),
                            id=r.id,
                            expected_tx_tag=head.tx_tag,
                            got_tx_tag=r.tx_tag,
                            beat_idx=beat_idx,
                        )
                    else:
                        self._record(
                            cycle,
                            "SAME_ID_OUT_OF_ORDER_R",
                            "R",
                            (
                                f"same-ID={r.id} out-of-order R: expected head tx_tag="
                                f"{head.tx_tag}, got tx_tag={r.tx_tag}"
                            ),
                            id=r.id,
                            expected_tx_tag=head.tx_tag,
                            got_tx_tag=r.tx_tag,
                        )
                elif (
                    self.ref_mem is not None
                    and (not head.is_oob)
                    and r.resp == AXI_RESP_OKAY
                ):
                    expected_word = self.ref_mem.read_word(
                        self._expected_beat_addr(head, beat_idx), cfg.bytes_per_beat
                    )
                    if r.data != expected_word:
                        matched_later = None
                        for later in q[1:]:
                            if not later.is_oob:
                                later_word = self.ref_mem.read_word(
                                    self._expected_beat_addr(later, later.beats_received),
                                    cfg.bytes_per_beat,
                                )
                                if r.data == later_word:
                                    matched_later = later
                                    break
                        if matched_later is not None:
                            order_violated = True
                            code = (
                                "SAME_ID_ILLEGAL_BEAT_INTERLEAVE"
                                if beat_idx > 0
                                else "SAME_ID_OUT_OF_ORDER_R"
                            )
                            self._record(
                                cycle,
                                code,
                                "R",
                                (
                                    f"same-ID={r.id} R data matched queued AR#{matched_later.index} "
                                    f"instead of head AR#{head.index} beat {beat_idx}"
                                ),
                                id=r.id,
                                head_index=head.index,
                                matched_index=matched_later.index,
                                beat_idx=beat_idx,
                            )
                        else:
                            self._record(
                                cycle,
                                "R_DATA_MISMATCH",
                                "R",
                                (
                                    f"AR#{head.index} beat {beat_idx}: expected 0x{expected_word:x}, "
                                    f"got 0x{r.data:x}"
                                ),
                                ar_index=head.index,
                                beat_idx=beat_idx,
                            )

                # OOB response code check.
                if cfg.enforce_oob_resp_check and head.is_oob and r.resp != cfg.oob_resp:
                    self._record(
                        cycle,
                        "OOB_READ_RESP_MISMATCH",
                        "R",
                        (
                            f"OOB AR#{head.index} beat {beat_idx} returned RRESP={r.resp}, "
                            f"expected {cfg.oob_resp} (DECERR)"
                        ),
                        ar_index=head.index,
                        beat_idx=beat_idx,
                        got_resp=r.resp,
                        expected_resp=cfg.oob_resp,
                    )

                # RLAST framing check (skip if beat belonged to another misordered tx).
                if not order_violated:
                    expected_last = beat_idx == (head.beats - 1)
                    if r.last and not expected_last:
                        self._record(
                            cycle,
                            "RLAST_PREMATURE",
                            "R",
                            f"RLAST asserted early on AR#{head.index} beat {beat_idx + 1}/{head.beats}",
                            ar_index=head.index,
                            beat_idx=beat_idx,
                            expected_beats=head.beats,
                        )
                    elif (not r.last) and expected_last:
                        self._record(
                            cycle,
                            "RLAST_MISSING",
                            "R",
                            f"RLAST missing on final beat {beat_idx + 1}/{head.beats} of AR#{head.index}",
                            ar_index=head.index,
                            beat_idx=beat_idx,
                            expected_beats=head.beats,
                        )

                    head.beats_received += 1
                    if expected_last or r.last:
                        q.pop(0)
                        if not q:
                            self._rd_by_id.pop(r.id, None)
                        self.rd_completed += 1

        # 3. Process B response handshake.
        if b.valid and b.ready:
            q = self._wr_by_id.get(b.id)
            if not q:
                self._record(
                    cycle,
                    "B_UNEXPECTED_RESPONSE",
                    "B",
                    f"B response with BID={b.id} received with no matching outstanding AW",
                    id=b.id,
                    resp=b.resp,
                )
            else:
                head = q[0]
                if not head.w_completed:
                    self._record(
                        cycle,
                        "B_BEFORE_WLAST",
                        "B",
                        f"B response for AW#{head.index} (ID={b.id}) arrived before WLAST completed",
                        aw_index=head.index,
                        id=b.id,
                    )
                if b.tx_tag is not None and int(b.tx_tag) != head.tx_tag:
                    self._record(
                        cycle,
                        "SAME_ID_OUT_OF_ORDER_B",
                        "B",
                        (
                            f"same-ID={b.id} out-of-order B: expected head tx_tag="
                            f"{head.tx_tag}, got tx_tag={b.tx_tag}"
                        ),
                        id=b.id,
                        expected_tx_tag=head.tx_tag,
                        got_tx_tag=b.tx_tag,
                    )
                if cfg.enforce_oob_resp_check and head.is_oob and b.resp != cfg.oob_resp:
                    self._record(
                        cycle,
                        "OOB_WRITE_RESP_MISMATCH",
                        "B",
                        (
                            f"OOB AW#{head.index} returned BRESP={b.resp}, "
                            f"expected {cfg.oob_resp} (DECERR)"
                        ),
                        aw_index=head.index,
                        got_resp=b.resp,
                        expected_resp=cfg.oob_resp,
                    )
                q.pop(0)
                if not q:
                    self._wr_by_id.pop(b.id, None)
                self.wr_completed += 1

        # 4. Process W beat handshake (independent of AW arrival order).
        if w.valid and w.ready:
            if self._abort_active:
                if self._abort_exempt_stalled_w:
                    self._abort_exempt_stalled_w = False
                elif w.strb != 0:
                    self._record(
                        cycle,
                        "ABORT_NONZERO_WSTRB",
                        "W",
                        f"non-zero WSTRB=0x{w.strb:x} accepted during abort/soft_reset drain",
                        strb=w.strb,
                    )
            if (not cfg.allow_w_before_aw) and (not self._aw_awaiting_w):
                self._record(
                    cycle,
                    "W_BEFORE_AW_DISALLOWED",
                    "W",
                    "W beat accepted with no pending AW while allow_w_before_aw=False",
                )
            self._w_unmatched.append((w.data, w.strb, w.last, cycle))

        # 5. Process AR command handshake.
        if ar.valid and ar.ready:
            if self._abort_active:
                self._record(
                    cycle,
                    "ABORT_NEW_CMD_ISSUED",
                    "AR",
                    f"new AR (addr=0x{ar.addr:x}) accepted while abort/soft_reset is active",
                    addr=ar.addr,
                )
            self._check_ax_fields(cycle, "AR", ar.addr, ar.len, ar.size, ar.burst, ar.id)
            beats = max(ar.len + 1, 1)
            idx = self._next_rd_index
            self._next_rd_index += 1
            tx = _MonRdTx(
                index=idx,
                tx_tag=idx,
                cycle=cycle,
                addr=ar.addr,
                len=ar.len,
                beats=beats,
                size=ar.size,
                burst=ar.burst,
                id=ar.id,
                is_oob=cfg.is_oob(ar.addr, beats, ar.size),
            )
            self._rd_by_id.setdefault(ar.id, []).append(tx)
            rd_now = self.rd_outstanding
            if rd_now > self.max_rd_outstanding_observed:
                self.max_rd_outstanding_observed = rd_now
            if cfg.enforce_outstanding_limit and rd_now > cfg.max_rd_outstanding:
                self._record(
                    cycle,
                    "OUTSTANDING_LIMIT_EXCEEDED",
                    "AR",
                    f"read outstanding={rd_now} exceeded max_rd_outstanding={cfg.max_rd_outstanding}",
                    rd_outstanding=rd_now,
                    limit=cfg.max_rd_outstanding,
                )

        # 6. Process AW command handshake.
        if aw.valid and aw.ready:
            if self._abort_active:
                self._record(
                    cycle,
                    "ABORT_NEW_CMD_ISSUED",
                    "AW",
                    f"new AW (addr=0x{aw.addr:x}) accepted while abort/soft_reset is active",
                    addr=aw.addr,
                )
            self._check_ax_fields(cycle, "AW", aw.addr, aw.len, aw.size, aw.burst, aw.id)
            beats = max(aw.len + 1, 1)
            idx = self._next_wr_index
            self._next_wr_index += 1
            tx = _MonWrTx(
                index=idx,
                tx_tag=idx,
                cycle=cycle,
                addr=aw.addr,
                len=aw.len,
                beats=beats,
                size=aw.size,
                burst=aw.burst,
                id=aw.id,
                is_oob=cfg.is_oob(aw.addr, beats, aw.size),
            )
            self._wr_by_id.setdefault(aw.id, []).append(tx)
            self._aw_awaiting_w.append(tx)
            wr_now = self.wr_outstanding
            if wr_now > self.max_wr_outstanding_observed:
                self.max_wr_outstanding_observed = wr_now
            if cfg.enforce_outstanding_limit and wr_now > cfg.max_wr_outstanding:
                self._record(
                    cycle,
                    "OUTSTANDING_LIMIT_EXCEEDED",
                    "AW",
                    f"write outstanding={wr_now} exceeded max_wr_outstanding={cfg.max_wr_outstanding}",
                    wr_outstanding=wr_now,
                    limit=cfg.max_wr_outstanding,
                )

        # 7. Pair pending W beats with awaiting AW descriptors.
        self._pair_aw_and_w(cycle)

        self.cycles_observed += 1
        return self.violations[start_v:]

    def verify_trace(
        self,
        trace_cycles: Iterable[AXICycleSignals | dict[str, Any]],
        *,
        check_drained: bool = True,
    ) -> list[ProtocolViolation]:
        """Replay a sequence of cycle snapshots (Python or parsed SV trace) through the monitor."""
        for item in trace_cycles:
            sig = item if isinstance(item, AXICycleSignals) else _cycle_signals_from_dict(item)
            self.observe_cycle(sig)
        if check_drained:
            self.check_drained()
        return list(self.violations)

    def assert_clean(self, *, check_drained: bool = False) -> None:
        if check_drained:
            self.check_drained()
        if self.violations:
            lines = "\n".join(v.format_short() for v in self.violations)
            raise AssertionError(f"AXI4 protocol violations detected:\n{lines}")


# Multi-Outstanding AXI4 / MIG Responder -----------------------------------------------------------

class AXI4MIGResponder:
    """Cycle-accurate multi-outstanding AXI4 / MIG responder with integrated protocol monitor.

    Models a registered AXI4 slave (zero combinational `VALID <-> READY` loops):
    - Configurable read/write outstanding depth (1/4/8+), data width (32/64/128/256),
      address width (31/32/48..64), `id_width` (default 1), and target memory bounds
      (`mem_addr_bits` + `vram_bytes`).
    - Strictly in-order same-ID `R` and `B` responses (no illegal beat interleaving).
    - Independent `AW`/`W` channels (`W` may precede, coincide with, or follow `AW`).
    - Out-of-range reads return `ARLEN + 1` beats with `RRESP=DECERR` (`3`) + `RLAST=1` on
      the final beat without accessing backing memory; out-of-range writes drain all
      `AWLEN + 1` `W` beats without modifying memory and emit one `B` with `BRESP=DECERR`.
    - Configurable per-channel backpressure schedules, dynamic hold gates, and error injection.
    """

    def __init__(
        self,
        config: AXI4ResponderConfig | None = None,
        *,
        mem: SparseByteMemory | bytearray | None = None,
        fairness: BurstQuantumFairnessMonitor | None = None,
        monitor_ref_mem: bool = False,
        hold_ar: bool = False,
        hold_aw: bool = False,
        hold_w: bool = False,
        hold_r: bool = False,
        hold_b: bool = False,
    ):
        self.config = config if config is not None else AXI4ResponderConfig()
        self._bp = self.config.backpressure.clone()
        if isinstance(mem, SparseByteMemory):
            self.mem = mem
        else:
            self.mem = SparseByteMemory(mem)
        self.monitor = AXI4ProtocolMonitor(
            self.config,
            ref_mem=self.mem.clone() if monitor_ref_mem else None,
        )
        self.fairness = fairness

        # Dynamic testbench hold controls (never drop an already-asserted RVALID/BVALID).
        self.hold_ar: bool = bool(hold_ar)
        self.hold_aw: bool = bool(hold_aw)
        self.hold_w: bool = bool(hold_w)
        self.hold_r: bool = bool(hold_r)
        self.hold_b: bool = bool(hold_b)

        self.cycles: int = 0
        self._next_ar_idx: int = 0
        self._next_aw_idx: int = 0
        self._ar_inflight: list[dict[str, Any]] = []
        self._aw_awaiting_w: list[dict[str, Any]] = []
        self._wr_inflight: list[dict[str, Any]] = []
        self._w_unmatched: list[tuple[int, int, int, int]] = []
        self._b_pending: list[dict[str, Any]] = []
        self._r_out: RSignals | None = None
        self._r_out_tx: dict[str, Any] | None = None
        self._b_out: BSignals | None = None
        self._b_out_tx: dict[str, Any] | None = None
        self._last_r_id: int = -1
        self._last_b_id: int = -1
        self._r_ooo_rng = random.Random(int(self.config.ooo_seed) + 101)
        self._b_ooo_rng = random.Random(int(self.config.ooo_seed) + 202)
        self._max_w_buffer_beats: int = max(self.config.max_wr_outstanding * 256, 256)

        # Transaction & observability logs.
        self.ar_log: list[dict[str, Any]] = []
        self.in_range_ar_log: list[dict[str, Any]] = []
        self.oob_ar_log: list[dict[str, Any]] = []
        self.aw_log: list[dict[str, Any]] = []
        self.in_range_aw_log: list[dict[str, Any]] = []
        self.oob_aw_log: list[dict[str, Any]] = []
        self.w_log: list[dict[str, Any]] = []
        self.r_log: list[dict[str, Any]] = []
        self.b_log: list[dict[str, Any]] = []
        self.max_rd_outstanding_observed: int = 0
        self.max_wr_outstanding_observed: int = 0

        self._outputs = self._compute_next_outputs()

    @property
    def rd_outstanding(self) -> int:
        return len(self._ar_inflight)

    @property
    def wr_outstanding(self) -> int:
        return len(self._wr_inflight)

    @property
    def in_flight(self) -> int:
        return len(self._ar_inflight) + len(self._wr_inflight) + len(self._w_unmatched)

    @property
    def violations(self) -> list[ProtocolViolation]:
        return self.monitor.violations

    def peek_outputs(self) -> SlaveOutputs:
        """Return registered slave outputs driven during the current clock cycle."""
        return self._outputs

    def _resolve_r_resp(self, tx: dict[str, Any], beat_idx: int) -> int:
        if tx["is_oob"]:
            return self.config.oob_resp
        for rule in self.config.r_error_rules:
            if rule.matches(tx, beat_idx=beat_idx):
                return rule.resp
        if self.config.r_resp_injector is not None:
            injected = self.config.r_resp_injector(tx, beat_idx)
            if injected is not None:
                return int(injected)
        return AXI_RESP_OKAY

    def _resolve_b_resp(self, tx: dict[str, Any]) -> int:
        if tx["is_oob"]:
            return self.config.oob_resp
        for rule in self.config.b_error_rules:
            if rule.matches(tx):
                return rule.resp
        if self.config.b_resp_injector is not None:
            injected = self.config.b_resp_injector(tx)
            if injected is not None:
                return int(injected)
        return AXI_RESP_OKAY

    def _beat_addr(self, tx: dict[str, Any], beat_idx: int) -> int:
        shift = min(max(int(tx["size"]), 0), self.config.beat_shift)
        beat_bytes = 1 << shift
        aligned_start = int(tx["addr"]) & ~(beat_bytes - 1)
        return aligned_start + beat_idx * beat_bytes

    def _select_ready_r_tx(self) -> dict[str, Any] | None:
        mode = self.config.r_ooo_mode
        if mode == "fifo":
            tx = self._ar_inflight[0]
            return tx if self.cycles >= tx["release_cycle"] else None

        # Only the oldest (head) transaction for each distinct AXI ID is eligible,
        # strictly guaranteeing AXI4 same-ID in-order R completion.
        seen_ids: set[int] = set()
        ready: list[dict[str, Any]] = []
        for tx in self._ar_inflight:
            tid = int(tx["id"])
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            if self.cycles >= tx["release_cycle"]:
                ready.append(tx)
        if not ready:
            return None
        if mode == "rr_beat":
            ready.sort(key=lambda t: int(t["id"]))
            for tx in ready:
                if int(tx["id"]) > self._last_r_id:
                    return tx
            return ready[0]
        if mode == "reverse_id":
            return max(ready, key=lambda t: int(t["id"]))
        return self._r_ooo_rng.choice(ready)

    def _select_ready_b_tx(self) -> tuple[int, dict[str, Any]] | None:
        mode = self.config.b_ooo_mode
        if mode == "fifo":
            btx = self._b_pending[0]
            return (0, btx) if self.cycles >= btx["release_cycle"] else None

        # Only the oldest pending B for each distinct AXI ID is eligible, and only
        # when it matches the oldest in-flight write for that ID.
        wr_head_by_id: dict[int, int] = {}
        for aw in self._wr_inflight:
            tid = int(aw["id"])
            if tid not in wr_head_by_id:
                wr_head_by_id[tid] = int(aw["index"])
        seen_ids: set[int] = set()
        ready: list[tuple[int, dict[str, Any]]] = []
        for pos, btx in enumerate(self._b_pending):
            tid = int(btx["id"])
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            if wr_head_by_id.get(tid) == int(btx["index"]) and self.cycles >= btx["release_cycle"]:
                ready.append((pos, btx))
        if not ready:
            return None
        if mode == "rr":
            ready.sort(key=lambda item: int(item[1]["id"]))
            for item in ready:
                if int(item[1]["id"]) > self._last_b_id:
                    return item
            return ready[0]
        if mode == "reverse_id":
            return max(ready, key=lambda item: int(item[1]["id"]))
        return self._b_ooo_rng.choice(ready)

    def _compute_next_outputs(self) -> SlaveOutputs:
        cfg = self.config

        # R channel: preserve already-valid beat until accepted (AXI4 RVALID stability).
        if self._r_out is None:
            if (not self.hold_r) and self._ar_inflight:
                tx = self._select_ready_r_tx()
                if tx is not None and self._bp.r.next_allow(self.cycles):
                    beat_idx = tx["beat_idx"]
                    if tx["is_oob"]:
                        data = 0
                    else:
                        data = self.mem.read_word(
                            self._beat_addr(tx, beat_idx), cfg.bytes_per_beat
                        )
                    resp = self._resolve_r_resp(tx, beat_idx)
                    last = 1 if (beat_idx == tx["beats"] - 1) else 0
                    self._r_out = RSignals(
                        valid=1,
                        ready=0,
                        data=data,
                        resp=resp,
                        last=last,
                        id=tx["id"],
                        tx_tag=tx["index"],
                    )
                    self._r_out_tx = tx
                    self._last_r_id = int(tx["id"])

        # B channel: preserve already-valid response until accepted (AXI4 BVALID stability).
        if self._b_out is None:
            if (not self.hold_b) and self._b_pending:
                sel = self._select_ready_b_tx()
                if sel is not None and self._bp.b.next_allow(self.cycles):
                    b_pos, btx = sel
                    self._b_pending.pop(b_pos)
                    self._b_out = BSignals(
                        valid=1,
                        ready=0,
                        resp=btx["resp"],
                        id=btx["id"],
                        tx_tag=btx["index"],
                    )
                    self._b_out_tx = btx
                    self._last_b_id = int(btx["id"])

        ar_ready = int(
            (not self.hold_ar)
            and (len(self._ar_inflight) < cfg.max_rd_outstanding)
            and self._bp.ar.next_allow(self.cycles)
        )
        aw_ready = int(
            (not self.hold_aw)
            and (len(self._wr_inflight) < cfg.max_wr_outstanding)
            and self._bp.aw.next_allow(self.cycles)
        )
        w_can_accept = cfg.allow_w_before_aw or (len(self._aw_awaiting_w) > 0)
        w_ready = int(
            (not self.hold_w)
            and w_can_accept
            and (len(self._w_unmatched) < self._max_w_buffer_beats)
            and self._bp.w.next_allow(self.cycles)
        )

        return SlaveOutputs(
            ar_ready=ar_ready,
            aw_ready=aw_ready,
            w_ready=w_ready,
            r=self._r_out if self._r_out is not None else RSignals(),
            b=self._b_out if self._b_out is not None else BSignals(),
        )

    def _drain_w_into_aw(self, cycle: int) -> None:
        cfg = self.config
        while self._aw_awaiting_w and self._w_unmatched:
            aw = self._aw_awaiting_w[0]
            data, strb, last, _w_cycle = self._w_unmatched.pop(0)
            beat_idx = aw["beat_idx"]
            beat_addr = self._beat_addr(aw, beat_idx)
            if not aw["is_oob"]:
                self.mem.write_word(beat_addr, data, strb, cfg.bytes_per_beat)
            aw["beats_captured"].append((beat_addr, data, strb, last))
            aw["beat_idx"] += 1
            if beat_idx == (aw["beats"] - 1) or last:
                self._aw_awaiting_w.pop(0)
                b_lat = (
                    cfg.write_b_latency
                    if cfg.write_b_latency_fn is None
                    else max(0, int(cfg.write_b_latency_fn(aw)))
                )
                self._b_pending.append({
                    "index": aw["index"],
                    "id": aw["id"],
                    "resp": self._resolve_b_resp(aw),
                    "release_cycle": cycle + b_lat,
                    "is_oob": aw["is_oob"],
                })

    def step(
        self,
        *,
        ar: ARSignals | None = None,
        aw: AWSignals | None = None,
        w: WSignals | None = None,
        r_ready: int = 1,
        b_ready: int = 1,
        abort: bool = False,
    ) -> SlaveOutputs:
        """Advance the responder by one clock cycle and return the next cycle's slave outputs."""
        cfg = self.config
        if cfg.enforce_cycle_cap and self.cycles >= cfg.max_cycles:
            raise CycleCapExceededError(
                f"AXI4MIGResponder reached bounded cycle cap ({cfg.max_cycles} cycles)"
            )

        out = self._outputs
        ar_in = ar if ar is not None else ARSignals()
        aw_in = aw if aw is not None else AWSignals()
        w_in = w if w is not None else WSignals()

        sig = AXICycleSignals(
            ar=ARSignals(
                valid=int(ar_in.valid),
                ready=out.ar_ready,
                addr=int(ar_in.addr),
                len=int(ar_in.len),
                size=int(ar_in.size),
                burst=int(ar_in.burst),
                id=int(ar_in.id),
            ),
            r=RSignals(
                valid=out.r.valid,
                ready=int(r_ready),
                data=out.r.data,
                resp=out.r.resp,
                last=out.r.last,
                id=out.r.id,
                tx_tag=out.r.tx_tag,
            ),
            aw=AWSignals(
                valid=int(aw_in.valid),
                ready=out.aw_ready,
                addr=int(aw_in.addr),
                len=int(aw_in.len),
                size=int(aw_in.size),
                burst=int(aw_in.burst),
                id=int(aw_in.id),
            ),
            w=WSignals(
                valid=int(w_in.valid),
                ready=out.w_ready,
                data=int(w_in.data),
                strb=int(w_in.strb),
                last=int(w_in.last),
            ),
            b=BSignals(
                valid=out.b.valid,
                ready=int(b_ready),
                resp=out.b.resp,
                id=out.b.id,
                tx_tag=out.b.tx_tag,
            ),
            abort=bool(abort),
            cycle=self.cycles,
        )

        # Observe cycle in compliance monitor.
        self.monitor.observe_cycle(sig)

        cycle = self.cycles

        # 1. R beat handshake.
        if sig.r.valid and sig.r.ready:
            assert self._r_out_tx is not None
            tx = self._r_out_tx
            self.r_log.append({
                "cycle": cycle,
                "tx": tx["index"],
                "beat": tx["beat_idx"],
                "addr": self._beat_addr(tx, tx["beat_idx"]),
                "data": sig.r.data,
                "resp": sig.r.resp,
                "last": sig.r.last,
                "id": sig.r.id,
                "is_oob": tx["is_oob"],
            })
            tx["beat_idx"] += 1
            if sig.r.last:
                done_pos = next(
                    i for i, cand in enumerate(self._ar_inflight) if cand["index"] == tx["index"]
                )
                self._ar_inflight.pop(done_pos)
            self._r_out = None
            self._r_out_tx = None

        # 2. B response handshake.
        if sig.b.valid and sig.b.ready:
            assert self._b_out_tx is not None
            btx = self._b_out_tx
            done_pos = next(
                i for i, aw in enumerate(self._wr_inflight) if aw["index"] == btx["index"]
            )
            done_aw = self._wr_inflight.pop(done_pos)
            self.b_log.append({
                "cycle": cycle,
                "tx": done_aw["index"],
                "resp": sig.b.resp,
                "id": sig.b.id,
                "is_oob": done_aw["is_oob"],
            })
            self._b_out = None
            self._b_out_tx = None

        # 3. W beat handshake.
        if sig.w.valid and sig.w.ready:
            self._w_unmatched.append((sig.w.data, sig.w.strb, sig.w.last, cycle))
            self.w_log.append({
                "cycle": cycle,
                "data": sig.w.data,
                "strb": sig.w.strb,
                "last": sig.w.last,
            })

        # 4. AR handshake.
        if sig.ar.valid and sig.ar.ready:
            beats = max(sig.ar.len + 1, 1)
            is_oob = cfg.is_oob(sig.ar.addr, beats, sig.ar.size)
            tx = {
                "index": self._next_ar_idx,
                "cycle": cycle,
                "addr": sig.ar.addr,
                "len": sig.ar.len,
                "beats": beats,
                "size": sig.ar.size,
                "burst": sig.ar.burst,
                "id": sig.ar.id,
                "is_oob": is_oob,
                "beat_idx": 0,
            }
            rd_lat = (
                cfg.read_latency
                if cfg.read_latency_fn is None
                else max(0, int(cfg.read_latency_fn(tx)))
            )
            tx["release_cycle"] = cycle + rd_lat
            self._next_ar_idx += 1
            self.ar_log.append(tx)
            if is_oob:
                self.oob_ar_log.append(tx)
            else:
                self.in_range_ar_log.append(tx)
            self._ar_inflight.append(tx)
            if len(self._ar_inflight) > self.max_rd_outstanding_observed:
                self.max_rd_outstanding_observed = len(self._ar_inflight)

        # 5. AW handshake.
        if sig.aw.valid and sig.aw.ready:
            beats = max(sig.aw.len + 1, 1)
            is_oob = cfg.is_oob(sig.aw.addr, beats, sig.aw.size)
            tx = {
                "index": self._next_aw_idx,
                "cycle": cycle,
                "addr": sig.aw.addr,
                "len": sig.aw.len,
                "beats": beats,
                "size": sig.aw.size,
                "burst": sig.aw.burst,
                "id": sig.aw.id,
                "is_oob": is_oob,
                "beat_idx": 0,
                "beats_captured": [],
            }
            self._next_aw_idx += 1
            self.aw_log.append(tx)
            if is_oob:
                self.oob_aw_log.append(tx)
            else:
                self.in_range_aw_log.append(tx)
            self._aw_awaiting_w.append(tx)
            self._wr_inflight.append(tx)
            if len(self._wr_inflight) > self.max_wr_outstanding_observed:
                self.max_wr_outstanding_observed = len(self._wr_inflight)

        # 6. Pair pending W beats with AW descriptors.
        self._drain_w_into_aw(cycle)

        self.cycles += 1
        self._outputs = self._compute_next_outputs()
        return self._outputs

    def assert_clean_and_drained(self) -> None:
        self.monitor.assert_clean(check_drained=True)
        if self.in_flight != 0:
            raise AssertionError(
                f"Responder still has in_flight={self.in_flight} "
                f"(rd={self.rd_outstanding}, wr={self.wr_outstanding}, "
                f"unmatched_w={len(self._w_unmatched)})"
            )
        if self.fairness is not None:
            self.fairness.assert_fair()


# Pure-Python Behavioral Master Helper -------------------------------------------------------------

class AXI4BehavioralMaster:
    """Fast behavioral AXI4 master driver for pure-Python responder tests.

    Queues independent `AR`, `AW`, and `W` transfers (including `W`-before-`AW`, multi-outstanding
    pipelined reads/writes, and configurable master `r_ready`/`b_ready` stalls) while holding
    `VALID` and payloads strictly stable until handshake.
    """

    def __init__(
        self,
        responder: AXI4MIGResponder,
        *,
        r_ready_schedule: BackpressureSchedule | None = None,
        b_ready_schedule: BackpressureSchedule | None = None,
    ):
        self.responder = responder
        self.r_ready_schedule = (
            r_ready_schedule.clone()
            if r_ready_schedule is not None
            else BackpressureSchedule("always_ready")
        )
        self.b_ready_schedule = (
            b_ready_schedule.clone()
            if b_ready_schedule is not None
            else BackpressureSchedule("always_ready")
        )
        self._ar_queue: list[ARSignals] = []
        self._aw_queue: list[AWSignals] = []
        self._w_queue: list[WSignals] = []
        self.r_received: list[RSignals] = []
        self.b_received: list[BSignals] = []
        self.abort: bool = False

    def queue_read(
        self,
        addr: int,
        beats: int,
        *,
        size: int | None = None,
        burst: int = AXI_BURST_INCR,
        arid: int = 0,
    ) -> None:
        sz = self.responder.config.beat_shift if size is None else int(size)
        self._ar_queue.append(
            ARSignals(valid=1, addr=int(addr), len=int(beats) - 1, size=sz, burst=int(burst), id=int(arid))
        )

    def queue_write_aw(
        self,
        addr: int,
        beats: int,
        *,
        size: int | None = None,
        burst: int = AXI_BURST_INCR,
        awid: int = 0,
    ) -> None:
        sz = self.responder.config.beat_shift if size is None else int(size)
        self._aw_queue.append(
            AWSignals(valid=1, addr=int(addr), len=int(beats) - 1, size=sz, burst=int(burst), id=int(awid))
        )

    def queue_write_beats(
        self,
        words: Sequence[int],
        *,
        strbs: Sequence[int] | None = None,
    ) -> None:
        full_strb = self.responder.config.full_strb_mask
        n = len(words)
        for idx, word in enumerate(words):
            st = full_strb if strbs is None else int(strbs[idx])
            self._w_queue.append(
                WSignals(valid=1, data=int(word), strb=st, last=1 if idx == n - 1 else 0)
            )

    def queue_write(
        self,
        addr: int,
        words: Sequence[int],
        *,
        strbs: Sequence[int] | None = None,
        size: int | None = None,
        burst: int = AXI_BURST_INCR,
        awid: int = 0,
        w_before_aw: bool = False,
    ) -> None:
        if w_before_aw:
            self.queue_write_beats(words, strbs=strbs)
            self.queue_write_aw(addr, len(words), size=size, burst=burst, awid=awid)
        else:
            self.queue_write_aw(addr, len(words), size=size, burst=burst, awid=awid)
            self.queue_write_beats(words, strbs=strbs)

    def step_once(self, *, drive_aw: bool = True, drive_w: bool = True, drive_ar: bool = True) -> SlaveOutputs:
        out = self.responder.peek_outputs()
        ar_sig = self._ar_queue[0] if (drive_ar and self._ar_queue) else ARSignals()
        aw_sig = self._aw_queue[0] if (drive_aw and self._aw_queue) else AWSignals()
        w_sig = self._w_queue[0] if (drive_w and self._w_queue) else WSignals()

        c = self.responder.cycles
        r_ready = 1 if self.r_ready_schedule.next_allow(c) else 0
        b_ready = 1 if self.b_ready_schedule.next_allow(c) else 0

        if out.r.valid and r_ready:
            self.r_received.append(out.r)
        if out.b.valid and b_ready:
            self.b_received.append(out.b)

        next_out = self.responder.step(
            ar=ar_sig,
            aw=aw_sig,
            w=w_sig,
            r_ready=r_ready,
            b_ready=b_ready,
            abort=self.abort,
        )

        if ar_sig.valid and out.ar_ready:
            self._ar_queue.pop(0)
        if aw_sig.valid and out.aw_ready:
            self._aw_queue.pop(0)
        if w_sig.valid and out.w_ready:
            self._w_queue.pop(0)
        return next_out

    def run_until_idle(self, *, max_steps: int | None = None) -> int:
        cap = self.responder.config.max_cycles if max_steps is None else int(max_steps)
        steps = 0
        while self._ar_queue or self._aw_queue or self._w_queue or self.responder.in_flight > 0:
            if steps >= cap:
                raise CycleCapExceededError(
                    f"AXI4BehavioralMaster did not drain within {cap} steps "
                    f"(queues ar={len(self._ar_queue)}, aw={len(self._aw_queue)}, "
                    f"w={len(self._w_queue)}, in_flight={self.responder.in_flight})"
                )
            self.step_once()
            steps += 1
        return steps


# SystemVerilog / xsim Bus Trace Parsers -----------------------------------------------------------

def _parse_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    return int(str(val).strip(), 0)


def _parse_opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return _parse_int(val)


def _cycle_signals_from_dict(row: dict[str, Any]) -> AXICycleSignals:
    return AXICycleSignals(
        ar=ARSignals(
            valid=_parse_int(row.get("ar_valid")),
            ready=_parse_int(row.get("ar_ready")),
            addr=_parse_int(row.get("ar_addr")),
            len=_parse_int(row.get("ar_len")),
            size=_parse_int(row.get("ar_size")),
            burst=_parse_int(row.get("ar_burst"), AXI_BURST_INCR),
            id=_parse_int(row.get("ar_id")),
        ),
        r=RSignals(
            valid=_parse_int(row.get("r_valid")),
            ready=_parse_int(row.get("r_ready")),
            data=_parse_int(row.get("r_data")),
            resp=_parse_int(row.get("r_resp")),
            last=_parse_int(row.get("r_last")),
            id=_parse_int(row.get("r_id")),
            tx_tag=_parse_opt_int(row.get("r_tx_tag")),
        ),
        aw=AWSignals(
            valid=_parse_int(row.get("aw_valid")),
            ready=_parse_int(row.get("aw_ready")),
            addr=_parse_int(row.get("aw_addr")),
            len=_parse_int(row.get("aw_len")),
            size=_parse_int(row.get("aw_size")),
            burst=_parse_int(row.get("aw_burst"), AXI_BURST_INCR),
            id=_parse_int(row.get("aw_id")),
        ),
        w=WSignals(
            valid=_parse_int(row.get("w_valid")),
            ready=_parse_int(row.get("w_ready")),
            data=_parse_int(row.get("w_data")),
            strb=_parse_int(row.get("w_strb")),
            last=_parse_int(row.get("w_last")),
        ),
        b=BSignals(
            valid=_parse_int(row.get("b_valid")),
            ready=_parse_int(row.get("b_ready")),
            resp=_parse_int(row.get("b_resp")),
            id=_parse_int(row.get("b_id")),
            tx_tag=_parse_opt_int(row.get("b_tx_tag")),
        ),
        abort=bool(_parse_int(row.get("abort"))),
        cycle=_parse_opt_int(row.get("cycle")),
    )


def parse_sv_trace_csv(text_or_lines: str | Iterable[str]) -> list[AXICycleSignals]:
    """Parse a CSV bus trace (e.g. dumped by Vivado `xsim`) into :class:`AXICycleSignals`."""
    if isinstance(text_or_lines, str):
        stream = io.StringIO(text_or_lines.strip())
        reader = csv.DictReader(stream)
    else:
        reader = csv.DictReader(text_or_lines)
    return [_cycle_signals_from_dict(row) for row in reader if row]


def parse_sv_trace_jsonl(text_or_lines: str | Iterable[str]) -> list[AXICycleSignals]:
    """Parse a JSON-Lines bus trace into :class:`AXICycleSignals`."""
    lines = text_or_lines.splitlines() if isinstance(text_or_lines, str) else text_or_lines
    out: list[AXICycleSignals] = []
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        out.append(_cycle_signals_from_dict(json.loads(s)))
    return out


# Migen / LiteX AXIInterface Adapter ---------------------------------------------------------------

class MigenAXI4MIGResponder:
    """Migen `run_simulation` wrapper binding :class:`AXI4MIGResponder` to a LiteX `AXIInterface`.

    Lazily imports `migen.passive` so pure-Python / SV-trace callers do not require `migen`.
    Strictly enforces `config.max_cycles <= 2000` (when `enforce_cycle_cap=True`) and uses
    registered slave outputs with zero combinational `VALID <-> READY` loops.
    """

    def __init__(
        self,
        axi: Any,
        config: AXI4ResponderConfig | None = None,
        *,
        mem: SparseByteMemory | bytearray | None = None,
        abort_sig: Any | None = None,
        fairness: BurstQuantumFairnessMonitor | None = None,
        master_fairness_signals: dict[str, tuple[Any, Any]] | None = None,
        monitor_ref_mem: bool = False,
    ):
        version = getattr(axi, "version", "axi4")
        if version != "axi4":
            raise ValueError(f"MigenAXI4MIGResponder requires AXI4 interface, got version={version!r}")

        if config is None:
            addr_w = int(getattr(axi, "address_width", len(axi.aw.addr)))
            data_w = int(getattr(axi, "data_width", len(axi.w.data)))
            id_w = int(getattr(axi, "id_width", len(axi.aw.id)))
            mem_bits = min(31, addr_w)
            config = AXI4ResponderConfig(
                addr_width=addr_w,
                mem_addr_bits=mem_bits,
                data_width=data_w,
                id_width=id_w,
            )

        self.axi = axi
        self.abort_sig = abort_sig
        self.master_fairness_signals = dict(master_fairness_signals or {})
        self.responder = AXI4MIGResponder(
            config,
            mem=mem,
            fairness=fairness,
            monitor_ref_mem=monitor_ref_mem,
        )

    @property
    def config(self) -> AXI4ResponderConfig:
        return self.responder.config

    @property
    def mem(self) -> SparseByteMemory:
        return self.responder.mem

    @property
    def monitor(self) -> AXI4ProtocolMonitor:
        return self.responder.monitor

    @property
    def fairness(self) -> BurstQuantumFairnessMonitor | None:
        return self.responder.fairness

    @property
    def cycles(self) -> int:
        return self.responder.cycles

    @property
    def in_flight(self) -> int:
        return self.responder.in_flight

    @property
    def violations(self) -> list[ProtocolViolation]:
        return self.responder.violations

    def generator(self):
        """Return a `@passive` Migen simulation generator driving and monitoring `self.axi`."""
        from migen import passive  # Lazy import: keeps pure-Python path dependency-free.

        axi = self.axi
        resp = self.responder
        abort_sig = self.abort_sig
        fair_mon = resp.fairness
        fair_sigs = self.master_fairness_signals

        has_b_dest = hasattr(axi.b, "dest")
        has_b_user = hasattr(axi.b, "user")
        has_b_last = hasattr(axi.b, "last")
        has_r_dest = hasattr(axi.r, "dest")
        has_r_user = hasattr(axi.r, "user")

        @passive
        def _gen():
            if has_b_dest:
                yield axi.b.dest.eq(0)
            if has_b_user:
                yield axi.b.user.eq(0)
            if has_b_last:
                yield axi.b.last.eq(0)
            if has_r_dest:
                yield axi.r.dest.eq(0)
            if has_r_user:
                yield axi.r.user.eq(0)

            while True:
                out = resp.peek_outputs()
                yield axi.ar.ready.eq(out.ar_ready)
                yield axi.aw.ready.eq(out.aw_ready)
                yield axi.w.ready.eq(out.w_ready)
                yield axi.r.valid.eq(out.r.valid)
                yield axi.r.data.eq(out.r.data)
                yield axi.r.resp.eq(out.r.resp)
                yield axi.r.last.eq(out.r.last)
                yield axi.r.id.eq(out.r.id)
                yield axi.b.valid.eq(out.b.valid)
                yield axi.b.resp.eq(out.b.resp)
                yield axi.b.id.eq(out.b.id)

                yield

                ar_sig = ARSignals(
                    valid=int((yield axi.ar.valid)),
                    addr=int((yield axi.ar.addr)),
                    len=int((yield axi.ar.len)),
                    size=int((yield axi.ar.size)),
                    burst=int((yield axi.ar.burst)),
                    id=int((yield axi.ar.id)),
                )
                aw_sig = AWSignals(
                    valid=int((yield axi.aw.valid)),
                    addr=int((yield axi.aw.addr)),
                    len=int((yield axi.aw.len)),
                    size=int((yield axi.aw.size)),
                    burst=int((yield axi.aw.burst)),
                    id=int((yield axi.aw.id)),
                )
                w_sig = WSignals(
                    valid=int((yield axi.w.valid)),
                    data=int((yield axi.w.data)),
                    strb=int((yield axi.w.strb)),
                    last=int((yield axi.w.last)),
                )
                r_ready = int((yield axi.r.ready))
                b_ready = int((yield axi.b.ready))
                abort_val = bool((yield abort_sig)) if abort_sig is not None else False

                if fair_mon is not None and fair_sigs:
                    req_masters = []
                    granted = None
                    for name, (req_s, gnt_s) in fair_sigs.items():
                        if int((yield req_s)):
                            req_masters.append(name)
                        if int((yield gnt_s)):
                            granted = name
                    fair_mon.observe(resp.cycles, req_masters, granted)

                resp.step(
                    ar=ar_sig,
                    aw=aw_sig,
                    w=w_sig,
                    r_ready=r_ready,
                    b_ready=b_ready,
                    abort=abort_val,
                )

        return _gen()


__all__ = [
    "DEFAULT_MAX_CYCLES",
    "AXI_BURST_FIXED",
    "AXI_BURST_INCR",
    "AXI_BURST_WRAP",
    "AXI_RESP_OKAY",
    "AXI_RESP_EXOKAY",
    "AXI_RESP_SLVERR",
    "AXI_RESP_DECERR",
    "VALID_DATA_WIDTHS",
    "COMMON_ADDR_WIDTHS",
    "CycleCapExceededError",
    "ProtocolViolation",
    "BackpressureSchedule",
    "ChannelBackpressure",
    "ErrorInjectionRule",
    "SparseByteMemory",
    "ARSignals",
    "RSignals",
    "AWSignals",
    "WSignals",
    "BSignals",
    "SlaveOutputs",
    "AXICycleSignals",
    "AXI4ResponderConfig",
    "BurstQuantumFairnessMonitor",
    "AXI4ProtocolMonitor",
    "AXI4MIGResponder",
    "AXI4BehavioralMaster",
    "parse_sv_trace_csv",
    "parse_sv_trace_jsonl",
    "MigenAXI4MIGResponder",
]
