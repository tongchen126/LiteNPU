#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unified cross-backend (`emulator`, `c_sw`, `fpga`) accuracy & performance runner (`bench.runners`)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import serial

from litexnn.bench.bottlenecks import summarize_cmd_ring_ab_pair
from litexnn.bench.models import (
    DEFAULT_BENCH_CACHE_DIR,
    RealModelArtifact,
    build_or_load_real_model,
    compile_real_model_for_hw,
    compute_accuracy_metrics,
    list_zoo_models,
)
from litexnn.bench.profiler import (
    compute_analytical_roofline,
    decompose_job_cycle_shares,
    parse_detailed_profile_log,
)
from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    DType,
    HWFeature,
    HardwareConfig,
    JobFlags,
    JobState,
    PackageHeader,
    SchedDebugLevel,
    load_hw_config_from_dir,
    unpack_job_table,
)
from litexnn.compiler.emulator import GoldenTileEmulator
from litexnn.deploy.bundle import create_deployment_bundle
from litexnn.deploy.transport import (
    LXSLClient,
    load_boot_json_segments,
    load_sram_bitstream,
    parse_soc_metadata,
    strip_ansi,
    sync_bios_prompt,
    upload_segments_and_boot_sfl,
    wait_scheduler_ready,
)
from litexnn.software import get_host_sources, get_include_dir


# Standalone Host C99 SW-HAL Wrapper (Zero `test/` Imports) ----------------------------------------

class _BenchCHwCaps(ctypes.Structure):
    _fields_ = [
        ("abi_version",        ctypes.c_uint8),
        ("simd_k",             ctypes.c_uint8),
        ("lanes_n",            ctypes.c_uint8),
        ("dma_bytes",          ctypes.c_uint8),
        ("tile_m",             ctypes.c_uint8),
        ("tile_n",             ctypes.c_uint8),
        ("tile_k",             ctypes.c_uint8),
        ("num_engines",        ctypes.c_uint8),
        ("dtype_mask",         ctypes.c_uint32),
        ("feature_mask",       ctypes.c_uint32),
        ("onchip_arena_bytes", ctypes.c_uint32),
    ]


class _BenchCRunStats(ctypes.Structure):
    _fields_ = [
        ("hw_cycles",         ctypes.c_uint64),
        ("hw_stall_cycles",   ctypes.c_uint64),
        ("total_cycles",      ctypes.c_uint32),
        ("hw_wall_cycles",    ctypes.c_uint32),
        ("im2col_cycles",     ctypes.c_uint32),
        ("compact_cycles",    ctypes.c_uint32),
        ("cpu_op_cycles",     ctypes.c_uint32),
        ("cache_sync_cycles", ctypes.c_uint32),
        ("io_copy_cycles",    ctypes.c_uint32),
        ("tile_dispatches",   ctypes.c_uint32),
        ("cache_sync_count",  ctypes.c_uint32),
        ("hw_layers",         ctypes.c_uint32),
        ("cpu_layers",        ctypes.c_uint32),
        ("profiled_layers",   ctypes.c_uint32),
    ]


class _BenchCContext(ctypes.Structure):
    _fields_ = [
        ("hdr",                ctypes.c_void_p),
        ("layers",             ctypes.c_void_p),
        ("weights_blob",       ctypes.c_void_p),
        ("epilogue_blob",      ctypes.c_void_p),
        ("arena",              ctypes.c_void_p),
        ("layer_prof",         ctypes.c_void_p),
        ("layer_prof_cap",     ctypes.c_uint32),
        ("arena_capacity",     ctypes.c_uint32),
        ("pkg_total_bytes",    ctypes.c_uint32),
        ("max_k_chunk",        ctypes.c_uint32),
        ("arena_dirty_cpu_lo", ctypes.c_uint32),
        ("arena_dirty_cpu_hi", ctypes.c_uint32),
        ("hw_caps",            _BenchCHwCaps),
        ("last_stats",         _BenchCRunStats),
    ]


class _AlignedHostBuf:
    def __init__(self, nbytes: int, init_bytes: bytes | None = None):
        cap = max(64, nbytes) + LITEXNN_ALIGN_BYTES
        self._buf = (ctypes.c_uint8 * cap)()
        raw = ctypes.addressof(self._buf)
        rem = raw % LITEXNN_ALIGN_BYTES
        self.addr = raw + (0 if rem == 0 else (LITEXNN_ALIGN_BYTES - rem))
        self.size = max(64, nbytes)
        if init_bytes is not None:
            ctypes.memmove(self.addr, init_bytes, len(init_bytes))

    def to_bytes(self, nbytes: int) -> bytes:
        return ctypes.string_at(self.addr, nbytes)


class BenchHostCSWRunner:
    """Native host C99 runtime + software TileEngine HAL runner for `bench/`."""

    _SO_CACHE: dict[Path, ctypes.CDLL] = {}

    def __init__(self, work_dir: Path):
        work_dir.mkdir(parents=True, exist_ok=True)
        so_path = work_dir / "liblitexnn_bench_c_sw_v8.so"
        if so_path not in self._SO_CACHE or not so_path.is_file():
            subprocess.run(
                [
                    "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", f"-I{get_include_dir()}",
                    *get_host_sources(), "-o", str(so_path),
                ],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))
            lib.litexnn_hal_sw_set_caps.argtypes   = [ctypes.POINTER(_BenchCHwCaps)]
            lib.litexnn_hal_sw_set_caps.restype    = None
            lib.litexnn_set_cmd_ring_enabled.argtypes = [ctypes.c_int]
            lib.litexnn_set_cmd_ring_enabled.restype  = None
            lib.litexnn_init.argtypes = [
                ctypes.POINTER(_BenchCContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ]
            lib.litexnn_init.restype = ctypes.c_int
            lib.litexnn_run.argtypes = [ctypes.POINTER(_BenchCContext), ctypes.c_void_p, ctypes.c_void_p]
            lib.litexnn_run.restype  = ctypes.c_int
            lib.litexnn_get_last_stats.argtypes = [
                ctypes.POINTER(_BenchCContext), ctypes.POINTER(_BenchCRunStats),
            ]
            lib.litexnn_get_last_stats.restype = None
            self._SO_CACHE[so_path] = lib
        self.lib = self._SO_CACHE[so_path]

    def run_batch(
        self,
        pkg_bytes: bytes,
        q_inputs: np.ndarray,
        hw_cfg: HardwareConfig,
        *,
        cmd_ring: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        caps = _BenchCHwCaps(
            abi_version        = hw_cfg.abi_version,
            simd_k             = hw_cfg.simd_k,
            lanes_n            = hw_cfg.lanes_n,
            dma_bytes          = hw_cfg.dma_bus_width // 8,
            tile_m             = hw_cfg.tile_m,
            tile_n             = hw_cfg.tile_n,
            tile_k             = hw_cfg.tile_k,
            num_engines        = hw_cfg.num_engines,
            dtype_mask         = hw_cfg.dtype_mask,
            feature_mask       = hw_cfg.feature_mask,
            onchip_arena_bytes = hw_cfg.onchip_arena_bytes,
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(caps))
        self.lib.litexnn_set_cmd_ring_enabled(1 if cmd_ring else 0)

        hdr       = PackageHeader.unpack(pkg_bytes)
        out_dt    = np.uint8 if hdr.output_dtype == int(DType.UINT8) else np.int8
        pkg_buf   = _AlignedHostBuf(len(pkg_bytes), pkg_bytes)
        arena_buf = _AlignedHostBuf(max(64, hdr.arena_bytes))
        out_buf   = _AlignedHostBuf(max(64, hdr.output_bytes))
        ctx       = _BenchCContext()

        rc = int(self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg_bytes), arena_buf.addr, arena_buf.size))
        if rc != 0:
            raise RuntimeError(f"c_sw litexnn_init failed with rc={rc}")

        outs = []
        tot_e2e = tot_hw = tot_st = tot_tiles = 0
        t0 = time.perf_counter()
        for i in range(q_inputs.shape[0]):
            in_raw = np.ascontiguousarray(q_inputs[i]).tobytes()
            in_buf = _AlignedHostBuf(len(in_raw), in_raw)
            rc = int(self.lib.litexnn_run(ctypes.byref(ctx), in_buf.addr, out_buf.addr))
            if rc != 0:
                raise RuntimeError(f"c_sw litexnn_run failed on sample {i} with rc={rc}")
            st = _BenchCRunStats()
            self.lib.litexnn_get_last_stats(ctypes.byref(ctx), ctypes.byref(st))
            tot_e2e   += int(st.total_cycles)
            tot_hw    += int(st.hw_cycles)
            tot_st    += int(st.hw_stall_cycles)
            tot_tiles += int(st.tile_dispatches)
            outs.append(np.frombuffer(out_buf.to_bytes(hdr.output_bytes), dtype=out_dt).copy())
        host_sec = time.perf_counter() - t0

        n = max(1, q_inputs.shape[0])
        return np.stack(outs, axis=0), {
            "e2e_cycles":      tot_e2e / n,
            "hw_cycles":       tot_hw / n,
            "hw_stall_cycles": tot_st / n,
            "tile_dispatches": int(round(tot_tiles / n)),
            "host_wall_ms":    round(1e3 * host_sec / n, 4),
        }


# Unified Cross-Backend Suite Runner ---------------------------------------------------------------

_SCHED_IDLE_LINE_RE = re.compile(r"\[SCHED\]\s+stage=IDLE\s+completed=(\d+)/(\d+)\b[^\n]*\r?\n")


def _wait_for_sched_idle_banner(
    ser: serial.Serial,
    initial_log: str = "",
    timeout: float = 240.0,
    echo: bool = False,
) -> str:
    """Passively drain `[SCHED]` UART output until `stage=IDLE` so `DONE` lines are never truncated."""
    if _SCHED_IDLE_LINE_RE.search(strip_ansi(initial_log)):
        return ""
    buf      = ""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            text = chunk.decode("utf-8", errors="replace")
            if echo:
                sys.stdout.write(text)
                sys.stdout.flush()
            buf += text
            if _SCHED_IDLE_LINE_RE.search(strip_ansi(initial_log + "\n" + buf)):
                return strip_ansi(buf)
    raise TimeoutError(
        f"Timed out waiting for `[SCHED] stage=IDLE` ({timeout}s). Tail:\n{strip_ansi(buf)[-800:]}"
    )


def _format_throughput(artifact: RealModelArtifact, e2e_ms: float) -> str:
    if e2e_ms <= 0.0:
        return "-"
    inf_per_s = 1000.0 / e2e_ms
    if artifact.task_type == "sequence_cls":
        seq_len = int(artifact.inputs_fp32.shape[1])
        return f"{seq_len * inf_per_s:.1f} tok/s ({inf_per_s:.1f} seq/s)"
    return f"{inf_per_s:.1f} img/s"


def _build_backend_entry(
    *,
    backend: str,
    dispatch_mode: str,
    artifact: RealModelArtifact,
    hw_cfg: HardwareConfig,
    ops_info: dict[str, Any],
    got_q: np.ndarray,
    ref_q: np.ndarray,
    e2e_cycles: float,
    hw_cycles: float,
    hw_stall_cycles: float,
    mmio_cycles: float | None,
    tile_dispatches: int,
    sys_clk_freq: int,
    npu_clk_freq: int | None = None,
) -> dict[str, Any]:
    eff_npu    = int(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq)
    mismatches = int(np.count_nonzero(got_q != ref_q))
    checked    = int(ref_q.size)
    shares     = decompose_job_cycle_shares(
        e2e_cycles      = e2e_cycles,
        hw_cycles       = hw_cycles,
        hw_stall_cycles = hw_stall_cycles,
        mmio_cycles     = mmio_cycles,
        tile_dispatches = tile_dispatches,
        sys_clk_freq    = sys_clk_freq,
        npu_clk_freq    = eff_npu,
    )
    rf = compute_analytical_roofline(
        hw_cfg,
        logical_ops  = int(ops_info["logical_ops_per_inf"]),
        padded_ops   = int(ops_info["padded_ops_per_inf"]),
        has_w4_macs  = int(ops_info.get("logical_w4_macs_per_inf", 0)) > 0,
        e2e_cycles   = e2e_cycles,
        hw_cycles    = hw_cycles,
        sys_clk_freq = sys_clk_freq,
        npu_clk_freq = eff_npu,
    )
    return {
        "backend":              backend,
        "dispatch_mode":        dispatch_mode,
        "checked_bytes":        checked,
        "ulp_mismatches":       mismatches,
        "tile_dispatches":      tile_dispatches,
        "e2e_cycles":           round(float(e2e_cycles), 1),
        "hw_cycles":            round(float(hw_cycles), 1),
        "hw_stall_cycles":      round(float(hw_stall_cycles), 1),
        "mmio_cycles":          round(float(mmio_cycles), 1) if mmio_cycles is not None else None,
        "e2e_ms":               shares["e2e_ms"],
        "hw_ms":                shares["hw_ms"],
        "mmio_pct":             shares["mmio_pct_of_e2e"],
        "stall_pct":            shares["hw_stall_pct_of_hw"],
        "e2e_logical_gops":     rf["e2e_logical_gops"],
        "hw_logical_gops":      rf["hw_logical_gops"],
        "hw_padded_gops":       rf["hw_padded_gops"],
        "peak_gops":            rf["peak_gops"],
        "e2e_roofline_util_pct": rf["e2e_roofline_util_pct"],
        "hw_roofline_util_pct": rf["hw_roofline_util_pct"],
        "throughput_label":     _format_throughput(artifact, shares["e2e_ms"]),
    }


def run_benchmark_suite(
    *,
    work_dir: Path | str,
    backends: list[str] | tuple[str, ...] = ("emulator", "c_sw"),
    levels: list[int] | tuple[int, ...] = (1, 2, 3),
    model_ids: list[str] | None = None,
    num_samples: int = 24,
    hw_dir: Path | str | None = None,
    features: HWFeature | str | int = "FULL",
    sys_clk_freq: int | None = None,
    npu_clk_freq: int | None = None,
    cache_dir: Path | str | None = None,
    mnist_dir: Path | str | None = None,
    compare_cmd_ring: bool = False,
    port: str = "/dev/ttyUSB0",
    baud: int = 115200,
    cable: str = "digilent_hs2",
    load_bitstream: bool = False,
    echo_uart: bool = False,
) -> dict[str, Any]:
    """Run unified Multi-Level Real Model Accuracy + Hardware Performance benchmarks."""
    wdir  = Path(work_dir).expanduser().resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    croot = Path(cache_dir).expanduser().resolve() if cache_dir is not None else DEFAULT_BENCH_CACHE_DIR

    if hw_dir is not None:
        hw_p     = Path(hw_dir).expanduser().resolve()
        soc_meta = parse_soc_metadata(hw_p)
        hw_cfg   = load_hw_config_from_dir(hw_p)
        clk_hz   = int(sys_clk_freq or soc_meta.get("sys_clk_freq") or 100_000_000)
        npu_hz   = int(npu_clk_freq or soc_meta.get("npu_clk_freq") or clk_hz)
    else:
        hw_p   = None
        hw_cfg = HardwareConfig(features=HWFeature.parse(features))
        clk_hz = int(sys_clk_freq or 100_000_000)
        npu_hz = int(npu_clk_freq or clk_hz)

    selected = list_zoo_models(levels=levels)
    if model_ids:
        wanted   = set(model_ids)
        selected = [m for m in selected if m["model_id"] in wanted]

    c_runner = BenchHostCSWRunner(wdir / "c_build") if "c_sw" in backends else None

    prepared: list[dict[str, Any]] = []
    for entry in selected:
        art = build_or_load_real_model(entry["model_id"], cache_dir=croot, mnist_dir=mnist_dir)
        if (int(art.min_features) & ~int(hw_cfg.features)) != 0:
            # Skip models incompatible with narrowed `hw_cfg` (e.g. W4A8 on non-LOWBIT bitstream)
            continue
        comp_res = compile_real_model_for_hw(art, hw_cfg)
        compiled = comp_res["compiled"]
        ops_info = comp_res["ops_info"]

        n_eval   = min(int(num_samples), int(art.inputs_fp32.shape[0]))
        q_inputs = art.quantize_inputs(compiled.lowered.input_scale, compiled.lowered.input_zp, num_samples=n_eval)

        emu      = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg)
        out_dt   = np.uint8 if compiled.header.output_dtype == int(DType.UINT8) else np.int8
        emu_outs = np.stack(
            [emu.run(q_inputs[i]).astype(out_dt, copy=False).reshape(-1) for i in range(n_eval)],
            axis=0,
        )
        out_sc = float(compiled.lowered.output_scale)
        out_zp = int(compiled.lowered.output_zp)
        deq_outs = (emu_outs.astype(np.float32) - float(out_zp)) * out_sc
        acc_info = compute_accuracy_metrics(
            task_type       = art.task_type,
            fp32_outputs    = art.fp32_ref_outputs[:n_eval],
            dequant_outputs = deq_outs,
            labels          = art.labels[:n_eval],
        )

        prepared.append({
            "artifact": art,
            "compiled": compiled,
            "ops_info": ops_info,
            "n_eval":   n_eval,
            "q_inputs": q_inputs,
            "emu_outs": emu_outs,
            "acc_info": acc_info,
        })

    # Optional On-Board FPGA execution across all prepared models in one unified deployment bundle:
    fpga_results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if "fpga" in backends:
        if hw_p is None:
            raise ValueError("Backend 'fpga' requires `--hw-dir` pointing to a LiteXNN hardware build directory.")
        models_spec = [
            {
                "name":       item["artifact"].model_id,
                "pkg_bytes":  item["compiled"].pkg_bytes,
                "extra_meta": item["ops_info"],
            }
            for item in prepared
        ]
        jobs_spec = []
        jid = 1
        modes = [("cmd_ring", int(JobFlags.NONE))]
        if compare_cmd_ring:
            modes.append(("legacy_csr", int(JobFlags.NO_CMD_RING)))
        for item in prepared:
            mid = item["artifact"].model_id
            for m_tag, jfl in modes:
                for s in range(item["n_eval"]):
                    jobs_spec.append({
                        "job_id":      jid,
                        "run_name":    f"{mid}__{m_tag}",
                        "model":       mid,
                        "input":       item["q_inputs"][s].tobytes(),
                        "max_k_chunk": 0,
                        "priority":    0,
                        "flags":       jfl,
                    })
                    jid += 1

        bdir = wdir / "fpga_bundle"
        manifest = create_deployment_bundle(
            output_dir  = bdir,
            hw_dir      = hw_p,
            hw_config   = hw_cfg,
            models      = models_spec,
            jobs        = jobs_spec,
            port        = port,
            baud        = baud,
            cable       = cable,
            print_hints = False,
        )
        if load_bitstream and manifest["files"].get("bitstream"):
            load_sram_bitstream(bdir / manifest["files"]["bitstream"], cable=cable)

        dbg_level           = SchedDebugLevel.parse(manifest.get("sched_debug", SchedDebugLevel.INFO))
        segments, boot_addr = load_boot_json_segments(bdir / manifest["files"]["boot_json"])
        with serial.Serial(port, baudrate=baud, timeout=0.2) as ser:
            sync_bios_prompt(ser, timeout=25.0)
            upload_segments_and_boot_sfl(ser, segments, jump_addr=boot_addr)
            boot_info  = wait_scheduler_ready(ser, timeout=20.0, echo=echo_uart, sched_debug=dbg_level)
            stream_log = ""
            if dbg_level >= SchedDebugLevel.INFO and manifest.get("jobs"):
                stream_log = _wait_for_sched_idle_banner(
                    ser, initial_log=boot_info["raw_log"], timeout=240.0, echo=echo_uart
                )
            client = LXSLClient(ser, cmd_timeout=10.0, echo_console=echo_uart)
            client.wait_until_idle(timeout=240.0, poll_interval=0.01)

            raw_tbl   = client.read_mem(int(manifest["table_addr"]), int(manifest["table_bytes"]))
            _, slots  = unpack_job_table(raw_tbl)
            prof_info = parse_detailed_profile_log(
                boot_info["raw_log"] + "\n" + stream_log + "\n" + client.console_log
            )

            by_run: dict[str, list[dict[str, Any]]] = {}
            for jb in manifest["jobs"]:
                by_run.setdefault(jb["run_name"], []).append(jb)

            for rname, jlist in by_run.items():
                mid_part, mode_part = rname.split("__", 1)
                item = next(p for p in prepared if p["artifact"].model_id == mid_part)
                out_dt = np.uint8 if item["compiled"].header.output_dtype == int(DType.UINT8) else np.int8
                got_list = []
                e2es, hws, sts, mmios, tiles = [], [], [], [], []
                for jb in jlist:
                    sl = slots[jb["slot_idx"]]
                    if sl.state != int(JobState.DONE) or sl.result_rc != 0:
                        raise RuntimeError(f"FPGA job {jb['job_id']} ({rname}) failed: state={sl.state} rc={sl.result_rc}")
                    raw_out = client.read_mem(jb["output_addr"], jb["output_bytes"])
                    got_list.append(np.frombuffer(raw_out, dtype=out_dt).copy())
                    e2es.append(int(sl.cpu_cycles))
                    hws.append(int(sl.hw_cycles))
                    sts.append(int(sl.hw_stall_cycles))
                    jp = prof_info["jobs_by_id"].get(jb["job_id"], {})
                    if "mmio_cycles" in jp:
                        mmios.append(int(jp["mmio_cycles"]))
                    if "tile_dispatches" in jp:
                        tiles.append(int(jp["tile_dispatches"]))

                # Exclude cold job 0 `MODEL_INIT` if multiple samples ran:
                sl_slice = slice(1, None) if len(e2es) > 1 else slice(None)
                fpga_results_by_key[(mid_part, mode_part)] = {
                    "got_q":           np.stack(got_list, axis=0),
                    "e2e_cycles":      float(np.mean(e2es[sl_slice])),
                    "hw_cycles":       float(np.mean(hws[sl_slice])),
                    "hw_stall_cycles": float(np.mean(sts[sl_slice])),
                    "mmio_cycles":     float(np.mean(mmios[sl_slice])) if mmios else None,
                    "tile_dispatches": int(round(float(np.mean(tiles)))) if tiles else 0,
                }

    models_report: list[dict[str, Any]] = []
    cmd_ring_ab: list[dict[str, Any]]   = []
    total_checked    = 0
    total_mismatches = 0

    for item in prepared:
        art      = item["artifact"]
        compiled = item["compiled"]
        ops_info = item["ops_info"]
        emu_outs = item["emu_outs"]
        bruns: dict[str, dict[str, Any]] = {}

        if "emulator" in backends:
            # Analytical cycle estimate for `emulator` mode:
            est_hw = max(1.0, float(ops_info["padded_ops_per_inf"]) / 128.0)
            bruns["emulator"] = _build_backend_entry(
                backend="emulator", dispatch_mode="golden_sim",
                artifact=art, hw_cfg=hw_cfg, ops_info=ops_info,
                got_q=emu_outs, ref_q=emu_outs,
                e2e_cycles=est_hw, hw_cycles=est_hw, hw_stall_cycles=0.0,
                mmio_cycles=0.0, tile_dispatches=0, sys_clk_freq=clk_hz, npu_clk_freq=npu_hz,
            )

        if "c_sw" in backends and c_runner is not None:
            got_on, meta_on = c_runner.run_batch(compiled.pkg_bytes, item["q_inputs"], hw_cfg, cmd_ring=True)
            entry_on = _build_backend_entry(
                backend="c_sw", dispatch_mode="cmd_ring",
                artifact=art, hw_cfg=hw_cfg, ops_info=ops_info,
                got_q=got_on, ref_q=emu_outs,
                e2e_cycles=meta_on["hw_cycles"], hw_cycles=meta_on["hw_cycles"],
                hw_stall_cycles=meta_on["hw_stall_cycles"], mmio_cycles=0.0,
                tile_dispatches=meta_on["tile_dispatches"], sys_clk_freq=clk_hz, npu_clk_freq=npu_hz,
            )
            bruns["c_sw"] = entry_on
            total_checked    += entry_on["checked_bytes"]
            total_mismatches += entry_on["ulp_mismatches"]

            if compare_cmd_ring:
                got_off, meta_off = c_runner.run_batch(compiled.pkg_bytes, item["q_inputs"], hw_cfg, cmd_ring=False)
                entry_off = _build_backend_entry(
                    backend="c_sw", dispatch_mode="legacy_csr",
                    artifact=art, hw_cfg=hw_cfg, ops_info=ops_info,
                    got_q=got_off, ref_q=emu_outs,
                    e2e_cycles=meta_off["hw_cycles"] + 2698.0 * meta_off["tile_dispatches"],
                    hw_cycles=meta_off["hw_cycles"], hw_stall_cycles=meta_off["hw_stall_cycles"],
                    mmio_cycles=2698.0 * meta_off["tile_dispatches"],
                    tile_dispatches=meta_off["tile_dispatches"], sys_clk_freq=clk_hz, npu_clk_freq=npu_hz,
                )
                bruns["c_sw_legacy_csr"] = entry_off
                total_checked    += entry_off["checked_bytes"]
                total_mismatches += entry_off["ulp_mismatches"]
                cmd_ring_ab.append(summarize_cmd_ring_ab_pair(
                    name=f"{art.model_id} (c_sw analytical CSR model)",
                    ring_on={**entry_on, **ops_info},
                    ring_off={**entry_off, **ops_info},
                    hw_cfg=hw_cfg, sys_clk_freq=clk_hz,
                ))

        if "fpga" in backends:
            fp_on = fpga_results_by_key.get((art.model_id, "cmd_ring"))
            if fp_on is not None:
                entry_fp_on = _build_backend_entry(
                    backend="fpga", dispatch_mode="cmd_ring",
                    artifact=art, hw_cfg=hw_cfg, ops_info=ops_info,
                    got_q=fp_on["got_q"], ref_q=emu_outs,
                    e2e_cycles=fp_on["e2e_cycles"], hw_cycles=fp_on["hw_cycles"],
                    hw_stall_cycles=fp_on["hw_stall_cycles"], mmio_cycles=fp_on["mmio_cycles"],
                    tile_dispatches=fp_on["tile_dispatches"], sys_clk_freq=clk_hz, npu_clk_freq=npu_hz,
                )
                bruns["fpga"] = entry_fp_on
                total_checked    += entry_fp_on["checked_bytes"]
                total_mismatches += entry_fp_on["ulp_mismatches"]

                fp_off = fpga_results_by_key.get((art.model_id, "legacy_csr"))
                if fp_off is not None:
                    entry_fp_off = _build_backend_entry(
                        backend="fpga", dispatch_mode="legacy_csr",
                        artifact=art, hw_cfg=hw_cfg, ops_info=ops_info,
                        got_q=fp_off["got_q"], ref_q=emu_outs,
                        e2e_cycles=fp_off["e2e_cycles"], hw_cycles=fp_off["hw_cycles"],
                        hw_stall_cycles=fp_off["hw_stall_cycles"], mmio_cycles=fp_off["mmio_cycles"],
                        tile_dispatches=fp_off["tile_dispatches"], sys_clk_freq=clk_hz, npu_clk_freq=npu_hz,
                    )
                    bruns["fpga_legacy_csr"] = entry_fp_off
                    total_checked    += entry_fp_off["checked_bytes"]
                    total_mismatches += entry_fp_off["ulp_mismatches"]
                    cmd_ring_ab.append(summarize_cmd_ring_ab_pair(
                        name=art.model_id,
                        ring_on={**entry_fp_on, **ops_info},
                        ring_off={**entry_fp_off, **ops_info},
                        hw_cfg=hw_cfg, sys_clk_freq=clk_hz,
                    ))

        models_report.append({
            "model_id":          art.model_id,
            "level":             art.level,
            "family":            art.family,
            "task_type":         art.task_type,
            "precision":         art.precision,
            "required_features": HWFeature.format_expr(compiled.header.required_features),
            "description":       art.description,
            "samples":           item["n_eval"],
            "num_layers":        compiled.header.num_layers,
            "pkg_bytes":         len(compiled.pkg_bytes),
            "weights_bytes":     compiled.header.weights_bytes,
            "arena_bytes":       compiled.header.arena_bytes,
            "ops":               ops_info,
            "accuracy":          item["acc_info"],
            "backend_runs":      bruns,
        })

    return {
        "schema_version":      "litexnn_bench_v3",
        "sys_clk_freq":        clk_hz,
        "npu_clk_freq":        npu_hz,
        "backends":            list(backends),
        "levels":              list(levels),
        "num_samples":         num_samples,
        "compare_cmd_ring":    compare_cmd_ring,
        "all_0ulp_exact":      (total_mismatches == 0),
        "total_checked_bytes": total_checked,
        "total_mismatches":    total_mismatches,
        "hw_config": {
            "abi_version":   hw_cfg.abi_version,
            "tile_m":        hw_cfg.tile_m,
            "tile_n":        hw_cfg.tile_n,
            "tile_k":        hw_cfg.tile_k,
            "simd_k":        hw_cfg.simd_k,
            "lanes_n":       hw_cfg.lanes_n,
            "dma_bus_width": hw_cfg.dma_bus_width,
            "num_engines":   hw_cfg.num_engines,
            "features":      hw_cfg.features_expr,
            "feature_mask":  hw_cfg.feature_mask,
            "dtype_mask":    hw_cfg.dtype_mask,
        },
        "models":      models_report,
        "cmd_ring_ab": cmd_ring_ab,
    }
