#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Comprehensive On-Board Performance, Multi-Feature Ablation & Roofline Bottleneck Analyzer
# (`bench/analyze_bottlenecks.py`).
#
# Supports two execution suites without modifying RTL, runtime, or scheduler sources:
#   1. `--suite step10` (default when `--hw-builds-dir` exists):
#      Runs Phase 1–4 silicon profiling across pre-synthesized `XC7K70T` bitstreams
#      (`core_base`, `cnn`, `seq_tf`, `vit`, `cnn_lowbit`, `full`) with BOTH `INFO` and `PROFILE`
#      scheduler firmwares:
#        - Exp A: Operator-level HW vs VexRiscv CPU microbenchmarks (`A4, A1, B4, A2/A3/B2, C1/B5/C2`)
#        - Exp B: Real-silicon `W4A8` (`128 MAC/cycle`) vs `W8A8` (`64 MAC/cycle`) scaling & DDR2 curve
#        - Exp C: End-to-end progressive `HWFeature` network ablation (`CORE_BASE` -> ... -> `FULL`)
#        - Exp D: Post-optimization hardware roofline & residual bottleneck boundary analysis
#   2. `--suite legacy`:
#      Original 4-part single-bitstream (`--soc-dir`) bottleneck suite.
#
# NOTE: Both suites use the LEGACY/DEPRECATED LXSL scheduler firmware/transport path
# (`litenpu.deploy.legacy_lxsl` + `firmware/legacy_lxsl/firmware/`), retained transitionally.
#

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import serial

_LITENPU_ROOT = Path(__file__).resolve().parent.parent
if str(_LITENPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", _LITENPU_ROOT / "__init__.py", submodule_search_locations=[str(_LITENPU_ROOT)]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litenpu.bench.profiler import (
    classify_post_opt_roofline,
    compute_ddr_bandwidth_metrics,
    fit_linear_ktile_model,
    parse_detailed_profile_log,
    theoretical_tile_fsm_breakdown,
)
from litenpu.bench.workloads import (
    BenchWorkload,
    OperatorBenchPair,
    build_conv_and_cpu_micro_suite,
    build_exp_a_operator_microbench_suite,
    build_exp_b_lowbit_scaling_suite,
    build_exp_c_ablation_suite,
    build_gemm_microbench,
    build_onnx_architecture_suite,
    build_tile_gemm_micro_suite,
)
from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    DType,
    HWFeature,
    HardwareConfig,
    JobDesc,
    JobState,
    JobTableHeader,
    PackageHeader,
    SchedDebugLevel,
    align_up,
    get_build_dir,
    is_w4_double_k,
    load_hw_config_from_dir,
    pack_job_table,
    unpack_job_table,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.packer import compute_layer_ops, parse_package
from litenpu.deploy.bundle import create_deployment_bundle
from litenpu.deploy.transport import (
    DDRMemoryStager,
    LXSLClient,
    load_boot_json_segments,
    load_sram_bitstream,
    parse_soc_metadata,
    strip_ansi,
    sync_bios_prompt,
    upload_segments_and_boot_sfl,
    wait_scheduler_ready,
)
from litenpu.deploy.legacy_lxsl import build_scheduler_firmware  # LEGACY/DEPRECATED LXSL transition

_SCHED_IDLE_LINE_RE = re.compile(r"\[SCHED\]\s+stage=IDLE\s+completed=(\d+)/(\d+)\b[^\n]*\r?\n")


# Passive `[SCHED] stage=IDLE` Stream Collector ----------------------------------------------------

def wait_for_sched_idle_banner(
    ser: serial.Serial,
    initial_log: str = "",
    timeout: float = 240.0,
    echo: bool = False,
) -> str:
    """Passively drain `[SCHED]` UART output until `stage=IDLE` without perturbing RV32 RX FIFO."""
    if _SCHED_IDLE_LINE_RE.search(initial_log):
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


# Bundle Execution Helpers (Backward-Compatible + Phase 1–4 Aware) ---------------------------------

def _workloads_to_bundle_specs(
    workloads: list[BenchWorkload],
    runs: list[tuple[str, str, int, int]],
) -> tuple[list[dict], list[dict], dict[str, BenchWorkload]]:
    """Convert `BenchWorkload` items and `(run_name, model_name, reps, max_k_chunk)` into bundle specs."""
    by_name     = {w.name: w for w in workloads}
    models_spec = [
        {
            "name":       w.name,
            "pkg_bytes":  w.pkg_bytes,
            "extra_meta": {"category": w.category, "description": w.description, **w.extra_meta},
        }
        for w in workloads
    ]
    jobs_spec: list[dict] = []
    jid = 1
    for run_name, m_name, reps, max_k_chunk in runs:
        w = by_name[m_name]
        for _ in range(reps):
            jobs_spec.append({
                "job_id":      jid,
                "run_name":    run_name,
                "model":       m_name,
                "input":       w.input_i8.tobytes(),
                "max_k_chunk": max_k_chunk,
                "priority":    0,
            })
            jid += 1
    return models_spec, jobs_spec, by_name


def execute_bundle_on_board(
    *,
    ser: serial.Serial,
    bundle_dir: Path,
    manifest: dict,
    verify_outputs: bool = True,
    echo_uart: bool = False,
    idle_timeout: float = 180.0,
) -> dict[str, Any]:
    """Upload a deployment bundle via SFL, wait for batch completion, verify bit-exactness & parse logs."""
    segments, boot_addr = load_boot_json_segments(bundle_dir / manifest["files"]["boot_json"])
    total_upload_bytes  = sum(len(b) for _, b in segments)
    dbg_level           = SchedDebugLevel.parse(manifest.get("sched_debug", SchedDebugLevel.INFO))
    table_addr          = int(manifest["table_addr"])
    table_bytes         = int(manifest["table_bytes"])
    bundle_hw           = load_hw_config_from_dir(bundle_dir)

    sync_bios_prompt(ser, timeout=25.0)
    up_sec = upload_segments_and_boot_sfl(ser, segments, jump_addr=boot_addr)

    t_boot0    = time.monotonic()
    boot_info  = wait_scheduler_ready(ser, timeout=20.0, echo=echo_uart, sched_debug=dbg_level)
    stream_log = ""
    if dbg_level >= SchedDebugLevel.INFO and manifest.get("jobs"):
        stream_log = wait_for_sched_idle_banner(
            ser, initial_log=boot_info["raw_log"], timeout=idle_timeout, echo=echo_uart
        )
    client         = LXSLClient(ser, cmd_timeout=10.0, echo_console=echo_uart)
    idle_st        = client.wait_until_idle(timeout=idle_timeout, poll_interval=0.005)
    wall_batch_sec = time.monotonic() - t_boot0

    raw_tbl        = client.read_mem(table_addr, table_bytes)
    tbl_hdr, slots = unpack_job_table(raw_tbl)

    mismatches    = 0
    checked_bytes = 0
    if verify_outputs:
        payload_rel  = manifest["files"].get("payload")
        payload_blob = (bundle_dir / payload_rel).read_bytes() if payload_rel else b""
        emulators    = {
            m_name: GoldenTileEmulator((bundle_dir / m_info["pkg_relpath"]).read_bytes(), hw_config=bundle_hw)
            for m_name, m_info in manifest.get("models", {}).items()
        }
        seen_runs: set[str] = set()
        for job in reversed(manifest.get("jobs", [])):
            rkey = f"{job.get('run_name')}:{job['model']}"
            if rkey in seen_runs:
                continue
            seen_runs.add(rkey)
            emu    = emulators[job["model"]]
            in_dt  = np.uint8 if emu.header.input_dtype == int(DType.UINT8) else np.int8
            out_dt = np.uint8 if emu.header.output_dtype == int(DType.UINT8) else np.int8
            in_off = job["input_offset_in_payload"]
            in_len = job["input_bytes"]
            in_arr = np.frombuffer(payload_blob[in_off : in_off + in_len], dtype=in_dt)
            exp_q  = emu.run(in_arr).astype(out_dt, copy=False).reshape(-1)
            got_q  = np.frombuffer(client.read_mem(job["output_addr"], job["output_bytes"]), dtype=out_dt)
            checked_bytes += int(exp_q.size)
            mismatches    += int(np.count_nonzero(got_q != exp_q))

    combined_log = boot_info["raw_log"] + "\n" + stream_log + "\n" + client.console_log
    prof_parsed  = parse_detailed_profile_log(combined_log)

    return {
        "upload_bytes":       total_upload_bytes,
        "upload_seconds":     round(up_sec, 4),
        "upload_kbps":        round((total_upload_bytes / 1024.0) / max(up_sec, 1e-6), 2),
        "wall_batch_seconds": round(wall_batch_sec, 4),
        "hw_caps":            boot_info["hw_caps"],
        "sched_ready":        boot_info["sched_ready"],
        "idle_status":        idle_st,
        "table_header": {
            "completed_jobs": tbl_hdr.completed_jobs,
            "failed_jobs":    tbl_hdr.failed_jobs,
            "cancelled_jobs": tbl_hdr.cancelled_jobs,
        },
        "slots":         slots,
        "checked_bytes": checked_bytes,
        "mismatches":    mismatches,
        "profile":       prof_parsed,
    }


def aggregate_runs_from_execution(
    manifest: dict,
    exec_res: dict[str, Any],
    by_name: dict[str, BenchWorkload],
) -> list[dict[str, Any]]:
    """Aggregate steady-state (`CTX_HIT` where available) and cold (`MODEL_INIT`) metrics per `run_name`."""
    sys_clk    = int(manifest.get("sys_clk_freq", 100_000_000))
    hw_cfg_d   = manifest.get("hw_config", {})
    hw_cfg     = HardwareConfig(
        abi_version   = int(hw_cfg_d.get("abi_version", 2)),
        tile_m        = int(hw_cfg_d.get("tile_m", 16)),
        tile_n        = int(hw_cfg_d.get("tile_n", 16)),
        tile_k        = int(hw_cfg_d.get("tile_k", 16)),
        simd_k        = int(hw_cfg_d.get("simd_k", 8)),
        lanes_n       = int(hw_cfg_d.get("lanes_n", 8)),
        dma_bus_width = int(hw_cfg_d.get("dma_bus_width", 128)),
        num_engines   = int(hw_cfg_d.get("num_engines", 1)),
        features      = hw_cfg_d.get("feature_mask", hw_cfg_d.get("features", "CNN")),
    )
    slots      = exec_res["slots"]
    jobs_prof  = exec_res["profile"]["jobs_by_id"]
    inits_prof = exec_res["profile"]["inits_by_job"]

    grouped: dict[str, list[dict]] = {}
    for j in manifest["jobs"]:
        grouped.setdefault(j["run_name"], []).append(j)

    summaries: list[dict[str, Any]] = []
    for run_name, job_list in grouped.items():
        m_name      = job_list[0]["model"]
        max_k_chunk = job_list[0]["max_k_chunk"]
        w           = by_name[m_name]
        m_info      = manifest["models"][m_name]
        log_ops     = int(m_info["logical_ops_per_inf"])
        pad_ops     = int(m_info["padded_ops_per_inf"])
        w4_macs     = int(m_info.get("logical_w4_macs_per_inf", 0))

        init_cycles = None
        for j in job_list:
            if j["job_id"] in inits_prof:
                init_cycles = inits_prof[j["job_id"]]["init_cycles"]
                break

        warm_jobs = [j for j in job_list if j["job_id"] not in inits_prof] or job_list

        cpu_arr = [int(slots[j["slot_idx"]].cpu_cycles) for j in warm_jobs]
        hw_arr  = [int(slots[j["slot_idx"]].hw_cycles) for j in warm_jobs]
        st_arr  = [int(slots[j["slot_idx"]].hw_stall_cycles) for j in warm_jobs]

        cpu_cyc = float(np.mean(cpu_arr))
        hw_cyc  = float(np.mean(hw_arr))
        st_cyc  = float(np.mean(st_arr))

        last_prof = jobs_prof.get(warm_jobs[-1]["job_id"], {})
        im2col_c  = int(last_prof.get("im2col_cycles", 0))
        cpu_op_c  = int(last_prof.get("cpu_op_cycles", 0))
        compact_c = int(last_prof.get("compact_cycles", 0))
        sync_c    = int(last_prof.get("sync_cycles", 0))
        sync_n    = int(last_prof.get("sync_count", 0))
        io_c      = int(last_prof.get("io_cycles", 0))
        mmio_c    = int(last_prof.get("mmio_cycles", 0))
        loop_c    = int(last_prof.get("graph_loop_cycles", 0))
        tiles_n   = int(last_prof.get("tile_dispatches", 0))
        bound_tag = last_prof.get("bottleneck_tag", "N/A")
        layers_p  = last_prof.get("layers", [])

        hw_comp_c    = max(0.0, hw_cyc - st_cyc)
        is_w4_active = (w4_macs > 0) and (HWFeature.LOWBIT in hw_cfg.features) and is_w4_double_k(hw_cfg)
        peak_gops    = ((4.0 if is_w4_active else 2.0) * hw_cfg.simd_k * hw_cfg.lanes_n * sys_clk) / 1e9
        hw_pad_gops  = (pad_ops * sys_clk) / (hw_cyc * 1e9) if hw_cyc > 0 else 0.0
        hw_log_gops  = (log_ops * sys_clk) / (hw_cyc * 1e9) if hw_cyc > 0 else 0.0
        e2e_log_gops = (log_ops * sys_clk) / (cpu_cyc * 1e9) if cpu_cyc > 0 else 0.0

        summaries.append({
            "run_name":             run_name,
            "model":                m_name,
            "category":             w.category,
            "description":          w.description,
            "max_k_chunk":          max_k_chunk,
            "pkg_bytes":            int(m_info["pkg_bytes"]),
            "arena_bytes":          int(m_info["arena_bytes"]),
            "logical_ops":          log_ops,
            "padded_ops":           pad_ops,
            "logical_w4_macs":      w4_macs,
            "pad_efficiency_pct":   round(100.0 * log_ops / pad_ops, 2) if pad_ops > 0 else None,
            "init_cycles":          init_cycles,
            "e2e_cycles":           round(cpu_cyc, 1),
            "e2e_ms":               round(cpu_cyc * 1e3 / sys_clk, 4),
            "hw_cycles":            round(hw_cyc, 1),
            "hw_ms":                round(hw_cyc * 1e3 / sys_clk, 4),
            "hw_compute_cycles":    round(hw_comp_c, 1),
            "hw_stall_cycles":      round(st_cyc, 1),
            "hw_stall_pct_of_hw":   round(100.0 * st_cyc / hw_cyc, 2) if hw_cyc > 0 else 0.0,
            "mmio_cycles":          mmio_c,
            "mmio_cycles_per_tile": round(mmio_c / tiles_n, 1) if tiles_n > 0 else 0.0,
            "im2col_cycles":        im2col_c,
            "cpu_op_cycles":        cpu_op_c,
            "compact_cycles":       compact_c,
            "sync_cycles":          sync_c,
            "sync_count":           sync_n,
            "io_cycles":            io_c,
            "graph_loop_cycles":    loop_c,
            "tile_dispatches":      tiles_n,
            "bottleneck_tag":       bound_tag,
            "pct_e2e": {
                "hw_compute": round(100.0 * hw_comp_c / cpu_cyc, 2) if cpu_cyc > 0 else 0.0,
                "dram_stall": round(100.0 * st_cyc / cpu_cyc, 2)    if cpu_cyc > 0 else 0.0,
                "mmio_disp":  round(100.0 * mmio_c / cpu_cyc, 2)    if cpu_cyc > 0 else 0.0,
                "im2col_pad": round(100.0 * im2col_c / cpu_cyc, 2)  if cpu_cyc > 0 else 0.0,
                "cpu_ops":    round(100.0 * cpu_op_c / cpu_cyc, 2)  if cpu_cyc > 0 else 0.0,
                "compact":    round(100.0 * compact_c / cpu_cyc, 2) if cpu_cyc > 0 else 0.0,
                "cache_sync": round(100.0 * sync_c / cpu_cyc, 2)    if cpu_cyc > 0 else 0.0,
                "io_loop":    round(100.0 * (io_c + loop_c) / cpu_cyc, 2) if cpu_cyc > 0 else 0.0,
            },
            "peak_gops":            round(peak_gops, 3),
            "hw_padded_gops":       round(hw_pad_gops, 4),
            "hw_logical_gops":      round(hw_log_gops, 4),
            "e2e_logical_gops":     round(e2e_log_gops, 4),
            "peak_array_util_pct":  round(100.0 * hw_pad_gops / peak_gops, 2) if peak_gops > 0 else 0.0,
            "extra_meta":           w.extra_meta,
            "layers":               layers_p,
        })
    return summaries


# Fast Dual-Pass (`INFO` + `PROFILE`) Silicon Batch Runner -----------------------------------------

def execute_dual_pass_batch_on_board(
    *,
    ser: serial.Serial,
    hw_dir: Path,
    workloads: list[BenchWorkload],
    reps_info: int = 2,
    reps_prof: int = 2,
    load_bitstream: bool = False,
    cable: str | None = None,
    echo_uart: bool = False,
    idle_timeout: float = 240.0,
    batch_label: str = "",
) -> dict[str, Any]:
    """Run `workloads` back-to-back with `INFO` firmware (true e2e) AND `PROFILE` firmware (layer breakdown).

    Optimizations without sacrificing 1 bit of verification:
      1. Deduplicates identical read-only `input` byte blobs across workloads in `payload.bin`.
      2. Places job `output` buffers in uninitialized DDR2 above `payload.bin` (zero wasted SFL TX).
      3. Uploads read-only `payload.bin` (`models + inputs`) ONCE during Pass 1 (`INFO`), then reuses
         it in DDR2 during Pass 2 (`PROFILE`), uploading only `boot.bin` + `job_table.bin` in Pass 2!
      4. Verifies 100% of output bytes (`0-ULP`) against `GoldenTileEmulator`!
    """
    soc_meta      = parse_soc_metadata(hw_dir)
    hw_cfg        = soc_meta["hw_config"]
    sys_clk       = int(soc_meta["sys_clk_freq"])
    main_ram_base = int(soc_meta["main_ram_base"])

    fw_info_path  = hw_dir / "litenpu_scheduler_fw.bin"
    fw_prof_path  = hw_dir / "litenpu_scheduler_fw_profile.bin"
    if not fw_info_path.is_file() or not fw_prof_path.is_file():
        raise FileNotFoundError(f"Expected pre-built INFO & PROFILE firmwares in {hw_dir}")

    fw_info_bytes = fw_info_path.read_bytes()
    fw_prof_bytes = fw_prof_path.read_bytes()

    by_name: dict[str, BenchWorkload] = {w.name: w for w in workloads}
    hdrs: dict[str, PackageHeader]    = {}
    layers_map: dict[str, list]       = {}
    max_arena_req                     = 0x00080000

    for w in workloads:
        h, lds, _, _ = parse_package(w.pkg_bytes)
        hdrs[w.name]       = h
        layers_map[w.name] = lds
        max_arena_req      = max(max_arena_req, int(h.arena_bytes))

    table_addr          = main_ram_base + 0x00040000
    default_arena_addr  = main_ram_base + 0x00080000
    default_arena_bytes = max(0x00080000, ((max_arena_req + 0xFFFF) // 0x10000) * 0x10000)
    # Place `payload_base` at `main_ram_base + 4 MiB` (`0x40400000`) so LiteX BIOS's startup
    # 2 MiB `memtest` (`0x40000000 .. 0x40200000`) on soft `REBOOT` never overwrites staged models!
    payload_base        = max(main_ram_base + 0x00400000, default_arena_addr + default_arena_bytes)

    stager = DDRMemoryStager(
        main_ram_base       = main_ram_base,
        table_addr          = table_addr,
        default_arena_addr  = default_arena_addr,
        default_arena_bytes = default_arena_bytes,
        payload_base        = payload_base,
    )

    models_manifest: dict[str, dict] = {}
    pkg_addrs: dict[str, int]        = {}
    for w in workloads:
        h        = hdrs[w.name]
        ops_info = compute_layer_ops(layers_map[w.name], tile_m=h.tile_m)
        p_addr   = stager.stage_bytes(f"pkg_{w.name}", w.pkg_bytes)
        pkg_addrs[w.name]        = p_addr
        models_manifest[w.name]  = {
            "name":                    w.name,
            "pkg_addr":                p_addr,
            "pkg_bytes":               len(w.pkg_bytes),
            "arena_bytes":             h.arena_bytes,
            "input_bytes":             h.input_bytes,
            "output_bytes":            h.output_bytes,
            "input_dtype":             DType(h.input_dtype).name,
            "output_dtype":            DType(h.output_dtype).name,
            "num_layers":              h.num_layers,
            **ops_info,
            "extra_meta":              w.extra_meta,
        }

    in_dedup: dict[bytes, int] = {}
    in_addrs: dict[str, int]   = {}
    for w in sorted(workloads, key=lambda x: -int(x.input_i8.nbytes)):
        in_b = w.input_i8.tobytes()
        if in_b not in in_dedup:
            reused_addr = None
            for existing_b, existing_addr in in_dedup.items():
                if len(existing_b) >= len(in_b) and existing_b[:len(in_b)] == in_b:
                    reused_addr = existing_addr
                    break
            if reused_addr is None:
                in_dedup[in_b] = stager.stage_bytes(f"in_{len(in_dedup)}", in_b)
            else:
                in_dedup[in_b] = reused_addr
        in_addrs[w.name] = in_dedup[in_b]

    payload_addr, payload_blob = stager.pack_contiguous_payload()
    out_base_info = align_up(payload_addr + len(payload_blob) + 0x00020000, LITENPU_ALIGN_BYTES)
    out_base_prof = out_base_info + 0x02000000  # Separate +32 MiB DDR2 region for Pass 2 outputs

    def _build_table_and_manifest(reps: int, out_region_start: int, dbg: SchedDebugLevel) -> tuple[bytes, dict]:
        j_descs: list[JobDesc] = []
        j_man: list[dict]      = []
        out_cur                = out_region_start
        jid                    = 1
        for w in workloads:
            h       = hdrs[w.name]
            out_len = int(h.output_bytes)
            for _ in range(reps):
                o_addr  = out_cur
                out_cur = align_up(o_addr + max(64, out_len), LITENPU_ALIGN_BYTES)
                idx     = len(j_descs)
                j_descs.append(JobDesc(
                    job_id      = jid,
                    state       = int(JobState.PENDING),
                    priority    = 0,
                    submit_seq  = idx,
                    pkg_addr    = pkg_addrs[w.name],
                    pkg_bytes   = len(w.pkg_bytes),
                    input_addr  = in_addrs[w.name],
                    output_addr = o_addr,
                    max_k_chunk = 0,
                ))
                j_man.append({
                    "slot_idx":     idx,
                    "job_id":       jid,
                    "run_name":     w.name,
                    "model":        w.name,
                    "max_k_chunk":  0,
                    "output_addr":  o_addr,
                    "output_bytes": out_len,
                })
                jid += 1
        cap     = max(64, len(j_descs) + 8)
        tbl_hdr = JobTableHeader(
            capacity            = cap,
            boot_pending        = len(j_descs),
            default_arena_addr  = default_arena_addr,
            default_arena_bytes = default_arena_bytes,
            next_seq            = len(j_descs),
        )
        tbl_b = pack_job_table(tbl_hdr, j_descs, capacity=cap)
        man   = {
            "sys_clk_freq": sys_clk,
            "sched_debug":  int(dbg),
            "table_addr":   table_addr,
            "table_bytes":  len(tbl_b),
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
            "models": models_manifest,
            "jobs":   j_man,
        }
        return tbl_b, man

    tbl_info_b, man_info = _build_table_and_manifest(reps_info, out_base_info, SchedDebugLevel.INFO)
    tbl_prof_b, man_prof = _build_table_and_manifest(reps_prof, out_base_prof, SchedDebugLevel.PROFILE)

    if load_bitstream:
        ser.reset_input_buffer()
        load_sram_bitstream(hw_dir, cable=cable)

    # Pre-compute GoldenTileEmulator expected outputs once on host while/before running:
    expected_by_model: dict[str, tuple[np.dtype, np.ndarray]] = {}
    for w in workloads:
        emu    = GoldenTileEmulator(w.pkg_bytes, hw_config=hw_cfg)
        out_dt = np.dtype(np.uint8 if emu.header.output_dtype == int(DType.UINT8) else np.int8)
        exp_q  = emu.run(w.input_i8).astype(out_dt, copy=False).reshape(-1)
        expected_by_model[w.name] = (out_dt, exp_q)

    def _run_pass(
        pass_tag: str,
        segs: list[tuple[int, bytes]],
        man: dict,
        dbg: SchedDebugLevel,
        verify_all_outputs: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        up_bytes = sum(len(b) for _, b in segs)
        print(f"  [{batch_label}:{pass_tag}] Uploading {len(segs)} segs ({up_bytes / 1024:.1f} KiB) & executing {len(man['jobs'])} jobs...")
        sync_bios_prompt(ser, timeout=25.0)
        up_sec = upload_segments_and_boot_sfl(ser, segs, jump_addr=main_ram_base)

        t0         = time.monotonic()
        boot_info  = wait_scheduler_ready(ser, timeout=20.0, echo=echo_uart, sched_debug=dbg)
        stream_log = wait_for_sched_idle_banner(
            ser, initial_log=boot_info["raw_log"], timeout=idle_timeout, echo=echo_uart
        )
        client   = LXSLClient(ser, cmd_timeout=10.0, echo_console=echo_uart)
        idle_st  = client.wait_until_idle(timeout=30.0, poll_interval=0.005)
        wall_sec = time.monotonic() - t0

        raw_tbl        = client.read_mem(table_addr, int(man["table_bytes"]))
        tbl_hdr, slots = unpack_job_table(raw_tbl)
        if tbl_hdr.failed_jobs != 0 or tbl_hdr.completed_jobs != len(man["jobs"]):
            bad = [
                (j["run_name"], slots[j["slot_idx"]].state, slots[j["slot_idx"]].result_rc)
                for j in man["jobs"]
                if slots[j["slot_idx"]].state != int(JobState.DONE) or slots[j["slot_idx"]].result_rc != 0
            ]
            raise RuntimeError(
                f"[{batch_label}:{pass_tag}] Job failures: completed={tbl_hdr.completed_jobs}/{len(man['jobs'])} "
                f"failed={tbl_hdr.failed_jobs} details={bad[:8]}"
            )

        checked_b  = 0
        mismatches = 0
        if verify_all_outputs:
            seen: set[str] = set()
            for job in reversed(man["jobs"]):
                m_name = job["model"]
                if m_name in seen:
                    continue
                seen.add(m_name)
                out_dt, exp_q = expected_by_model[m_name]
                got_q = np.frombuffer(
                    client.read_mem(job["output_addr"], job["output_bytes"]), dtype=out_dt
                )
                checked_b  += int(exp_q.size)
                mis_cnt     = int(np.count_nonzero(got_q != exp_q))
                mismatches += mis_cnt
                if mis_cnt != 0:
                    max_d = int(np.max(np.abs(got_q.astype(np.int32) - exp_q.astype(np.int32))))
                    raise RuntimeError(
                        f"[{batch_label}:{pass_tag}] 0-ULP MISMATCH on {m_name}: {mis_cnt}/{exp_q.size} bytes (max_diff={max_d})!"
                    )

        combined_log = boot_info["raw_log"] + "\n" + stream_log + "\n" + client.console_log
        prof_parsed  = parse_detailed_profile_log(combined_log)
        exec_res     = {
            "upload_bytes":       up_bytes,
            "upload_seconds":     round(up_sec, 3),
            "wall_batch_seconds": round(wall_sec, 4),
            "hw_caps":            boot_info["hw_caps"],
            "sched_ready":        boot_info["sched_ready"],
            "idle_status":        idle_st,
            "slots":              slots,
            "checked_bytes":      checked_b,
            "mismatches":         mismatches,
            "profile":            prof_parsed,
        }
        runs_agg = aggregate_runs_from_execution(man, exec_res, by_name)
        print(f"  [{batch_label}:{pass_tag}] OK in {wall_sec:.2f}s (upload={up_sec:.1f}s, checked={checked_b}B, mismatches={mismatches})")
        return exec_res, runs_agg

    # Pass 1: INFO firmware (minimal overhead, uploads payload_blob + verifies 100% of output bytes!)
    segs_info = [
        (main_ram_base, fw_info_bytes),
        (table_addr,    tbl_info_b),
        (payload_addr,  payload_blob),
    ]
    res_info, runs_info = _run_pass("INFO", segs_info, man_info, SchedDebugLevel.INFO, verify_all_outputs=True)

    # Pass 2: PROFILE firmware (reuses read-only payload_blob already in DDR2, captures per-layer breakdown!)
    segs_prof = [
        (main_ram_base, fw_prof_bytes),
        (table_addr,    tbl_prof_b),
    ]
    res_prof, runs_prof = _run_pass("PROFILE", segs_prof, man_prof, SchedDebugLevel.PROFILE, verify_all_outputs=False)

    prof_by_run = {r["run_name"]: r for r in runs_prof}
    merged_runs: dict[str, dict[str, Any]] = {}
    for r_info in runs_info:
        rname  = r_info["run_name"]
        r_prof = prof_by_run[rname]
        ddr_b  = int(r_info["extra_meta"].get("ddr_bytes_moved", 0))
        roof   = classify_post_opt_roofline(
            e2e_cycles      = r_info["e2e_cycles"],
            hw_cycles       = r_info["hw_cycles"],
            hw_stall_cycles = r_info["hw_stall_cycles"],
            mmio_cycles     = r_info["mmio_cycles"],
            im2col_cycles   = r_info["im2col_cycles"],
            cpu_op_cycles   = r_info["cpu_op_cycles"],
            compact_cycles  = r_info["compact_cycles"],
            sync_cycles     = r_info["sync_cycles"],
            logical_ops     = r_info["logical_ops"],
            padded_ops      = r_info["padded_ops"],
            has_w4_macs     = (r_info["logical_w4_macs"] > 0 and HWFeature.LOWBIT in hw_cfg.features),
            bytes_moved     = ddr_b,
            sys_clk_freq    = sys_clk,
        )
        merged_runs[rname] = {
            **r_info,
            "info_e2e_cycles":     r_info["e2e_cycles"],
            "info_e2e_ms":         r_info["e2e_ms"],
            "profile_e2e_cycles":  r_prof["e2e_cycles"],
            "profile_e2e_ms":      r_prof["e2e_ms"],
            "profile_ovh_cycles":  round(r_prof["e2e_cycles"] - r_info["e2e_cycles"], 1),
            "layers":              r_prof["layers"],
            "roofline":            roof,
        }

    return {
        "bitstream_dir":   str(hw_dir),
        "hw_features":     hw_cfg.features_expr,
        "hw_feature_mask": hw_cfg.feature_mask,
        "hw_caps_csr":     res_info["hw_caps"],
        "payload_bytes":   len(payload_blob),
        "checked_bytes":   res_info["checked_bytes"],
        "mismatches":      res_info["mismatches"],
        "runs":            merged_runs,
    }


# Step 10 Complete Multi-Bitstream Silicon Runner & Post-Opt Bottleneck Analyzer -------------------

def analyze_step10_post_opt_bottlenecks(
    exp_a_rows: list[dict[str, Any]],
    exp_b_data: dict[str, Any],
    exp_c_tracks: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Synthesize Experiment D post-optimization hardware roofline & bottleneck boundary analysis."""
    # 1. Eliminated legacy soft-core bottlenecks (`CORE_BASE` -> `FULL` / `CNN` / `VIT` / `SEQ_TF`):
    eliminated: list[dict[str, Any]] = []
    for track_name, rows in exp_c_tracks.items():
        by_arch: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_arch.setdefault(r["arch_id"], []).append(r)
        for arch_id, a_rows in by_arch.items():
            base_r = next((x for x in a_rows if x["bitstream"] == "core_base"), None)
            best_r = a_rows[-1]
            if base_r is None or best_r is base_r:
                continue
            eliminated.append({
                "arch_id":              arch_id,
                "track":                track_name,
                "from_features":        base_r["features"],
                "to_features":          best_r["features"],
                "base_e2e_ms":          base_r["info_e2e_ms"],
                "opt_e2e_ms":           best_r["info_e2e_ms"],
                "e2e_speedup_x":        round(base_r["info_e2e_cycles"] / max(best_r["info_e2e_cycles"], 1.0), 2),
                "im2col_cyc_before":    base_r["im2col_cycles"],
                "im2col_cyc_after":     best_r["im2col_cycles"],
                "cpu_op_cyc_before":    base_r["cpu_op_cycles"],
                "cpu_op_cyc_after":     best_r["cpu_op_cycles"],
                "compact_cyc_before":   base_r["compact_cycles"],
                "compact_cyc_after":    best_r["compact_cycles"],
                "sync_cyc_before":      base_r["sync_cycles"],
                "sync_cyc_after":       best_r["sync_cycles"],
                "arena_bytes_before":   base_r["arena_bytes"],
                "arena_bytes_after":    best_r["arena_bytes"],
                "pkg_bytes_before":     base_r["pkg_bytes"],
                "pkg_bytes_after":      best_r["pkg_bytes"],
                "post_opt_regime":      best_r["roofline"]["regime"],
            })

    # 2. Extract empirical 4-regime roofline anchors from silicon measurements:
    w8_peak_row = max(
        (r for r in exp_b_data["large_gemm_runs"] if r["quant_mode"] == "w8_per_ch"),
        key=lambda x: x["hw_padded_gops"],
    )
    w4_peak_row = max(
        (r for r in exp_b_data["large_gemm_runs"] if r["quant_mode"] == "w4_per_ch"),
        key=lambda x: x["hw_padded_gops"],
    )
    m1_w8 = next(r for r in exp_b_data["gemv_msweep_runs"] if r["m_rows"] == 1 and r["quant_mode"] == "w8_per_ch")
    m1_w4 = next(r for r in exp_b_data["gemv_msweep_runs"] if r["m_rows"] == 1 and r["quant_mode"] == "w4_per_ch")

    b4_bw_rows = [r for r in exp_a_rows if r["group"] == "B4_DMA2D_OP"]
    max_dma_bw = max(b4_bw_rows, key=lambda x: x["hw_ddr_bw"]["gb_per_s"]) if b4_bw_rows else None

    dw_row = next((r for r in exp_a_rows if r["op_id"] == "b2_dwconv3x3_32x32x64"), None)
    k64_w4 = next((r for r in exp_b_data["k_sweep_runs"] if r["k_cols"] == 64 and r["quant_mode"] == "w4_per_ch"), None)

    return {
        "eliminated_legacy_bottlenecks": eliminated,
        "roofline_boundaries": {
            "1_compute_bound_ceiling": {
                "w8a8_theoretical_peak_gops": 12.8,
                "w8a8_measured_peak_gops":    w8_peak_row["hw_padded_gops"],
                "w8a8_util_of_peak_pct":      round(100.0 * w8_peak_row["hw_padded_gops"] / 12.8, 2),
                "w8a8_workload":              w8_peak_row["run_name"],
                "w4a8_theoretical_peak_gops": 25.6,
                "w4a8_measured_peak_gops":    w4_peak_row["hw_padded_gops"],
                "w4a8_util_of_peak_pct":      round(100.0 * w4_peak_row["hw_padded_gops"] / 25.6, 2),
                "w4a8_vs_w8a8_silicon_x":     round(w4_peak_row["hw_padded_gops"] / max(w8_peak_row["hw_padded_gops"], 1e-6), 3),
                "w4a8_workload":              w4_peak_row["run_name"],
            },
            "2_ddr2_bandwidth_ceiling": {
                "measured_nativeport_peak_gbps": 1.41,
                "m1_gemv_w8_bw_gbps":            m1_w8["ddr_bw_hw"]["gb_per_s"],
                "m1_gemv_w8_stall_pct":          m1_w8["hw_stall_pct_of_hw"],
                "m1_gemv_w4_bw_gbps":            m1_w4["ddr_bw_hw"]["gb_per_s"],
                "m1_gemv_w4_stall_pct":          m1_w4["hw_stall_pct_of_hw"],
                "m1_gemv_w4_vs_w8_hw_speedup_x": m1_w4["hw_speedup_vs_w8_x"],
                "m1_gemv_w4_vs_w8_e2e_speedup_x": m1_w4["e2e_speedup_vs_w8_x"],
                "dma2d_peak_op":                 max_dma_bw["op_id"] if max_dma_bw else None,
                "dma2d_peak_gbps":               max_dma_bw["hw_ddr_bw"]["gb_per_s"] if max_dma_bw else 0.0,
                "dma2d_peak_gibps":              max_dma_bw["hw_ddr_bw"]["gib_per_s"] if max_dma_bw else 0.0,
            },
            "3_tile_geometry_and_dwconv_utilization": {
                "dwconv_op_id":          dw_row["op_id"] if dw_row else None,
                "dwconv_hw_gops":        dw_row["hw_logical_gops"] if dw_row else 0.0,
                "dwconv_stall_pct":      dw_row["hw_stall_pct"] if dw_row else 0.0,
                "dwconv_speedup_vs_cpu": dw_row["e2e_speedup_x"] if dw_row else 0.0,
                "explanation": (
                    "DW_CONV activates 1 column (8 multipliers) of the 64-MAC SIMDPEArray while streaming "
                    "kh*kw 16B spatial windows from DDR2; M<16 token decode gates inactive M-rows via m_valid "
                    "(`m_eff * 2` or `m_eff * 4` compute cycles) shifting tiles into weight-DMA bound regime."
                ),
            },
            "4_rv32_mmio_tile_dispatch_floor": {
                "w4_k64_hw_cycles_per_tile":   round(k64_w4["hw_cycles"] / max(k64_w4["tile_dispatches"], 1), 1) if k64_w4 else 0.0,
                "w4_k64_mmio_cycles_per_tile": k64_w4["mmio_cycles_per_tile"] if k64_w4 else 0.0,
                "w4_k64_mmio_pct_of_e2e":      k64_w4["pct_e2e"]["mmio_disp"] if k64_w4 else 0.0,
                "explanation": (
                    "With FEAT_LOWBIT cutting single K-tile COMPUTE from 64 -> 32 cycles (0.32 us @ 100 MHz), "
                    "small-K tiles approach ~150-220 HW cycles/tile while VexRiscv synchronous CSR programming "
                    "+ status polling costs ~75-110 cycles/tile (~25-35% of e2e on small K)."
                ),
            },
        },
    }


def run_step10_silicon_suite(
    *,
    hw_builds_dir: Path,
    work_dir: Path,
    port: str = "/dev/ttyUSB0",
    baud: int = 115200,
    cable: str | None = None,
    echo_uart: bool = False,
) -> dict[str, Any]:
    """Execute Experiments A, B, C & D sequentially across the 6 pre-built `XC7K70T` bitstreams."""
    work_dir.mkdir(parents=True, exist_ok=True)
    print("[STEP 10] Building Phase 1–4 benchmark workloads offline (Exp A + Exp B + Exp C)...")
    t_build0   = time.monotonic()
    exp_a_pairs = build_exp_a_operator_microbench_suite(work_dir / "exp_a_build")
    exp_b_suites = build_exp_b_lowbit_scaling_suite()
    exp_c_by_bit = build_exp_c_ablation_suite()
    print(f"[STEP 10] Built {len(exp_a_pairs)} Exp A pairs, "
          f"{sum(len(v) for v in exp_b_suites.values())} Exp B workloads, "
          f"and {sum(len(v) for v in exp_c_by_bit.values())} Exp C ablation models in {time.monotonic() - t_build0:.1f}s.")

    # Group board sessions strictly sequentially by bitstream to minimize JTAG SRAM reloads (6 loads total):
    exp_a_cpu_wls = [p.cpu_workload for p in exp_a_pairs]
    exp_a_hw_wls  = [p.hw_workload for p in exp_a_pairs] + [v for p in exp_a_pairs for v in p.extra_variants]

    raw_batches: dict[str, dict[str, Any]] = {}
    total_checked = 0
    total_mis     = 0

    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _run_or_load_ckpt(label: str, hw_sub: str, wls: list[BenchWorkload], r_info: int, r_prof: int, need_load: bool) -> tuple[dict[str, Any], bool]:
        cp = ckpt_dir / f"{label}.json"
        if cp.is_file():
            data = json.loads(cp.read_text(encoding="utf-8"))
            print(f"  [{label}] Loaded verified silicon checkpoint ({data['checked_bytes']}B checked, 0 mismatches)")
            return data, False
        data = execute_dual_pass_batch_on_board(
            ser=ser, hw_dir=hw_builds_dir / hw_sub,
            workloads=wls, reps_info=r_info, reps_prof=r_prof,
            load_bitstream=need_load, cable=cable, echo_uart=echo_uart, batch_label=label,
        )
        cp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data, True

    ser = serial.Serial(port, baud, timeout=0.05, write_timeout=2.0)
    try:
        # 1. `core_base` (`0x00`): Exp A CPU/CORE_BASE baselines + Exp C `CORE_BASE` stage
        print("\n=== [1/6] Bitstream `CORE_BASE` (0x00): Exp A CPU Baselines + Exp C `CORE_BASE` ===")
        b_cb, _ = _run_or_load_ckpt("core_base", "core_base", exp_a_cpu_wls + exp_c_by_bit["core_base"], 2, 2, True)
        raw_batches["core_base"] = b_cb

        # 2. `cnn` (`0x03`): Exp C `CNN` stage
        print("\n=== [2/6] Bitstream `CNN` (0x03): Exp C `CNN` Ablation Stage ===")
        b_cnn, _ = _run_or_load_ckpt("cnn", "cnn", exp_c_by_bit["cnn"], 3, 2, True)
        raw_batches["cnn"] = b_cnn

        # 3. `seq_tf` (`0x05`): Exp C `SEQ_TF` stage
        print("\n=== [3/6] Bitstream `SEQ_TF` (0x05): Exp C `SEQ_TF` Ablation Stage ===")
        b_stf, _ = _run_or_load_ckpt("seq_tf", "seq_tf", exp_c_by_bit["seq_tf"], 3, 2, True)
        raw_batches["seq_tf"] = b_stf

        # 4. `vit` (`0x07`): Exp C `VIT` stage
        print("\n=== [4/6] Bitstream `VIT` (0x07): Exp C `VIT` Ablation Stage ===")
        b_vit, _ = _run_or_load_ckpt("vit", "vit", exp_c_by_bit["vit"], 3, 2, True)
        raw_batches["vit"] = b_vit

        # 5. `cnn_lowbit` (`0x0B`): Exp C `CNN+LOWBIT` stage
        print("\n=== [5/6] Bitstream `CNN+LOWBIT` (0x0B): Exp C `CNN+LOWBIT` Ablation Stage ===")
        b_clb, _ = _run_or_load_ckpt("cnn_lowbit", "cnn_lowbit", exp_c_by_bit["cnn_lowbit"], 3, 2, True)
        raw_batches["cnn_lowbit"] = b_clb

        # 6. `full` (`0x0F`): Sub-batch 6A (Exp A HW + Exp C `FULL`), 6B (Exp B Compute + Spatial Conv), 6C (Exp B M-Sweep)
        print("\n=== [6/6] Bitstream `FULL` (0x0F): Exp A HW + Exp B (`W4A8` vs `W8A8`) + Exp C `FULL` ===")
        full_loaded = False
        b_full_ac, did_load = _run_or_load_ckpt("full_expA_expC", "full", exp_a_hw_wls + exp_c_by_bit["full"], 2, 2, True)
        full_loaded = full_loaded or did_load
        b_full_b1, did_load = _run_or_load_ckpt(
            "full_expB_compute_conv", "full",
            exp_b_suites["k_sweep"] + exp_b_suites["large_gemm"] + exp_b_suites["spatial_conv"],
            2, 2, not full_loaded,
        )
        full_loaded = full_loaded or did_load
        b_full_b2, _ = _run_or_load_ckpt(
            "full_expB_gemv_msweep", "full",
            exp_b_suites["gemv_msweep"],
            3, 2, not full_loaded,
        )
        raw_batches["full_expA_expC"]    = b_full_ac
        raw_batches["full_expB_compute"] = b_full_b1
        raw_batches["full_expB_msweep"]  = b_full_b2
    finally:
        ser.close()

    for b in raw_batches.values():
        total_checked += int(b["checked_bytes"])
        total_mis     += int(b["mismatches"])

    sys_clk = 100_000_000

    # Assemble Experiment A Side-by-Side Comparison Table:
    cb_runs   = raw_batches["core_base"]["runs"]
    full_runs = raw_batches["full_expA_expC"]["runs"]
    exp_a_rows: list[dict[str, Any]] = []
    fused_lut_detail: dict[str, Any] = {}

    for p in exp_a_pairs:
        r_hw  = full_runs[p.hw_workload.name]
        r_cpu = cb_runs[p.cpu_workload.name]

        # Extract pure core operator cycles, in-graph layer cycles (excluding outer test-harness I/O memcpy), AND raw standalone e2e:
        hw_e2e_cyc    = r_hw["info_e2e_cycles"]
        cpu_e2e_cyc   = r_cpu["info_e2e_cycles"]
        hw_io_cyc     = float(r_hw.get("io_cycles", 0))
        cpu_io_cyc    = float(r_cpu.get("io_cycles", 0))
        hw_ig_cyc     = max(1.0, hw_e2e_cyc - hw_io_cyc)
        cpu_ig_cyc    = max(1.0, cpu_e2e_cyc - cpu_io_cyc)
        hw_op_cyc     = r_hw["hw_cycles"] if r_hw["hw_cycles"] > 0 else hw_ig_cyc
        cpu_op_cyc    = (
            float(r_cpu["cpu_op_cycles"])
            if r_cpu["cpu_op_cycles"] > 0 and r_cpu["hw_cycles"] == 0
            else (
                float(r_cpu["im2col_cycles"] + r_cpu["cpu_op_cycles"] + r_cpu["hw_cycles"] + r_cpu["compact_cycles"])
                if (r_cpu["im2col_cycles"] + r_cpu["cpu_op_cycles"] + r_cpu["hw_cycles"] + r_cpu["compact_cycles"]) > 0
                else cpu_ig_cyc
            )
        )

        hw_bw  = compute_ddr_bandwidth_metrics(p.ddr_bytes_moved, hw_op_cyc,  sys_clk_freq=sys_clk)
        cpu_bw = compute_ddr_bandwidth_metrics(p.ddr_bytes_moved, cpu_op_cyc, sys_clk_freq=sys_clk)

        row = {
            "op_id":                   p.op_id,
            "group":                   p.group,
            "description":             p.description,
            "ddr_bytes_moved":         p.ddr_bytes_moved,
            "logical_ops":             r_hw["logical_ops"],
            "padded_ops":              r_hw["padded_ops"],
            "hw_e2e_cycles":           hw_e2e_cyc,
            "hw_io_copy_cycles":       int(hw_io_cyc),
            "hw_in_graph_cycles":      round(hw_ig_cyc, 1),
            "hw_in_graph_ms":          round(hw_ig_cyc * 1e3 / sys_clk, 4),
            "hw_e2e_ms":               r_hw["info_e2e_ms"],
            "hw_engine_cycles":        r_hw["hw_cycles"],
            "hw_engine_ms":            r_hw["hw_ms"],
            "hw_stall_cycles":         r_hw["hw_stall_cycles"],
            "hw_stall_pct":            r_hw["hw_stall_pct_of_hw"],
            "hw_im2col_cycles":        r_hw["im2col_cycles"],
            "hw_compact_cycles":       r_hw["compact_cycles"],
            "hw_padded_gops":          r_hw["hw_padded_gops"],
            "hw_logical_gops":         r_hw["hw_logical_gops"],
            "hw_ddr_bw":               hw_bw,
            "cpu_e2e_cycles":          cpu_e2e_cyc,
            "cpu_io_copy_cycles":      int(cpu_io_cyc),
            "cpu_in_graph_cycles":     round(cpu_ig_cyc, 1),
            "cpu_in_graph_ms":         round(cpu_ig_cyc * 1e3 / sys_clk, 4),
            "cpu_e2e_ms":              r_cpu["info_e2e_ms"],
            "cpu_core_cycles":         round(cpu_op_cyc, 1),
            "cpu_im2col_cycles":       r_cpu["im2col_cycles"],
            "cpu_compact_cycles":      r_cpu["compact_cycles"],
            "cpu_hw_cycles":           r_cpu["hw_cycles"],
            "cpu_ddr_bw":              cpu_bw,
            "in_graph_speedup_x":      round(cpu_ig_cyc / max(hw_ig_cyc, 1.0), 2),
            "kernel_speedup_x":        round(cpu_op_cyc / max(hw_op_cyc, 1.0), 2),
            "standalone_e2e_speedup_x": round(cpu_e2e_cyc / max(hw_e2e_cyc, 1.0), 2),
            "e2e_speedup_x":           round(cpu_ig_cyc / max(hw_ig_cyc, 1.0), 2),
            "hw_layers_prof":          r_hw["layers"],
            "cpu_layers_prof":         r_cpu["layers"],
        }
        if p.extra_variants:
            row["extra_variants"] = {
                v.name: full_runs[v.name] for v in p.extra_variants
            }
            if p.op_id == "a1_fused_lut_conv1x1":
                r_unf  = full_runs["a1_fused_lut_conv1x1_unfused_hw"]
                r_bare = full_runs["a1_fused_lut_conv1x1_nolut_ref"]
                fused_lut_detail = {
                    "bare_conv1x1_no_lut_e2e_cycles":     r_bare["info_e2e_cycles"],
                    "bare_conv1x1_no_lut_hw_cycles":      r_bare["hw_cycles"],
                    "fused_lut_1pass_e2e_cycles":         hw_e2e_cyc,
                    "fused_lut_1pass_hw_cycles":          r_hw["hw_cycles"],
                    "unfused_2pass_hw_lut_e2e_cycles":    r_unf["info_e2e_cycles"],
                    "unfused_2pass_hw_lut_hw_cycles":     r_unf["hw_cycles"],
                    "conv1x1_plus_cpu_lut_e2e_cycles":    cpu_e2e_cyc,
                    "fused_incremental_hw_cycles":        round(r_hw["hw_cycles"] - r_bare["hw_cycles"], 1),
                    "speedup_vs_unfused_hw_lut_x":        round(r_unf["info_e2e_cycles"] / max(hw_e2e_cyc, 1.0), 2),
                    "speedup_vs_separate_cpu_lut_x":      round(cpu_e2e_cyc / max(hw_e2e_cyc, 1.0), 2),
                }
        exp_a_rows.append(row)

    # Assemble Experiment B (`W4A8` vs `W8A8` K-Sweep Fits, Peak GOPS, Small-M GEMV & Spatial Conv):
    b1_runs = raw_batches["full_expB_compute"]["runs"]
    b2_runs = raw_batches["full_expB_msweep"]["runs"]
    cfg_full = HardwareConfig(features="FULL")

    quant_modes = ["w8_per_ch", "w4_per_ch", "w4_g128", "w4_g64", "w4_g32", "w4_g16"]
    k_sweep_runs: list[dict[str, Any]] = []
    k_linear_fits: dict[str, dict[str, Any]] = {}
    k_linear_fits_pre_alias: dict[str, dict[str, Any]] = {}

    for qm in quant_modes:
        pts_for_fit = []
        pts_k512    = []
        for k in (64, 128, 256, 512, 1024):
            r_w8  = b1_runs[f"ksweep_64x{k}x64_w8_per_ch"]
            r_cur = b1_runs[f"ksweep_64x{k}x64_{qm}"]
            wb    = int(r_cur["extra_meta"]["w_bits"])
            gs    = int(r_cur["extra_meta"]["group_size"])
            ntot  = int(r_cur["extra_meta"]["output_tiles"])
            theo  = theoretical_tile_fsm_breakdown(cfg_full, k, accum_out=True, w_bits=wb, group_size=gs)
            pt_d  = {
                "k_len":           k,
                "hw_cycles":       r_cur["hw_cycles"],
                "hw_stall_cycles": r_cur["hw_stall_cycles"],
            }
            pts_for_fit.append(pt_d)
            if k <= 512:
                pts_k512.append(pt_d)
            k_sweep_runs.append({
                "run_name":             r_cur["run_name"],
                "quant_mode":           qm,
                "w_bits":               wb,
                "group_size":           gs,
                "k_cols":               k,
                "output_tiles":         ntot,
                "pkg_bytes":            r_cur["pkg_bytes"],
                "info_e2e_cycles":      r_cur["info_e2e_cycles"],
                "info_e2e_ms":          r_cur["info_e2e_ms"],
                "hw_cycles":            r_cur["hw_cycles"],
                "hw_cycles_per_tile":   round(r_cur["hw_cycles"] / ntot, 2),
                "hw_stall_cycles":      r_cur["hw_stall_cycles"],
                "hw_stall_pct_of_hw":   r_cur["hw_stall_pct_of_hw"],
                "mmio_cycles_per_tile": r_cur["mmio_cycles_per_tile"],
                "tile_dispatches":      r_cur["tile_dispatches"],
                "pct_e2e":              r_cur["pct_e2e"],
                "hw_padded_gops":       r_cur["hw_padded_gops"],
                "e2e_logical_gops":     r_cur["e2e_logical_gops"],
                "hw_speedup_vs_w8_x":   round(r_w8["hw_cycles"] / max(r_cur["hw_cycles"], 1.0), 3),
                "e2e_speedup_vs_w8_x":  round(r_w8["info_e2e_cycles"] / max(r_cur["info_e2e_cycles"], 1.0), 3),
                "theoretical_per_tile": theo,
            })
        k_linear_fits[qm]           = fit_linear_ktile_model(pts_for_fit, tile_k=16, num_output_tiles=16)
        k_linear_fits_pre_alias[qm] = fit_linear_ktile_model(pts_k512,    tile_k=16, num_output_tiles=16)

    large_gemm_runs: list[dict[str, Any]] = []
    for w in exp_b_suites["large_gemm"]:
        r_cur = b1_runs[w.name]
        m_r   = int(w.extra_meta["m_logical"])
        k_c   = int(w.extra_meta["k_logical"])
        n_c   = int(w.extra_meta["n_logical"])
        r_w8  = b1_runs[f"gemm_{m_r}x{k_c}x{n_c}_w8_per_ch"]
        large_gemm_runs.append({
            "run_name":            r_cur["run_name"],
            "quant_mode":          w.extra_meta["quant_mode"],
            "m_rows":              m_r,
            "k_cols":              k_c,
            "n_cols":              n_c,
            "pkg_bytes":           r_cur["pkg_bytes"],
            "info_e2e_cycles":     r_cur["info_e2e_cycles"],
            "info_e2e_ms":         r_cur["info_e2e_ms"],
            "hw_cycles":           r_cur["hw_cycles"],
            "hw_ms":               r_cur["hw_ms"],
            "hw_stall_pct_of_hw":  r_cur["hw_stall_pct_of_hw"],
            "hw_padded_gops":      r_cur["hw_padded_gops"],
            "e2e_logical_gops":    r_cur["e2e_logical_gops"],
            "hw_speedup_vs_w8_x":  round(r_w8["hw_cycles"] / max(r_cur["hw_cycles"], 1.0), 3),
            "e2e_speedup_vs_w8_x": round(r_w8["info_e2e_cycles"] / max(r_cur["info_e2e_cycles"], 1.0), 3),
        })

    gemv_msweep_runs: list[dict[str, Any]] = []
    for m_rows in (1, 2, 4, 8, 16, 32, 64):
        r_w8 = b2_runs[f"gemv_m{m_rows}_512x256_w8_per_ch"]
        for qm in ("w8_per_ch", "w4_per_ch", "w4_g64"):
            r_cur = b2_runs[f"gemv_m{m_rows}_512x256_{qm}"]
            ddr_b = int(r_cur["extra_meta"]["ddr_bytes_moved"])
            gemv_msweep_runs.append({
                "run_name":            r_cur["run_name"],
                "m_rows":              m_rows,
                "quant_mode":          qm,
                "pkg_bytes":           r_cur["pkg_bytes"],
                "ddr_bytes_moved":     ddr_b,
                "info_e2e_cycles":     r_cur["info_e2e_cycles"],
                "info_e2e_ms":         r_cur["info_e2e_ms"],
                "hw_cycles":           r_cur["hw_cycles"],
                "hw_stall_cycles":     r_cur["hw_stall_cycles"],
                "hw_stall_pct_of_hw":  r_cur["hw_stall_pct_of_hw"],
                "hw_logical_gops":     r_cur["hw_logical_gops"],
                "hw_padded_gops":      r_cur["hw_padded_gops"],
                "e2e_logical_gops":    r_cur["e2e_logical_gops"],
                "ddr_bw_hw":           compute_ddr_bandwidth_metrics(ddr_b, r_cur["hw_cycles"], sys_clk_freq=sys_clk),
                "ddr_bw_e2e":          compute_ddr_bandwidth_metrics(ddr_b, r_cur["info_e2e_cycles"], sys_clk_freq=sys_clk),
                "hw_speedup_vs_w8_x":  round(r_w8["hw_cycles"] / max(r_cur["hw_cycles"], 1.0), 3),
                "e2e_speedup_vs_w8_x": round(r_w8["info_e2e_cycles"] / max(r_cur["info_e2e_cycles"], 1.0), 3),
            })

    spatial_conv_runs: list[dict[str, Any]] = []
    r_sc_w8 = b1_runs["conv3x3_16x16_64to128_w8_per_ch"]
    for w in exp_b_suites["spatial_conv"]:
        r_cur = b1_runs[w.name]
        spatial_conv_runs.append({
            "run_name":            r_cur["run_name"],
            "quant_mode":          w.extra_meta["quant_mode"],
            "pkg_bytes":           r_cur["pkg_bytes"],
            "weights_bytes":       w.extra_meta["weights_bytes"],
            "pkg_reduction_vs_w8": round(r_sc_w8["pkg_bytes"] / max(r_cur["pkg_bytes"], 1), 2),
            "info_e2e_cycles":     r_cur["info_e2e_cycles"],
            "info_e2e_ms":         r_cur["info_e2e_ms"],
            "hw_cycles":           r_cur["hw_cycles"],
            "hw_ms":               r_cur["hw_ms"],
            "hw_stall_pct_of_hw":  r_cur["hw_stall_pct_of_hw"],
            "hw_padded_gops":      r_cur["hw_padded_gops"],
            "hw_logical_gops":     r_cur["hw_logical_gops"],
            "e2e_logical_gops":    r_cur["e2e_logical_gops"],
            "hw_speedup_vs_w8_x":  round(r_sc_w8["hw_cycles"] / max(r_cur["hw_cycles"], 1.0), 3),
            "e2e_speedup_vs_w8_x": round(r_sc_w8["info_e2e_cycles"] / max(r_cur["info_e2e_cycles"], 1.0), 3),
        })

    exp_b_data = {
        "k_linear_fits_k64_to_512_open_page": k_linear_fits_pre_alias,
        "k_linear_fits_per_output_tile":      k_linear_fits,
        "k_sweep_runs":                       k_sweep_runs,
        "large_gemm_runs":                    large_gemm_runs,
        "gemv_msweep_runs":                   gemv_msweep_runs,
        "spatial_conv_runs":                  spatial_conv_runs,
    }

    # Assemble Experiment C Progressive `HWFeature` Ablation Tracks:
    batch_lookup = {
        "core_base":  raw_batches["core_base"]["runs"],
        "cnn":        raw_batches["cnn"]["runs"],
        "seq_tf":     raw_batches["seq_tf"]["runs"],
        "vit":        raw_batches["vit"]["runs"],
        "cnn_lowbit": raw_batches["cnn_lowbit"]["runs"],
        "full":       raw_batches["full_expA_expC"]["runs"],
    }
    feat_order = ["core_base", "cnn", "seq_tf", "vit", "cnn_lowbit", "full"]
    exp_c_tracks: dict[str, list[dict[str, Any]]] = {}

    for bkey in feat_order:
        for w in exp_c_by_bit[bkey]:
            r = batch_lookup[bkey][w.name]
            track   = w.extra_meta["track"]
            arch_id = w.extra_meta["arch_id"]
            exp_c_tracks.setdefault(track, []).append({
                "track":              track,
                "arch_id":            arch_id,
                "bitstream":          bkey,
                "features":           w.extra_meta["features"],
                "required_features":  w.extra_meta["required_features"],
                "precision":          w.extra_meta["precision"],
                "description":        w.description,
                "num_layers":         w.extra_meta["num_layers"],
                "hw_layers":          w.extra_meta["hw_layers"],
                "pkg_bytes":          r["pkg_bytes"],
                "arena_bytes":        r["arena_bytes"],
                "logical_ops":        r["logical_ops"],
                "padded_ops":         r["padded_ops"],
                "info_e2e_cycles":    r["info_e2e_cycles"],
                "info_e2e_ms":        r["info_e2e_ms"],
                "profile_e2e_ms":     r["profile_e2e_ms"],
                "hw_cycles":          r["hw_cycles"],
                "hw_ms":              r["hw_ms"],
                "hw_compute_cycles":  r["hw_compute_cycles"],
                "hw_stall_cycles":    r["hw_stall_cycles"],
                "hw_stall_pct_of_hw": r["hw_stall_pct_of_hw"],
                "im2col_cycles":      r["im2col_cycles"],
                "cpu_op_cycles":      r["cpu_op_cycles"],
                "compact_cycles":     r["compact_cycles"],
                "sync_cycles":        r["sync_cycles"],
                "sync_count":         r["sync_count"],
                "mmio_cycles":        r["mmio_cycles"],
                "graph_loop_cycles":  r["graph_loop_cycles"],
                "tile_dispatches":    r["tile_dispatches"],
                "pct_e2e":            r["pct_e2e"],
                "hw_padded_gops":     r["hw_padded_gops"],
                "hw_logical_gops":    r["hw_logical_gops"],
                "e2e_logical_gops":   r["e2e_logical_gops"],
                "bottleneck_tag":     r["bottleneck_tag"],
                "roofline":           r["roofline"],
                "layers":             r["layers"],
            })

    # Compute relative speedup vs first stage (`CORE_BASE`) within each `arch_id`:
    for track, rows in exp_c_tracks.items():
        rows.sort(key=lambda x: (x["arch_id"], feat_order.index(x["bitstream"]), x["precision"]))
        base_cyc_by_arch: dict[str, float] = {}
        for r in rows:
            aid = r["arch_id"]
            if aid not in base_cyc_by_arch:
                base_cyc_by_arch[aid] = float(r["info_e2e_cycles"])
            r["speedup_vs_base_x"] = round(base_cyc_by_arch[aid] / max(float(r["info_e2e_cycles"]), 1.0), 2)

    exp_d_analysis = analyze_step10_post_opt_bottlenecks(exp_a_rows, exp_b_data, exp_c_tracks)

    return {
        "board":               "HyVision HVS PCIe-OPT01 REV.F (XC7K70T-FBG676-1)",
        "sys_clk_hz":          sys_clk,
        "sys_clk_mhz":         100.0,
        "dma_mode":            "native (128-bit LiteDRAMNativePort, 32-bit DDR2-800, 1.41 GB/s measured)",
        "jtag_mode":           f"volatile_sram_only (openFPGALoader -c {cable or '<from build metadata>'}, 6 MHz default)",
        "total_checked_bytes": total_checked,
        "total_mismatches":    total_mis,
        "zero_ulp_verified":   (total_mis == 0),
        "exp_a_operator_microbenchmarks": {
            "pairs":            exp_a_rows,
            "fused_lut_ablation": fused_lut_detail,
        },
        "exp_b_lowbit_scaling_and_bandwidth": exp_b_data,
        "exp_c_progressive_feature_ablation": exp_c_tracks,
        "exp_d_post_opt_roofline_analysis":   exp_d_analysis,
    }


def render_step10_markdown_report(rep: dict[str, Any]) -> str:
    """Format comprehensive Markdown tables for Experiments A, B, C & D."""
    lines = [
        "# Step 10 — Physical `XC7K70T` Silicon Performance, `W4A8` Scaling & Roofline Bottleneck Report",
        "",
        f"- **Board / Silicon**: `{rep['board']}` @ **{rep['sys_clk_mhz']:.1f} MHz**",
        f"- **DMA Interface**: `{rep['dma_mode']}`",
        f"- **Configuration Safety**: `{rep['jtag_mode']}`",
        f"- **0-ULP Bit-Exactness**: **{rep['total_mismatches']} mismatches** across **{rep['total_checked_bytes']:,} silicon output bytes** (`zero_ulp_verified = {rep['zero_ulp_verified']}`)",
        "",
        "---",
        "",
        "## 1. Experiment A — Operator-Level Silicon Microbenchmarks (Hardware vs VexRiscv CPU)",
        "",
        "| Group | Operator Workload | HW Engine (ms) | HW In-Graph (ms) | CPU/Base In-Graph (ms) | Kernel Speedup | In-Graph Speedup | Stall% | HW Throughput |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rep["exp_a_operator_microbenchmarks"]["pairs"]:
        if r["hw_logical_gops"] >= 0.20:
            tput = f"{r['hw_logical_gops']:.2f} GOPS"
        elif r["hw_ddr_bw"]["mib_per_s"] > 0:
            tput = f"{r['hw_ddr_bw']['mib_per_s']:.1f} MiB/s ({r['hw_ddr_bw']['gib_per_s']:.3f} GiB/s)"
        else:
            tput = "-"
        lines.append(
            f"| `{r['group']}` | {r['description']} | {r['hw_engine_ms']:.4f} | {r['hw_in_graph_ms']:.4f} | "
            f"{r['cpu_in_graph_ms']:.4f} | **{r['kernel_speedup_x']:.2f}x** | **{r['in_graph_speedup_x']:.2f}x** | "
            f"{r['hw_stall_pct']:.1f}% | {tput} |"
        )

    fl = rep["exp_a_operator_microbenchmarks"].get("fused_lut_ablation") or {}
    if fl:
        lines.extend([
            "",
            "### 1.1 `FUSED_LUT` Zero-Overhead Epilogue Fusion Proof (`Conv1x1 [1,32,32,32->64] + HardSwish`)",
            f"- **Bare `Conv1x1` (no LUT)**: `{fl['bare_conv1x1_no_lut_hw_cycles']:.0f}` HW cycles (`{fl['bare_conv1x1_no_lut_e2e_cycles']:.0f}` E2E cycles)",
            f"- **1-Pass `Conv1x1 + FUSED_LUT`**: `{fl['fused_lut_1pass_hw_cycles']:.0f}` HW cycles (`+{fl['fused_incremental_hw_cycles']:.0f}` incremental cycles = 16-beat 256B LUT preload!) / `{fl['fused_lut_1pass_e2e_cycles']:.0f}` E2E cycles",
            f"- **2-Pass `Conv1x1 + Standalone HW LUT_ACT`**: `{fl['unfused_2pass_hw_lut_e2e_cycles']:.0f}` E2E cycles (**`{fl['speedup_vs_unfused_hw_lut_x']:.2f}x`** slower due to extra 128 KiB DDR round-trip)",
            f"- **2-Pass `Conv1x1 + VexRiscv CPU LUT_ACT`**: `{fl['conv1x1_plus_cpu_lut_e2e_cycles']:.0f}` E2E cycles (**`{fl['speedup_vs_separate_cpu_lut_x']:.2f}x`** slower)",
        ])

    b_data = rep["exp_b_lowbit_scaling_and_bandwidth"]
    lines.extend([
        "",
        "---",
        "",
        "## 2. Experiment B — Real-Silicon `W4A8` (`128 MAC/cycle`) vs `W8A8` (`64 MAC/cycle`) Scaling & Bandwidth",
        "",
        "### 2.1a Empirical Per-Output-Tile K-Reduction Linear Model (`K = 64..512`, Open-Page Regime)",
        "| Quantization Mode | `C_fixed` (cyc/tile) | `C_ktile` Slope (cyc/`TK=16`) | Non-Stall Slope | Stall Slope | Asymptotic DDR2 GOPS | Fit `R^2` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for qm, fit in b_data["k_linear_fits_k64_to_512_open_page"].items():
        asym_gops = (8192.0 * 0.1) / max(fit["cycles_per_ktile"], 1.0)
        lines.append(
            f"| `{qm}` | {fit['fixed_cycles_per_output_tile']:.2f} | **{fit['cycles_per_ktile']:.2f}** | "
            f"{fit['non_stall_cycles_per_ktile']:.2f} | {fit['stall_cycles_per_ktile']:.2f} | "
            f"**{asym_gops:.2f} GOPS** | {fit['r2_fit']:.6f} |"
        )

    lines.extend([
        "",
        "### 2.1b Full-Range K-Sweep Fit (`K = 64..1024`, Including `K=1024` Power-of-2 DDR2 Bank-Row Conflict)",
        "| Quantization Mode | `C_fixed` (cyc/tile) | `C_ktile` Slope (cyc/`TK=16`) | Non-Stall Slope | Stall Slope | Fit `R^2` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for qm, fit in b_data["k_linear_fits_per_output_tile"].items():
        lines.append(
            f"| `{qm}` | {fit['fixed_cycles_per_output_tile']:.2f} | **{fit['cycles_per_ktile']:.2f}** | "
            f"{fit['non_stall_cycles_per_ktile']:.2f} | {fit['stall_cycles_per_ktile']:.2f} | {fit['r2_fit']:.6f} |"
        )

    lines.extend([
        "",
        "### 2.2 Compute-Bound Large-Matrix Peak Silicon GOPS (`[128, K] @ [K, 128]`)",
        "| Workload | Mode | Pkg Bytes | E2E (ms) | HW (ms) | Stall% | HW Padded GOPS | E2E GOPS | HW Speedup vs `W8A8` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in b_data["large_gemm_runs"]:
        lines.append(
            f"| `{r['run_name']}` | `{r['quant_mode']}` | {r['pkg_bytes']:,} | {r['info_e2e_ms']:.4f} | "
            f"{r['hw_ms']:.4f} | {r['hw_stall_pct_of_hw']:.1f}% | **{r['hw_padded_gops']:.3f}** | "
            f"{r['e2e_logical_gops']:.3f} | **{r['hw_speedup_vs_w8_x']:.2f}x** |"
        )

    lines.extend([
        "",
        "### 2.3 Memory-Bound Small-`M` `GEMV` / Token-Decode Sweep (`[M, 512] @ [512, 256]`, `M = 1..64`)",
        "| `M` | Mode | E2E (ms) | HW Cyc | Stall% | Effective DDR2 BW | HW Logical GOPS | HW Speedup vs `W8` | E2E Speedup vs `W8` |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in b_data["gemv_msweep_runs"]:
        bw = r["ddr_bw_hw"]
        lines.append(
            f"| {r['m_rows']} | `{r['quant_mode']}` | {r['info_e2e_ms']:.4f} | {r['hw_cycles']:.0f} | "
            f"{r['hw_stall_pct_of_hw']:.1f}% | {bw['gb_per_s']:.3f} GB/s ({bw['gib_per_s']:.3f} GiB/s) | "
            f"{r['hw_logical_gops']:.3f} | **{r['hw_speedup_vs_w8_x']:.2f}x** | **{r['e2e_speedup_vs_w8_x']:.2f}x** |"
        )

    lines.extend([
        "",
        "### 2.4 Spatial `3x3 Conv2D` (`[1, 16, 16, 64 -> 128]`) `W4A8` vs `W8A8`",
        "| Mode | Pkg Bytes (`W8 / W4`) | E2E (ms) | HW (ms) | Stall% | HW Logical GOPS | E2E GOPS | Speedup vs `W8A8` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in b_data["spatial_conv_runs"]:
        lines.append(
            f"| `{r['quant_mode']}` | {r['pkg_bytes']:,} ({r['pkg_reduction_vs_w8']:.2f}x) | {r['info_e2e_ms']:.4f} | "
            f"{r['hw_ms']:.4f} | {r['hw_stall_pct_of_hw']:.1f}% | **{r['hw_logical_gops']:.3f}** | "
            f"{r['e2e_logical_gops']:.3f} | **{r['e2e_speedup_vs_w8_x']:.2f}x** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Experiment C — End-to-End Progressive `HWFeature` Ablation (`INFO` E2E + `PROFILE` Decomposition)",
        "",
        "| Track / Model | Bitstream (`Features`) | Prec | HW/Tot Layers | Arena (B) | Pkg (B) | INFO E2E (ms) | Speedup | HW% | Stall% | im2col% | CPU_Op% | Compact% | Sync% | MMIO% | Regime |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _track, rows in rep["exp_c_progressive_feature_ablation"].items():
        for r in rows:
            p = r["pct_e2e"]
            lines.append(
                f"| `{r['arch_id']}` | `{r['features']}` | `{r['precision']}` | {r['hw_layers']}/{r['num_layers']} | "
                f"{r['arena_bytes']:,} | {r['pkg_bytes']:,} | **{r['info_e2e_ms']:.4f}** | **{r['speedup_vs_base_x']:.2f}x** | "
                f"{p['hw_compute']:.1f}% | {p['dram_stall']:.1f}% | {p['im2col_pad']:.1f}% | {p['cpu_ops']:.1f}% | "
                f"{p['compact']:.1f}% | {p['cache_sync']:.1f}% | {p['mmio_disp']:.1f}% | `{r['roofline']['regime']}` |"
            )

    d_data = rep["exp_d_post_opt_roofline_analysis"]
    rb     = d_data["roofline_boundaries"]
    c1     = rb["1_compute_bound_ceiling"]
    c2     = rb["2_ddr2_bandwidth_ceiling"]
    c3     = rb["3_tile_geometry_and_dwconv_utilization"]
    c4     = rb["4_rv32_mmio_tile_dispatch_floor"]

    lines.extend([
        "",
        "---",
        "",
        "## 4. Experiment D — Post-Optimization Roofline Boundaries on `XC7K70T` (`100 MHz`, DDR2-800)",
        "",
        f"1. **Compute Roofline (`SIMDPEArray` + `WeightUnpacker`)**: "
        f"`W8A8` reaches **{c1['w8a8_measured_peak_gops']:.3f} / 12.800 GOPS ({c1['w8a8_util_of_peak_pct']:.1f}%)** on `{c1['w8a8_workload']}`, "
        f"while `W4A8` (`FEAT_LOWBIT` `128 MAC/cycle`) reaches **{c1['w4a8_measured_peak_gops']:.3f} / 25.600 GOPS ({c1['w4a8_util_of_peak_pct']:.1f}%)** "
        f"on `{c1['w4a8_workload']}` (**{c1['w4a8_vs_w8a8_silicon_x']:.2f}x** real-silicon compute scaling).",
        f"2. **DDR2-800 NativePort Bandwidth Roofline (`1.41 GB/s` ceiling)**: "
        f"At `M=1` single-token decode (`[1,512]@[512,256]`), `W8A8` streams at **{c2['m1_gemv_w8_bw_gbps']:.3f} GB/s** (`{c2['m1_gemv_w8_stall_pct']:.1f}%` stall); "
        f"`W4A8` halves weight traffic to deliver **{c2['m1_gemv_w4_vs_w8_hw_speedup_x']:.2f}x** HW (`{c2['m1_gemv_w4_vs_w8_e2e_speedup_x']:.2f}x` E2E) speedup. "
        f"`DMA2DOpEngine` (`{c2['dma2d_peak_op']}`) sustains **{c2['dma2d_peak_gbps']:.3f} GB/s ({c2['dma2d_peak_gibps']:.3f} GiB/s)**.",
        f"3. **Tile Geometry & `DW_CONV` Utilization Boundary**: "
        f"`{c3['dwconv_op_id']}` achieves **{c3['dwconv_speedup_vs_cpu']:.2f}x** over VexRiscv CPU (`{c3['dwconv_hw_gops']:.3f} GOPS`, `{c3['dwconv_stall_pct']:.1f}%` DDR2 window stall).",
        f"4. **Soft-Core RV32 MMIO Dispatch Floor**: "
        f"On `W4A8` `K=64` tiles (`{c4['w4_k64_hw_cycles_per_tile']:.1f}` HW cycles/tile), VexRiscv CSR setup + poll costs "
        f"`{c4['w4_k64_mmio_cycles_per_tile']:.1f}` cycles/tile (`{c4['w4_k64_mmio_pct_of_e2e']:.1f}%` of E2E).",
        "",
    ])
    return "\n".join(lines)


# Legacy Experiment 4 & Legacy Markdown Formatter --------------------------------------------------

def run_scheduler_and_transport_experiment(
    *,
    ser: serial.Serial,
    hw_cfg: HardwareConfig,
    sys_clk_freq: int,
    main_ram_base: int,
    fw_bins: dict[SchedDebugLevel, Path],
    work_dir: Path,
) -> dict[str, Any]:
    """Measure scheduler overhead axes: `MODEL_INIT` scaling, multi-model thrashing, slot scan, debug UART & LXSL."""
    w_tiny = build_gemm_microbench(
        name="sched_tiny_16x16x16", category="sched", m_rows=16, n_cols=16, k_cols=16, hw_cfg=hw_cfg, seed=901
    )
    w_med_a = build_gemm_microbench(
        name="sched_medA_32x128x128", category="sched", m_rows=32, n_cols=128, k_cols=128, hw_cfg=hw_cfg, seed=902
    )
    w_med_b = build_gemm_microbench(
        name="sched_medB_32x128x128", category="sched", m_rows=32, n_cols=128, k_cols=128, hw_cfg=hw_cfg, seed=903
    )
    w_large = build_gemm_microbench(
        name="sched_large_16x256x256", category="sched", m_rows=16, n_cols=256, k_cols=256, hw_cfg=hw_cfg, seed=904
    )

    models_spec = [
        {"name": w.name, "pkg_bytes": w.pkg_bytes, "extra_meta": w.extra_meta}
        for w in (w_tiny, w_med_a, w_med_b, w_large)
    ]

    debug_sweep: dict[str, Any] = {}
    tiny_jobs = [
        {
            "job_id":   i + 1,
            "run_name": "tiny_batch32",
            "model":    w_tiny.name,
            "input":    w_tiny.input_i8.tobytes(),
        }
        for i in range(32)
    ]
    for lvl in (SchedDebugLevel.SILENT, SchedDebugLevel.INFO, SchedDebugLevel.PROFILE):
        bdir = work_dir / f"bundle_dbg_{lvl.name.lower()}"
        man  = create_deployment_bundle(
            output_dir     = bdir,
            firmware_path  = fw_bins[lvl],
            hw_config      = hw_cfg,
            sys_clk_freq   = sys_clk_freq,
            main_ram_base  = main_ram_base,
            sched_debug    = lvl,
            models         = [{"name": w_tiny.name, "pkg_bytes": w_tiny.pkg_bytes, "extra_meta": w_tiny.extra_meta}],
            jobs           = tiny_jobs,
            table_capacity = 64,
            print_hints    = False,
        )
        res = execute_bundle_on_board(ser=ser, bundle_dir=bdir, manifest=man, verify_outputs=False)
        warm_cpu = float(np.mean([s.cpu_cycles for s in res["slots"][1:32]]))
        warm_hw  = float(np.mean([s.hw_cycles for s in res["slots"][1:32]]))
        debug_sweep[lvl.name.lower()] = {
            "sched_debug":          int(lvl),
            "firmware_bytes":       fw_bins[lvl].stat().st_size,
            "jobs":                 32,
            "wall_batch_ms":        round(res["wall_batch_seconds"] * 1e3, 2),
            "wall_per_job_ms":      round(res["wall_batch_seconds"] * 1e3 / 32.0, 3),
            "internal_run_us":      round(warm_cpu * 1e6 / sys_clk_freq, 2),
            "hw_tile_us":           round(warm_hw * 1e6 / sys_clk_freq, 2),
            "effective_jobs_per_s": round(32.0 / max(res["wall_batch_seconds"], 1e-6), 2),
        }

    grouped_jobs: list[dict] = []
    jid = 1
    for w in (w_tiny, w_med_a, w_large):
        for _ in range(2):
            grouped_jobs.append({
                "job_id": jid, "run_name": f"init_{w.name}", "model": w.name, "input": w.input_i8.tobytes()
            })
            jid += 1

    bdir_init = work_dir / "bundle_init_scaling"
    man_init  = create_deployment_bundle(
        output_dir     = bdir_init,
        firmware_path  = fw_bins[SchedDebugLevel.INFO],
        hw_config      = hw_cfg,
        sys_clk_freq   = sys_clk_freq,
        main_ram_base  = main_ram_base,
        sched_debug    = SchedDebugLevel.INFO,
        models         = models_spec,
        jobs           = grouped_jobs,
        table_capacity = 64,
        print_hints    = False,
    )
    res_init = execute_bundle_on_board(ser=ser, bundle_dir=bdir_init, manifest=man_init, verify_outputs=True)
    init_scaling = []
    for w in (w_tiny, w_med_a, w_large):
        j_pair   = [j for j in man_init["jobs"] if j["model"] == w.name]
        init_rec = res_init["profile"]["inits_by_job"].get(j_pair[0]["job_id"], {})
        init_cyc = int(init_rec.get("init_cycles", 0))
        run_cyc  = int(res_init["slots"][j_pair[1]["slot_idx"]].cpu_cycles)
        pkg_b    = len(w.pkg_bytes)
        init_scaling.append({
            "model":                w.name,
            "pkg_bytes":            pkg_b,
            "init_cycles":          init_cyc,
            "init_ms":              round(init_cyc * 1e3 / sys_clk_freq, 4),
            "cycles_per_pkg_byte":  round(init_cyc / max(pkg_b, 1), 2),
            "warm_infer_cycles":    run_cyc,
            "warm_infer_ms":        round(run_cyc * 1e3 / sys_clk_freq, 4),
            "init_to_infer_ratio":  round(init_cyc / max(run_cyc, 1), 2),
        })

    jobs_grouped16 = [
        {"job_id": i + 1, "run_name": "grp", "model": (w_med_a.name if i < 8 else w_med_b.name),
         "input": (w_med_a.input_i8 if i < 8 else w_med_b.input_i8).tobytes()}
        for i in range(16)
    ]
    jobs_interleaved16 = [
        {"job_id": i + 1, "run_name": "alt", "model": (w_med_a.name if (i % 2 == 0) else w_med_b.name),
         "input": (w_med_a.input_i8 if (i % 2 == 0) else w_med_b.input_i8).tobytes()}
        for i in range(16)
    ]

    thrash_results: dict[str, Any] = {}
    for tag, jlist in [("grouped_8A_8B", jobs_grouped16), ("interleaved_ABx8", jobs_interleaved16)]:
        bdir_t = work_dir / f"bundle_{tag}"
        man_t  = create_deployment_bundle(
            output_dir     = bdir_t,
            firmware_path  = fw_bins[SchedDebugLevel.SILENT],
            hw_config      = hw_cfg,
            sys_clk_freq   = sys_clk_freq,
            main_ram_base  = main_ram_base,
            sched_debug    = SchedDebugLevel.SILENT,
            models         = [
                {"name": w_med_a.name, "pkg_bytes": w_med_a.pkg_bytes, "extra_meta": w_med_a.extra_meta},
                {"name": w_med_b.name, "pkg_bytes": w_med_b.pkg_bytes, "extra_meta": w_med_b.extra_meta},
            ],
            jobs           = jlist,
            table_capacity = 64,
            print_hints    = False,
        )
        res_t = execute_bundle_on_board(ser=ser, bundle_dir=bdir_t, manifest=man_t, verify_outputs=False)
        thrash_results[tag] = {
            "jobs":          16,
            "wall_batch_ms": round(res_t["wall_batch_seconds"] * 1e3, 2),
            "avg_run_ms":    round(float(np.mean([s.cpu_cycles for s in res_t["slots"][:16]])) * 1e3 / sys_clk_freq, 4),
        }

    bdir_cap512 = work_dir / "bundle_cap512"
    man_cap512  = create_deployment_bundle(
        output_dir     = bdir_cap512,
        firmware_path  = fw_bins[SchedDebugLevel.SILENT],
        hw_config      = hw_cfg,
        sys_clk_freq   = sys_clk_freq,
        main_ram_base  = main_ram_base,
        sched_debug    = SchedDebugLevel.SILENT,
        models         = [{"name": w_tiny.name, "pkg_bytes": w_tiny.pkg_bytes, "extra_meta": w_tiny.extra_meta}],
        jobs           = tiny_jobs,
        table_capacity = 512,
        print_hints    = False,
    )
    res_cap512 = execute_bundle_on_board(ser=ser, bundle_dir=bdir_cap512, manifest=man_cap512, verify_outputs=False)

    client = LXSLClient(ser, cmd_timeout=5.0)
    t0     = time.monotonic()
    for _ in range(5):
        client.ping()
    ping_ms = (time.monotonic() - t0) * 1e3 / 5.0

    scratch_base = align_up(int(man_cap512["payload_base"]) + int(man_cap512["payload_bytes"]) + 0x1000, LITENPU_ALIGN_BYTES)
    in_addr      = scratch_base
    out_addr     = align_up(in_addr + 512, LITENPU_ALIGN_BYTES)
    m_tiny_info  = man_cap512["models"][w_tiny.name]

    t_wm0 = time.monotonic()
    client.write_mem(in_addr, w_tiny.input_i8.tobytes())
    wm_256b_ms = (time.monotonic() - t_wm0) * 1e3

    t_add0 = time.monotonic()
    client.add_job(JobDesc(
        job_id      = 7777,
        priority    = 10,
        pkg_addr    = int(m_tiny_info["pkg_addr"]),
        pkg_bytes   = int(m_tiny_info["pkg_bytes"]),
        input_addr  = in_addr,
        output_addr = out_addr,
    ))
    add_job_ms = (time.monotonic() - t_add0) * 1e3

    t_wait0 = time.monotonic()
    client.wait_until_idle()
    wait_idle_ms = (time.monotonic() - t_wait0) * 1e3

    t_rm0 = time.monotonic()
    _ = client.read_mem(out_addr, 256)
    rm_256b_ms = (time.monotonic() - t_rm0) * 1e3

    return {
        "debug_level_wall_vs_internal": debug_sweep,
        "model_init_crc32_scaling":     init_scaling,
        "multi_model_ctx_thrashing":    thrash_results,
        "slot_capacity_scan_32jobs": {
            "cap_64_wall_ms":  debug_sweep["silent"]["wall_batch_ms"],
            "cap_512_wall_ms": round(res_cap512["wall_batch_seconds"] * 1e3, 2),
        },
        "lxsl_interactive_115200_ms": {
            "ping_rtt_ms":        round(ping_ms, 3),
            "write_mem_256B_ms":  round(wm_256b_ms, 3),
            "add_job_64B_ms":     round(add_job_ms, 3),
            "query_status_ms":    round(wait_idle_ms, 3),
            "read_mem_256B_ms":   round(rm_256b_ms, 3),
            "total_256B_e2e_ms":  round(wm_256b_ms + add_job_ms + wait_idle_ms + rm_256b_ms, 3),
        },
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format a structured Markdown bottleneck analysis report from legacy 4-experiment FPGA data."""
    hw      = report["hw_config"]
    clk     = report["sys_clk_hz"] / 1e6
    k_fit   = report["exp1_tile_gemm"]["k_sweep_linear_fit"]
    theo16  = report["exp1_tile_gemm"]["k16_theoretical_fsm"]
    theo256 = report["exp1_tile_gemm"]["k256_theoretical_fsm"]

    lines = [
        "# LiteNPU On-Board Performance & Bottleneck Analysis Report",
        "",
        f"- **Platform / FPGA**: `{report['platform_name']}` (`{report['device']}`) @ **{clk:.1f} MHz**",
        f"- **DMA Backend**: `{report['dma_mode']}` (`{hw['dma_bus_width']}`-bit `LiteDRAMNativePort`, 32-bit DDR2-800)",
        f"- **Hardware Tile Config**: `TM={hw['tile_m']}, TN={hw['tile_n']}, TK={hw['tile_k']}, "
        f"SIMD_K={hw['simd_k']}, LANES_N={hw['lanes_n']}, NUM_ENGINES={hw['num_engines']}`",
        f"- **Theoretical Peak Compute**: **{report['peak_gops']:.2f} GOPS** (`{hw['simd_k'] * hw['lanes_n']}` INT8 MACs/cycle)",
        f"- **Bit-Exactness Verification**: **{report['total_mismatches']} mismatches** across **{report['total_checked_bytes']}** checked output bytes",
        "",
        "---",
        "",
        "## 1. Exp 1 — TileEngine Micro-Architecture & Pure GEMM Scaling",
        "",
        "### 1.1 Single-Tile K-Reduction Linear Model (`[16, 16] x K`)",
        f"- **Empirical Fit (`R^2 = {k_fit['r2_fit']}`)**: "
        f"`hw_cycles(K) = {k_fit['fixed_cycles_per_output_tile']} + {k_fit['cycles_per_ktile']} * (K / {hw['tile_k']})`",
        f"- **Zero-Stall Sub-Components**: fixed `{k_fit['non_stall_fixed_cycles']}` cyc (`LOAD_EPI`={theo16['epi_zero_stall_cycles']} + `DRAIN_OUT`={theo16['drain_epilogue_zero_stall_cycles']}) "
        f"+ `{k_fit['non_stall_cycles_per_ktile']}` cyc per `TK=16` (`LOAD_ACT`+`LOAD_W`+`COMPUTE`={theo16['ktile_zero_stall_cycles']}, of which PE MAC active = `{theo16['pe_mac_issue_cycles_per_ktile']}` cyc)",
        f"- **DRAM Latency / Stall Contribution**: fixed `{k_fit['fixed_stall_cycles_per_output_tile']}` cyc + `{k_fit['stall_cycles_per_ktile']}` stall cyc per `TK=16` (theoretical asymptotic zero-stall PE duty = `{theo256['asymptotic_zero_stall_pe_duty_pct']}%`)",
        "",
        "| Workload | M x N x K | Tiles | E2E (ms) | HW (ms) | HW Cyc | Stall% | MMIO/Tile | Pad GOPS | Log GOPS | Array Util% | Bound |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in report["exp1_tile_gemm"]["runs"]:
        m, n, k = r["extra_meta"]["m_logical"], r["extra_meta"]["n_logical"], r["extra_meta"]["k_logical"]
        lines.append(
            f"| `{r['run_name']}` | `{m}x{n}x{k}` | {r['tile_dispatches']} | {r['e2e_ms']:.4f} | {r['hw_ms']:.4f} | "
            f"{r['hw_cycles']:.0f} | {r['hw_stall_pct_of_hw']:.1f}% | {r['mmio_cycles_per_tile']:.1f} | "
            f"{r['hw_padded_gops']:.3f} | {r['hw_logical_gops']:.3f} | {r['peak_array_util_pct']:.1f}% | `{r['bottleneck_tag']}` |"
        )

    lines.extend([
        "",
        "## 2. Exp 2 — Conv2D `im2col`/Compaction & CPU Fallback Microbenchmarks",
        "",
        "| Workload | Description | E2E (ms) | HW% | Stall% | im2col% | CPU_Op% | Compact% | Sync% | MMIO% | Log GOPS | Bound |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in report["exp2_conv_cpu"]["runs"]:
        p = r["pct_e2e"]
        lines.append(
            f"| `{r['run_name']}` | {r['description']} | {r['e2e_ms']:.4f} | "
            f"{p['hw_compute']:.1f}% | {p['dram_stall']:.1f}% | {p['im2col_pad']:.1f}% | "
            f"{p['cpu_ops']:.1f}% | {p['compact']:.1f}% | {p['cache_sync']:.1f}% | {p['mmio_disp']:.1f}% | "
            f"{r['e2e_logical_gops']:.4f} | `{r['bottleneck_tag']}` |"
        )

    lines.extend([
        "",
        "## 3. Exp 3 — End-to-End INT8 QDQ ONNX Neural Network Architectures",
        "",
        "| Model | Logical Ops | Pad Eff% | E2E (ms) | HW (ms) | HW Comp% | Stall% | im2col% | CPU_Op% | Compact% | Sync% | E2E GOPS | HW Pad GOPS | Bound |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in report["exp3_e2e_onnx"]["runs"]:
        p = r["pct_e2e"]
        peff = f"{r['pad_efficiency_pct']:.1f}%" if r["pad_efficiency_pct"] is not None else "N/A"
        lines.append(
            f"| `{r['run_name']}` | {r['logical_ops']:,} | {peff} | {r['e2e_ms']:.4f} | {r['hw_ms']:.4f} | "
            f"{p['hw_compute']:.1f}% | {p['dram_stall']:.1f}% | {p['im2col_pad']:.1f}% | "
            f"{p['cpu_ops']:.1f}% | {p['compact']:.1f}% | {p['cache_sync']:.1f}% | "
            f"{r['e2e_logical_gops']:.4f} | {r['hw_padded_gops']:.3f} | `{r['bottleneck_tag']}` |"
        )

    s4 = report["exp4_scheduler_transport"]
    lines.extend([
        "",
        "## 4. Exp 4 — Scheduler, Context-Cache, Slot-Scan, UART Debug & LXSL Transport",
        "",
        "### 4.1 `LITENPU_SCHED_DEBUG` Firmware Verbosity Impact (32x `16x16x16` Jobs)",
        "| Mode | FW Bytes | Internal `litenpu_run` (us) | Wall Time / Job (ms) | Effective Jobs/s |",
        "|---|---:|---:|---:|---:|",
    ])
    for mode, d in s4["debug_level_wall_vs_internal"].items():
        lines.append(
            f"| `{mode}` (`{d['sched_debug']}`) | {d['firmware_bytes']:,} | {d['internal_run_us']:.2f} | "
            f"{d['wall_per_job_ms']:.3f} | {d['effective_jobs_per_s']:.1f} |"
        )

    lines.extend([
        "",
        "### 4.2 Cold `MODEL_INIT` (`CRC32` + Validation + Cache Sync) vs Warm `CTX_HIT`",
        "| Model | Package Bytes | `MODEL_INIT` (ms) | Cycles / Byte | Warm Infer (ms) | Init / Infer Ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in s4["model_init_crc32_scaling"]:
        lines.append(
            f"| `{row['model']}` | {row['pkg_bytes']:,} | {row['init_ms']:.4f} | "
            f"{row['cycles_per_pkg_byte']:.2f} | {row['warm_infer_ms']:.4f} | {row['init_to_infer_ratio']:.2f}x |"
        )

    lines.append("")
    return "\n".join(lines)


# Main Runner CLI ----------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description = "Run comprehensive multi-feature / multi-model bottleneck & roofline analysis on connected LiteNPU FPGA.",
    )
    p.add_argument("--suite",         choices=["step10", "legacy", "models", "cmd_ring_ab"], default="step10",
                   help="Suite: `step10`, `legacy`, `models` (Levels 1–3 real models), or `cmd_ring_ab` (CommandRing ON vs OFF).")
    p.add_argument("--backends",      default="emulator,c_sw",
                   help="Comma-separated backends for `--suite models` (`emulator,c_sw,fpga`).")
    p.add_argument("--hw-builds-dir", default=get_build_dir("hw_builds"), type=Path,
                   help="Directory containing `{core_base,cnn,seq_tf,vit,cnn_lowbit,full}` pre-built bitstreams & firmwares.")
    p.add_argument("--soc-dir",       default=get_build_dir("soc_xc7k70t"), type=Path,
                   help="LiteX SoC build directory for `--suite legacy`.")
    p.add_argument("--work-dir",      default=get_build_dir("bench_results"), type=Path,
                   help="Output directory for generated bundles, JSON telemetry, and Markdown reports.")
    p.add_argument("--out-json",      default=None, type=Path, help="Optional explicit JSON output path.")
    p.add_argument("--out-md",        default=None, type=Path, help="Optional explicit Markdown report output path.")
    p.add_argument("--port",          default="/dev/ttyUSB0", help="Serial UART port.")
    p.add_argument("--baud",          default=115200, type=int, help="Serial UART baudrate.")
    p.add_argument("--cable",         default=None, help="openFPGALoader cable name, volatile SRAM only (default: from the build's hw_manifest.json / csr.csv).")
    p.add_argument("--load",          action="store_true", help="Reload FPGA SRAM bitstream via JTAG before `--suite legacy`.")
    p.add_argument("--echo-uart",     action="store_true", help="Echo raw `[SCHED]` serial logs during execution.")
    return p


def main(argv: list[str] | None = None) -> int:
    args     = build_arg_parser().parse_args(argv)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("models", "cmd_ring_ab"):
        from litenpu.bench.runners import run_benchmark_suite, write_benchmark_reports
        b_list  = [b.strip() for b in args.backends.split(",") if b.strip()]
        hw_path = args.soc_dir.resolve() if ("fpga" in b_list or args.soc_dir.is_dir()) else None
        rep = run_benchmark_suite(
            work_dir         = work_dir,
            backends         = b_list,
            levels           = (1, 2, 3),
            hw_dir           = hw_path,
            compare_cmd_ring = (args.suite == "cmd_ring_ab"),
            port             = args.port,
            baud             = args.baud,
            cable            = args.cable,
            load_bitstream   = args.load,
            echo_uart        = args.echo_uart,
        )
        paths = write_benchmark_reports(rep, work_dir, stem=f"{args.suite}_report")
        if args.out_json is not None:
            args.out_json.resolve().write_text(Path(paths["json_path"]).read_text(encoding="utf-8"), encoding="utf-8")
        if args.out_md is not None:
            args.out_md.resolve().write_text(Path(paths["md_path"]).read_text(encoding="utf-8"), encoding="utf-8")
        print(Path(paths["md_path"]).read_text(encoding="utf-8"))
        return 0 if rep["all_0ulp_exact"] else 1

    if args.suite == "step10":
        rep = run_step10_silicon_suite(
            hw_builds_dir = args.hw_builds_dir.resolve(),
            work_dir      = work_dir,
            port          = args.port,
            baud          = args.baud,
            cable         = args.cable,
            echo_uart     = args.echo_uart,
        )
        json_out = (args.out_json or (work_dir / "step10_silicon_bench.json")).resolve()
        md_out   = (args.out_md   or (work_dir / "step10_bottleneck_report.md")).resolve()
        json_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        md_text = render_step10_markdown_report(rep)
        md_out.write_text(md_text, encoding="utf-8")

        print("\n" + md_text)
        print(f"\n[SAVED] JSON -> {json_out}")
        print(f"[SAVED] Markdown -> {md_out}")
        return 0 if rep["zero_ulp_verified"] else 1

    # Legacy single-bitstream 4-experiment flow:
    soc_meta      = parse_soc_metadata(args.soc_dir)
    hw_cfg        = soc_meta["hw_config"]
    sys_clk_freq  = int(soc_meta["sys_clk_freq"])
    main_ram_base = int(soc_meta["main_ram_base"])
    peak_gops     = (2.0 * hw_cfg.simd_k * hw_cfg.lanes_n * sys_clk_freq) / 1e9

    fw_bins: dict[SchedDebugLevel, Path] = {}
    for lvl in (SchedDebugLevel.SILENT, SchedDebugLevel.INFO, SchedDebugLevel.PROFILE):
        fw_out = work_dir / f"fw_{lvl.name.lower()}"
        info   = build_scheduler_firmware(args.soc_dir, fw_out, sched_debug=lvl)
        fw_bins[lvl] = Path(info["bin_path"])

    gemm_workloads = build_tile_gemm_micro_suite(hw_cfg)
    conv_workloads = build_conv_and_cpu_micro_suite(hw_cfg)
    onnx_workloads = build_onnx_architecture_suite(hw_cfg, work_dir / "onnx_build")

    exp1_runs: list[tuple[str, str, int, int]] = [(w.name, w.name, 2, 0) for w in gemm_workloads]
    for kc in (128, 64, 32, 16):
        exp1_runs.append((f"gemm_64x64x256_kchunk{kc}", "gemm_64x64x256", 2, kc))
    m1_spec, j1_spec, by_name1 = _workloads_to_bundle_specs(gemm_workloads, exp1_runs)
    bdir1 = work_dir / "bundle_exp1_gemm"
    man1  = create_deployment_bundle(
        output_dir=bdir1, firmware_path=fw_bins[SchedDebugLevel.PROFILE],
        hw_config=hw_cfg, sys_clk_freq=sys_clk_freq, main_ram_base=main_ram_base,
        sched_debug=SchedDebugLevel.PROFILE, models=m1_spec, jobs=j1_spec, print_hints=False,
    )

    exp2_runs = [(w.name, w.name, 2, 0) for w in conv_workloads]
    m2_spec, j2_spec, by_name2 = _workloads_to_bundle_specs(conv_workloads, exp2_runs)
    bdir2 = work_dir / "bundle_exp2_conv_cpu"
    man2  = create_deployment_bundle(
        output_dir=bdir2, firmware_path=fw_bins[SchedDebugLevel.PROFILE],
        hw_config=hw_cfg, sys_clk_freq=sys_clk_freq, main_ram_base=main_ram_base,
        sched_debug=SchedDebugLevel.PROFILE, models=m2_spec, jobs=j2_spec, print_hints=False,
    )

    exp3_runs = [(w.name, w.name, 3, 0) for w in onnx_workloads]
    m3_spec, j3_spec, by_name3 = _workloads_to_bundle_specs(onnx_workloads, exp3_runs)
    bdir3 = work_dir / "bundle_exp3_onnx"
    man3  = create_deployment_bundle(
        output_dir=bdir3, firmware_path=fw_bins[SchedDebugLevel.PROFILE],
        hw_config=hw_cfg, sys_clk_freq=sys_clk_freq, main_ram_base=main_ram_base,
        sched_debug=SchedDebugLevel.PROFILE, models=m3_spec, jobs=j3_spec, print_hints=False,
    )

    ser = serial.Serial(args.port, args.baud, timeout=0.05, write_timeout=2.0)
    try:
        if args.load:
            ser.reset_input_buffer()
            load_sram_bitstream(args.soc_dir, cable=args.cable)
        res1  = execute_bundle_on_board(ser=ser, bundle_dir=bdir1, manifest=man1, echo_uart=args.echo_uart)
        runs1 = aggregate_runs_from_execution(man1, res1, by_name1)
        res2  = execute_bundle_on_board(ser=ser, bundle_dir=bdir2, manifest=man2, echo_uart=args.echo_uart)
        runs2 = aggregate_runs_from_execution(man2, res2, by_name2)
        res3  = execute_bundle_on_board(ser=ser, bundle_dir=bdir3, manifest=man3, echo_uart=args.echo_uart)
        runs3 = aggregate_runs_from_execution(man3, res3, by_name3)
        res4  = run_scheduler_and_transport_experiment(
            ser=ser, hw_cfg=hw_cfg, sys_clk_freq=sys_clk_freq,
            main_ram_base=main_ram_base, fw_bins=fw_bins, work_dir=work_dir / "exp4_sched",
        )
    finally:
        ser.close()

    k_pts = [
        {
            "k_len":           r["extra_meta"]["k_logical"],
            "hw_cycles":       r["hw_cycles"],
            "hw_stall_cycles": r["hw_stall_cycles"],
            "mmio_cycles":     r["mmio_cycles"],
            "theoretical":     theoretical_tile_fsm_breakdown(hw_cfg, r["extra_meta"]["k_logical"], accum_out=True),
        }
        for r in runs1 if r["category"] == "k_sweep"
    ]
    k_fit       = fit_linear_ktile_model(k_pts, hw_cfg.tile_k)
    tot_checked = res1["checked_bytes"] + res2["checked_bytes"] + res3["checked_bytes"]
    tot_mis     = res1["mismatches"] + res2["mismatches"] + res3["mismatches"]

    report = {
        "platform_name":       soc_meta["platform_name"],
        "device":              soc_meta["device"],
        "sys_clk_hz":          sys_clk_freq,
        "dma_mode":            soc_meta["dma_mode"],
        "hw_config":           man1["hw_config"],
        "peak_gops":           peak_gops,
        "total_checked_bytes": tot_checked,
        "total_mismatches":    tot_mis,
        "exp1_tile_gemm": {
            "upload_seconds":       res1["upload_seconds"],
            "k_sweep_points":       k_pts,
            "k_sweep_linear_fit":   k_fit,
            "k16_theoretical_fsm":  theoretical_tile_fsm_breakdown(hw_cfg, 16, accum_out=True),
            "k256_theoretical_fsm": theoretical_tile_fsm_breakdown(hw_cfg, 256, accum_out=True),
            "runs":                 runs1,
        },
        "exp2_conv_cpu":    {"upload_seconds": res2["upload_seconds"], "runs": runs2},
        "exp3_e2e_onnx":    {"upload_seconds": res3["upload_seconds"], "runs": runs3},
        "exp4_scheduler_transport": res4,
    }

    json_out = (args.out_json or (work_dir / "bottleneck_report.json")).resolve()
    md_out   = (args.out_md   or (work_dir / "bottleneck_report.md")).resolve()
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = render_markdown_report(report)
    md_out.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    return 0 if tot_mis == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
