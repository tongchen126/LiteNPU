#!/usr/bin/env python3

#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteXNN Hardware Benchmark & On-Board Verification Runner (Unit U7).
#
# Stages the generic model-agnostic scheduler firmware (`software/firmware/`), compiled ONNX
# model packages (`.pkg.bin`), sample tensors, and a `JobTable` into DDR, then verifies both
# batch job execution and live runtime job addition/removal against `GoldenTileEmulator`.
#

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import serial

_LITEXNN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _LITEXNN_ROOT not in sys.path:
    sys.path.insert(0, _LITEXNN_ROOT)

from litexnn.bench.loader import (
    DDRMemoryStager,
    LXSLClient,
    export_sdcard_bundle,
    load_sram_bitstream,
    parse_csr_csv,
    sync_bios_prompt,
    upload_segments_and_boot_sfl,
    wait_scheduler_ready,
)
from litexnn.common import (
    HardwareConfig,
    JobDesc,
    JobState,
    JobTableHeader,
    pack_job_table,
    unpack_job_table,
)
from litexnn.compiler.emulator import GoldenTileEmulator
from litexnn.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
from litexnn.compiler.packer import compile_onnx_to_package, compute_layer_ops
from litexnn.examples.mnist_int8.train_export import build_and_export_mnist_demo
from litexnn.software import build_scheduler_firmware


def compile_mnist_workloads(
    work_dir: Path,
    hw_cfg: HardwareConfig,
    num_samples: int = 16,
    n_train: int = 1200,
    epochs: int = 6,
    seed: int = 42,
) -> tuple[dict, dict]:
    """Train/export MNIST MLP + CNN INT8 QDQ models and compute GoldenTileEmulator vectors."""
    models_meta = {}
    workloads   = {}

    for arch in ("mlp", "cnn"):
        arch_dir = work_dir / "models" / arch
        u0_rep   = build_and_export_mnist_demo(
            output_dir           = str(arch_dir),
            arch                 = arch,
            n_train              = n_train,
            n_test               = max(100, num_samples * 2),
            epochs               = epochs,
            calib_samples        = min(128, n_train),
            activation_symmetric = False,
            per_channel          = True,
            golden_samples       = num_samples,
            seed                 = seed,
        )
        compiled = compile_onnx_to_package(
            u0_rep["int8_qdq_onnx_path"],
            hw_config             = hw_cfg,
            output_pkg_path       = str(arch_dir / f"mnist_{arch}.pkg.bin"),
            output_meta_json_path = str(arch_dir / f"mnist_{arch}_meta.json"),
        )

        emu        = GoldenTileEmulator(compiled.pkg_bytes)
        golden_npz = np.load(u0_rep["golden_npz_path"])
        x_fp32     = golden_npz["inputs_fp32"][:num_samples]
        y_labels   = golden_npz["labels_i64"][:num_samples].astype(np.uint8)

        in_q_list, exp_q_list = [], []
        for idx in range(num_samples):
            q_nhwc = quantize_input_nchw_to_nhwc(
                x_fp32[idx : idx + 1],
                compiled.lowered.input_scale,
                compiled.lowered.input_zp,
            ).reshape(-1)
            in_q_list.append(q_nhwc)
            exp_q_list.append(emu.run(q_nhwc).reshape(-1))

        in_q_arr  = np.stack(in_q_list, axis=0)
        exp_q_arr = np.stack(exp_q_list, axis=0)
        ops_info  = compute_layer_ops(compiled.lowered.layer_descs)

        models_meta[arch] = {
            "u0_fp32_accuracy":     u0_rep["fp32_accuracy"],
            "u0_int8_qdq_accuracy": u0_rep["int8_qdq_accuracy"],
            "u3_sample_accuracy":   round(float((exp_q_arr.argmax(axis=1) == y_labels).mean()), 4),
            "pkg_bytes":            len(compiled.pkg_bytes),
            "arena_bytes":          compiled.header.arena_bytes,
            "input_bytes":          compiled.header.input_bytes,
            "output_bytes":         compiled.header.output_bytes,
            "num_layers":           compiled.header.num_layers,
            **ops_info,
        }
        workloads[arch] = {
            "pkg_bytes":   compiled.pkg_bytes,
            "inputs_i8":   in_q_arr,
            "expected_i8": exp_q_arr,
            "labels_u8":   y_labels,
        }

    return models_meta, workloads


def stage_batch_jobs(stager: DDRMemoryStager, workloads: dict, num_samples: int) -> tuple[bytes, list[dict]]:
    """Stage model packages, inputs, output buffers, and pre-queued `JobTable` into DDR."""
    pkg_addrs = {
        arch: stager.stage_bytes(f"mnist_{arch}_pkg", workloads[arch]["pkg_bytes"])
        for arch in ("mlp", "cnn")
    }

    runs_spec = [
        ("mnist_mlp",          "mlp", 0),
        ("mnist_cnn",          "cnn", 0),
        ("mnist_cnn_multik32", "cnn", 32),
    ]
    jobs: list[JobDesc] = []
    expected_records: list[dict] = []
    job_id = 1

    in_addrs_by_arch: dict[str, list[int]] = {}
    for arch in ("mlp", "cnn"):
        in_addrs_by_arch[arch] = [
            stager.stage_bytes(f"{arch}_in_{s}", workloads[arch]["inputs_i8"][s].tobytes())
            for s in range(num_samples)
        ]

    for run_name, arch, max_k_chunk in runs_spec:
        out_len = int(workloads[arch]["expected_i8"].shape[1])
        for s in range(num_samples):
            out_addr = stager.alloc_buffer(f"{run_name}_out_{s}", out_len, fill=0x5A)
            jobs.append(
                JobDesc(
                    job_id      = job_id,
                    state       = int(JobState.PENDING),
                    priority    = 0,
                    submit_seq  = job_id - 1,
                    pkg_addr    = pkg_addrs[arch],
                    pkg_bytes   = len(workloads[arch]["pkg_bytes"]),
                    input_addr  = in_addrs_by_arch[arch][s],
                    output_addr = out_addr,
                    max_k_chunk = max_k_chunk,
                )
            )
            expected_records.append({
                "slot_idx":    len(jobs) - 1,
                "job_id":      job_id,
                "run_name":    run_name,
                "arch":        arch,
                "max_k_chunk": max_k_chunk,
                "pkg_addr":    pkg_addrs[arch],
                "out_addr":    out_addr,
                "out_bytes":   out_len,
                "expected_i8": workloads[arch]["expected_i8"][s],
                "label":       int(workloads[arch]["labels_u8"][s]),
            })
            job_id += 1

    capacity = max(64, len(jobs) + 8)
    hdr = JobTableHeader(
        capacity            = capacity,
        boot_pending        = len(jobs),
        default_arena_addr  = stager.default_arena_addr,
        default_arena_bytes = stager.default_arena_bytes,
        next_seq            = len(jobs),
    )
    return pack_job_table(hdr, jobs, capacity=capacity), expected_records


def summarize_batch_results(
    slots: list[JobDesc],
    outputs_by_job: dict[int, np.ndarray],
    expected_records: list[dict],
    models_meta: dict,
    sys_clk_freq: int,
) -> tuple[bool, int, int, dict]:
    """Compare hardware job outputs byte-for-byte against U3 and compute per-model GOPS telemetry."""
    grouped: dict[str, list[tuple[dict, JobDesc, np.ndarray]]] = {}
    for rec in expected_records:
        grouped.setdefault(rec["run_name"], []).append(
            (rec, slots[rec["slot_idx"]], outputs_by_job[rec["job_id"]])
        )

    total_checked    = 0
    total_mismatches = 0
    all_jobs_ok      = True
    model_runs       = {}

    for run_name, items in grouped.items():
        arch        = items[0][0]["arch"]
        max_k_chunk = items[0][0]["max_k_chunk"]
        meta        = models_meta[arch]
        samples     = len(items)

        checked = mismatches = max_diff = u3_top1 = label_top1 = 0
        tot_cpu = tot_hw = tot_stall = 0

        for rec, slot, got_i8 in items:
            if slot.state != int(JobState.DONE) or slot.result_rc != 0:
                all_jobs_ok = False
            exp_i8 = rec["expected_i8"]
            diffs  = np.abs(got_i8.astype(np.int32) - exp_i8.astype(np.int32))
            checked    += int(diffs.size)
            mismatches += int(np.count_nonzero(diffs))
            max_diff    = max(max_diff, int(diffs.max(initial=0)))
            if int(got_i8.argmax()) == int(exp_i8.argmax()):
                u3_top1 += 1
            if int(got_i8.argmax()) == rec["label"]:
                label_top1 += 1
            tot_cpu   += int(slot.cpu_cycles)
            tot_hw    += int(slot.hw_cycles)
            tot_stall += int(slot.hw_stall_cycles)

        total_checked    += checked
        total_mismatches += mismatches

        cpu_inf   = tot_cpu / samples
        hw_inf    = tot_hw / samples
        st_inf    = tot_stall / samples
        pad_ops   = meta["padded_ops_per_inf"]
        log_ops   = meta["logical_ops_per_inf"]

        model_runs[run_name] = {
            "model":                   run_name,
            "max_k_chunk":             max_k_chunk,
            "samples":                 samples,
            "checked_bytes":           checked,
            "mismatches":              mismatches,
            "max_abs_diff":            max_diff,
            "u3_top1_matches":         u3_top1,
            "label_matches":           label_top1,
            "total_cpu_cycles":        tot_cpu,
            "total_hw_cycles":         tot_hw,
            "total_hw_stall_cycles":   tot_stall,
            "cpu_cycles_per_inf":      round(cpu_inf, 1),
            "hw_cycles_per_inf":       round(hw_inf, 1),
            "hw_stall_cycles_per_inf": round(st_inf, 1),
            "hw_stall_pct":            round((100.0 * st_inf / hw_inf) if hw_inf > 0 else 0.0, 2),
            "e2e_latency_ms":          round((cpu_inf * 1e3) / sys_clk_freq, 4),
            "hw_tile_time_ms":         round((hw_inf * 1e3) / sys_clk_freq, 4),
            "hw_padded_gops":          round((pad_ops * sys_clk_freq) / (hw_inf * 1e9) if hw_inf > 0 else 0.0, 4),
            "hw_logical_gops":         round((log_ops * sys_clk_freq) / (hw_inf * 1e9) if hw_inf > 0 else 0.0, 4),
            "e2e_logical_gops":        round((log_ops * sys_clk_freq) / (cpu_inf * 1e9) if cpu_inf > 0 else 0.0, 4),
        }

    return all_jobs_ok and (total_mismatches == 0), total_checked, total_mismatches, model_runs


def verify_live_dynamic_ops(
    client: LXSLClient,
    stager: DDRMemoryStager,
    workloads: dict,
    expected_records: list[dict],
) -> dict:
    """Verify live `PING`, slot reclamation (`REMOVE_JOB`), and dynamic `WRITE_MEM` + `ADD_JOB`."""
    pong = client.ping()
    if pong != b"PONG":
        raise RuntimeError(f"Unexpected PING response: {pong!r}")

    # 1. Reclaim finished slot 0 (`job_id=1`) while scheduler is running idle.
    rem_rc, rem_slot, _rem_pending = client.remove_job(expected_records[0]["job_id"])

    # 2. Upload a fresh input buffer and dynamically enqueue 1 MLP + 1 CNN job over UART.
    dyn_in_addr  = stager.alloc_buffer("dyn_in", 784)
    dyn_out_mlp  = stager.alloc_buffer("dyn_out_mlp", 10, fill=0xA5)
    dyn_out_cnn  = stager.alloc_buffer("dyn_out_cnn", 10, fill=0xA5)
    pkg_addrs    = {r["arch"]: r["pkg_addr"] for r in expected_records}

    client.write_mem(dyn_in_addr, workloads["mlp"]["inputs_i8"][0].tobytes())
    client.write_mem(dyn_out_mlp, b"\xA5" * 10)
    add_mlp_rc, mlp_slot, _ = client.add_job(
        JobDesc(job_id=9001, priority=5, pkg_addr=pkg_addrs["mlp"], input_addr=dyn_in_addr, output_addr=dyn_out_mlp)
    )
    client.wait_until_idle()
    got_mlp = np.frombuffer(client.read_mem(dyn_out_mlp, 10), dtype=np.int8)

    client.write_mem(dyn_in_addr, workloads["cnn"]["inputs_i8"][0].tobytes())
    client.write_mem(dyn_out_cnn, b"\xA5" * 10)
    add_cnn_rc, cnn_slot, _ = client.add_job(
        JobDesc(job_id=9002, priority=10, pkg_addr=pkg_addrs["cnn"], input_addr=dyn_in_addr, output_addr=dyn_out_cnn)
    )
    st_after = client.wait_until_idle()
    got_cnn  = np.frombuffer(client.read_mem(dyn_out_cnn, 10), dtype=np.int8)

    mlp_exact = bool(np.array_equal(got_mlp, workloads["mlp"]["expected_i8"][0]))
    cnn_exact = bool(np.array_equal(got_cnn, workloads["cnn"]["expected_i8"][0]))
    ok = (rem_rc == 0) and (add_mlp_rc == 0) and (add_cnn_rc == 0) and mlp_exact and cnn_exact
    return {
        "ok":            ok,
        "reclaimed_slot": rem_slot,
        "dyn_mlp_slot":  mlp_slot,
        "dyn_cnn_slot":  cnn_slot,
        "mlp_bit_exact": mlp_exact,
        "cnn_bit_exact": cnn_exact,
        "final_status":  st_after,
    }


def main():
    p = argparse.ArgumentParser(description="LiteXNN Hardware Benchmark & Scheduler Verification Runner.")
    p.add_argument("--build-dir",     default="/tmp/opencode/litexnn/soc_xc7k70t", type=Path, help="LiteX SoC build directory.")
    p.add_argument("--work-dir",      default="/tmp/opencode/litexnn/hw_test_work", type=Path, help="Scratch directory for models & firmware.")
    p.add_argument("--port",          default="/dev/ttyUSB0", help="Serial UART device.")
    p.add_argument("--baud",          default=115200, type=int, help="Serial UART baudrate.")
    p.add_argument("--load",          action="store_true", help="Load bitstream into volatile FPGA SRAM before running.")
    p.add_argument("--build-fw-only", action="store_true", help="Build scheduler firmware & model packages without opening UART.")
    p.add_argument("--export-sdcard", default=None, type=Path, help="Optional directory to export SDCard boot.json + binary bundle.")
    p.add_argument("--tile-m",        default=16, type=int)
    p.add_argument("--tile-n",        default=16, type=int)
    p.add_argument("--tile-k",        default=16, type=int)
    p.add_argument("--simd-k",        default=8, type=int)
    p.add_argument("--lanes-n",       default=8, type=int)
    p.add_argument("--dma-bus-width", default=128, type=int)
    p.add_argument("--samples",       default=16, type=int)
    p.add_argument("--n-train",       default=1200, type=int)
    p.add_argument("--epochs",        default=6, type=int)
    p.add_argument("--out-json",      default=None, type=Path)
    args = p.parse_args()

    _csrs, constants = parse_csr_csv(args.build_dir / "csr.csv")
    sys_clk_freq     = int(constants.get("config_clock_frequency", 100_000_000))
    hw_cfg = HardwareConfig(
        tile_m=args.tile_m, tile_n=args.tile_n, tile_k=args.tile_k,
        simd_k=args.simd_k, lanes_n=args.lanes_n, dma_bus_width=args.dma_bus_width,
    )

    print(f"[1/5] Building generic RV32 scheduler firmware into {args.work_dir / 'firmware'}...")
    fw_info  = build_scheduler_firmware(args.build_dir, args.work_dir / "firmware")
    fw_bytes = Path(fw_info["bin_path"]).read_bytes()
    print(f"      Built model-agnostic {fw_info['bin_path']} ({fw_info['bin_bytes']} bytes).")

    print(f"[2/5] Compiling MNIST MLP + CNN INT8 QDQ packages & staging DDR job layout...")
    models_meta, workloads = compile_mnist_workloads(
        args.work_dir, hw_cfg, num_samples=args.samples, n_train=args.n_train, epochs=args.epochs
    )
    stager = DDRMemoryStager()
    table_bytes, expected_records = stage_batch_jobs(stager, workloads, num_samples=args.samples)

    if args.export_sdcard is not None:
        sd_segs = [*stager.named_segments, ("job_table", stager.table_addr, table_bytes)]
        manifest = export_sdcard_bundle(args.export_sdcard, fw_bytes, sd_segs, boot_addr=stager.main_ram_base)
        print(f"      Exported SDCard boot bundle to {manifest}")

    if args.build_fw_only:
        return

    all_segments = [
        (stager.main_ram_base, fw_bytes),
        *stager.sfl_segments,
        (stager.table_addr, table_bytes),
    ]
    total_upload_bytes = sum(len(b) for _, b in all_segments)

    ser = serial.Serial(args.port, args.baud, timeout=0.05, write_timeout=2.0)
    try:
        if args.load:
            ser.reset_input_buffer()
            load_sram_bitstream(args.build_dir)

        print(f"[3/5] Synchronizing with LiteX BIOS on {args.port} ({args.baud} baud)...")
        sync_bios_prompt(ser, timeout=25.0)

        print(f"[4/5] Staging {len(all_segments)} DDR segments ({total_upload_bytes} bytes) & booting scheduler...")
        up_sec    = upload_segments_and_boot_sfl(ser, all_segments, jump_addr=stager.main_ram_base)
        boot_info = wait_scheduler_ready(ser, timeout=15.0)
        client    = LXSLClient(ser)
        idle_st   = client.wait_until_idle(timeout=30.0)

        raw_tbl = client.read_mem(stager.table_addr, len(table_bytes))
        tbl_hdr, slots = unpack_job_table(raw_tbl)
        outputs_by_job = {
            rec["job_id"]: np.frombuffer(client.read_mem(rec["out_addr"], rec["out_bytes"]), dtype=np.int8).copy()
            for rec in expected_records
        }

        print("[5/5] Verifying live dynamic job submission & slot management over LXSL...")
        dyn_report = verify_live_dynamic_ops(client, stager, workloads, expected_records)
    finally:
        ser.close()

    batch_ok, checked_bytes, mismatches, model_runs = summarize_batch_results(
        slots, outputs_by_job, expected_records, models_meta, sys_clk_freq
    )
    passed = (
        batch_ok
        and dyn_report["ok"]
        and tbl_hdr.failed_jobs == 0
        and tbl_hdr.completed_jobs == len(expected_records)
    )

    report = {
        "passed":              passed,
        "sys_clk_hz":          sys_clk_freq,
        "firmware_bytes":      fw_info["bin_bytes"],
        "staged_upload_bytes": total_upload_bytes,
        "upload_seconds":      round(up_sec, 3),
        "hw_caps":             boot_info["hw_caps"],
        "sched_ready":         boot_info["sched_ready"],
        "batch_status":        idle_st,
        "checked_bytes":       checked_bytes,
        "mismatches":          mismatches,
        "models_meta":         models_meta,
        "model_runs":          model_runs,
        "dynamic_ops":         dyn_report,
    }
    out_json = args.out_json or (args.work_dir / "hw_test_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SUMMARY] passed={passed} checked_bytes={checked_bytes} mismatches={mismatches} dynamic_ok={dyn_report['ok']}")
    print(f"Saved hardware verification report to {out_json}")

    if not passed:
        raise SystemExit("LiteXNN on-board scheduler hardware verification FAILED!")


if __name__ == "__main__":
    main()
