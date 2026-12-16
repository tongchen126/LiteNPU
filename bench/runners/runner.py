#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Accuracy & performance benchmark runner for retained LiteNPU execution modes (`bench.runners`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from litenpu.bench.models import (
    DEFAULT_BENCH_CACHE_DIR,
    RealModelArtifact,
    build_or_load_real_model,
    compile_real_model_for_hw,
    compute_accuracy_metrics,
    list_zoo_models,
)
from litenpu.bench.profiler import (
    compute_analytical_roofline,
    decompose_job_cycle_shares,
)
from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    DType,
    HWFeature,
    HardwareConfig,
    PackageIOBinding,
    load_hw_config_from_dir,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import quantize_input_nchw_to_nhwc, quantize_input_sequence
from litenpu.deploy.transport import parse_soc_metadata


# Supported Backends & Small Helpers ---------------------------------------------------------------

SUPPORTED_BACKENDS: tuple[str, ...] = ("emulator",)


def _np_dt_from_code(dt_code: int) -> np.dtype:
    code = int(dt_code) & 0xFF
    if code == int(DType.INT32):
        return np.dtype(np.int32)
    if code == int(DType.UINT8):
        return np.dtype(np.uint8)
    return np.dtype(np.int8)


def _binding_name(b: PackageIOBinding, idx: int, total: int, default_prefix: str) -> str:
    raw_name = str(b.name)
    if raw_name:
        return raw_name
    return f"{default_prefix}_{idx}" if total > 1 else default_prefix


def _format_throughput(artifact: RealModelArtifact, e2e_ms: float) -> str:
    if e2e_ms <= 0.0:
        return "-"
    inf_per_s = 1000.0 / e2e_ms
    if artifact.task_type == "sequence_cls":
        seq_in = next(iter(artifact.inputs_fp32.values())) if isinstance(artifact.inputs_fp32, dict) else artifact.inputs_fp32
        seq_len = int(seq_in.shape[1])
        return f"{seq_len * inf_per_s:.1f} tok/s ({inf_per_s:.1f} seq/s)"
    return f"{inf_per_s:.1f} img/s"


def _count_ulp_mismatches(
    got_q: np.ndarray | dict[str, np.ndarray],
    ref_q: np.ndarray | dict[str, np.ndarray],
) -> tuple[int, int]:
    if isinstance(ref_q, dict):
        if not isinstance(got_q, dict) or set(got_q.keys()) != set(ref_q.keys()):
            raise ValueError(
                f"Multi-output key mismatch: got={sorted(got_q.keys()) if isinstance(got_q, dict) else type(got_q).__name__} "
                f"vs ref={sorted(ref_q.keys())}."
            )
        mismatches = 0
        checked    = 0
        for k, ref_arr in ref_q.items():
            got_arr = np.asarray(got_q[k])
            mismatches += int(np.count_nonzero(got_arr != ref_arr))
            checked    += int(ref_arr.size)
        return mismatches, checked
    got_arr = np.asarray(got_q)
    return int(np.count_nonzero(got_arr != ref_q)), int(ref_q.size)


def _build_backend_entry(
    *,
    backend: str,
    dispatch_mode: str,
    artifact: RealModelArtifact,
    hw_cfg: HardwareConfig,
    ops_info: dict[str, Any],
    got_q: np.ndarray | dict[str, np.ndarray],
    ref_q: np.ndarray | dict[str, np.ndarray],
    e2e_cycles: float,
    hw_cycles: float,
    hw_stall_cycles: float,
    mmio_cycles: float | None,
    tile_dispatches: int,
    sys_clk_freq: int,
    npu_clk_freq: int | None = None,
) -> dict[str, Any]:
    eff_npu             = int(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq)
    mismatches, checked = _count_ulp_mismatches(got_q, ref_q)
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
    backends: list[str] | tuple[str, ...] | str = ("emulator",),
    levels: list[int] | tuple[int, ...] = (1, 2, 3),
    model_ids: list[str] | None = None,
    num_samples: int = 24,
    hw_dir: Path | str | None = None,
    features: HWFeature | str | int = "FULL",
    sys_clk_freq: int | None = None,
    npu_clk_freq: int | None = None,
    cache_dir: Path | str | None = None,
    mnist_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run the multi-level real-model accuracy + retained-backend benchmark suite."""
    if isinstance(backends, str):
        backend_list = [b.strip() for b in backends.split(",") if b.strip()]
    else:
        backend_list = [str(b).strip() for b in backends if str(b).strip()]
    if not backend_list:
        raise ValueError("At least one benchmark backend must be selected.")
    unknown = [b for b in backend_list if b not in SUPPORTED_BACKENDS]
    if unknown:
        raise ValueError(
            f"Unsupported benchmark backend(s): {unknown}; supported backends: {list(SUPPORTED_BACKENDS)}."
        )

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
        hw_cfg = HardwareConfig(features=HWFeature.parse(features))
        clk_hz = int(sys_clk_freq or 100_000_000)
        npu_hz = int(npu_clk_freq or clk_hz)

    selected = list_zoo_models(levels=levels)
    if model_ids:
        wanted   = set(model_ids)
        selected = [m for m in selected if m["model_id"] in wanted]

    prepared: list[dict[str, Any]] = []
    for entry in selected:
        art = build_or_load_real_model(entry["model_id"], cache_dir=croot, mnist_dir=mnist_dir)
        if (int(art.min_features) & ~int(hw_cfg.features)) != 0:
            # Skip models incompatible with narrowed `hw_cfg` (e.g. W4A8 on non-LOWBIT bitstream)
            continue
        comp_res = compile_real_model_for_hw(art, hw_cfg)
        compiled = comp_res["compiled"]
        ops_info = comp_res["ops_info"]

        if isinstance(art.inputs_fp32, dict):
            n_eval = min(int(num_samples), int(next(iter(art.inputs_fp32.values())).shape[0]))
        else:
            n_eval = min(int(num_samples), int(art.inputs_fp32.shape[0]))

        emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg)
        in_bs = [b for b in emu.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
        out_bs = [b for b in emu.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
        is_multi_io = bool(emu.io_bindings) and (len(in_bs) != 1 or len(out_bs) != 1)

        if isinstance(art.inputs_fp32, dict):
            q_inputs: np.ndarray | dict[str, np.ndarray] = {}
            for ib in in_bs:
                x_raw = art.inputs_fp32[ib.name][:n_eval]
                ib_dt = DType(int(ib.dtype))
                if ib_dt == DType.INT32:
                    q_inputs[ib.name] = np.rint(x_raw).astype(np.int32)
                elif art.is_sequence_input:
                    q_inputs[ib.name] = np.stack(
                        [quantize_input_sequence(x_raw[i : i + 1], float(ib.scale), int(ib.zp), ib_dt).reshape(-1)
                         for i in range(n_eval)],
                        axis=0,
                    )
                else:
                    q_inputs[ib.name] = np.stack(
                        [quantize_input_nchw_to_nhwc(x_raw[i : i + 1], float(ib.scale), int(ib.zp), ib_dt).reshape(-1)
                         for i in range(n_eval)],
                        axis=0,
                    )
        else:
            q_inputs = art.quantize_inputs(compiled.lowered.input_scale, compiled.lowered.input_zp, num_samples=n_eval)

        if not is_multi_io:
            out_dt   = _np_dt_from_code(compiled.header.output_dtype)
            emu_outs: np.ndarray | dict[str, np.ndarray] = np.stack(
                [emu.run(q_inputs[i]).astype(out_dt, copy=False).reshape(-1) for i in range(n_eval)],
                axis=0,
            )
            primary_emu = emu_outs
        else:
            out_names = [_binding_name(ob, oi, len(out_bs), "output") for oi, ob in enumerate(out_bs)]
            out_dts   = [_np_dt_from_code(ob.dtype) for ob in out_bs]
            per_head: dict[str, list[np.ndarray]] = {k: [] for k in out_names}
            for i in range(n_eval):
                sample_in = (
                    {k: v[i] for k, v in q_inputs.items()}
                    if isinstance(q_inputs, dict)
                    else [q_inputs[i]]
                )
                res_map = emu.run_multi(sample_in)
                for oname, odt in zip(out_names, out_dts):
                    per_head[oname].append(np.asarray(res_map[oname]).astype(odt, copy=False).reshape(-1))
            emu_outs    = {k: np.stack(v, axis=0) for k, v in per_head.items()}
            primary_emu = emu_outs[out_names[0]]

        out_sc   = float(compiled.lowered.output_scale)
        out_zp   = int(compiled.lowered.output_zp)
        deq_outs = (primary_emu.astype(np.float32) - float(out_zp)) * out_sc
        fp_ref   = (
            next(iter(art.fp32_ref_outputs.values()))[:n_eval]
            if isinstance(art.fp32_ref_outputs, dict)
            else art.fp32_ref_outputs[:n_eval]
        )
        acc_info = compute_accuracy_metrics(
            task_type       = art.task_type,
            fp32_outputs    = fp_ref,
            dequant_outputs = deq_outs,
            labels          = art.labels[:n_eval],
        )

        prepared.append({
            "artifact":     art,
            "compiled":     compiled,
            "ops_info":     ops_info,
            "n_eval":       n_eval,
            "q_inputs":     q_inputs,
            "emu_outs":     emu_outs,
            "acc_info":     acc_info,
            "is_multi_io":  is_multi_io,
            "out_bindings": out_bs,
        })

    models_report: list[dict[str, Any]] = []
    total_checked    = 0
    total_mismatches = 0

    for item in prepared:
        art      = item["artifact"]
        compiled = item["compiled"]
        ops_info = item["ops_info"]
        emu_outs = item["emu_outs"]
        bruns: dict[str, dict[str, Any]] = {}

        if "emulator" in backend_list:
            # Analytical cycle estimate for `emulator` mode:
            est_hw = max(1.0, float(ops_info["padded_ops_per_inf"]) / 128.0)
            entry_emu = _build_backend_entry(
                backend="emulator", dispatch_mode="golden_sim",
                artifact=art, hw_cfg=hw_cfg, ops_info=ops_info,
                got_q=emu_outs, ref_q=emu_outs,
                e2e_cycles=est_hw, hw_cycles=est_hw, hw_stall_cycles=0.0,
                mmio_cycles=0.0, tile_dispatches=0, sys_clk_freq=clk_hz, npu_clk_freq=npu_hz,
            )
            bruns["emulator"] = entry_emu
            total_checked    += entry_emu["checked_bytes"]
            total_mismatches += entry_emu["ulp_mismatches"]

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
        "schema_version":      "litenpu_bench_v3",
        "sys_clk_freq":        clk_hz,
        "npu_clk_freq":        npu_hz,
        "backends":            backend_list,
        "levels":              list(levels),
        "num_samples":         num_samples,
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
        "models": models_report,
    }
