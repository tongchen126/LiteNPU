#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compile + simulate every feature-compatibility matrix row and record the evidence.

For each catalog row the verifier:

1. builds the compact ONNX proxy and compiles it for the declared minimum `HWFeature` mask,
2. asserts the package's required-feature mask is covered by that hardware,
3. asserts every non-glue layer is `HW_ACCELERATED` (no feature-gated CPU fallback),
4. (optionally) proves minimality by compiling lower masks and showing they either fail to
   compile, still require missing bits, leave a feature-gated layer on the CPU, or add a soft-core
   `im2col` prepass (`LayerFlags.IM2COL_NEEDED`) that the declared mask removes,
5. (optionally) proves capability gating: loading the package on a reduced mask must be
   rejected by the v6 `GoldenTileEmulator` (runtime capability gating is verified separately),
6. runs the canonical `ir` / `emulator` / `mockplan` v6 software tiers through the
   reusable :class:`test.harness.pipeline.VerificationPipeline` and requires 0-ULP byte
   equality.

All compilation goes through the v6 ``compile_onnx_to_package`` / ``CompiledPackage`` API;
layer classification and payload checks use the emitted v6 ``Plan`` / normalized layout /
parsed package metadata rather than legacy package headers or descriptors.

Artifacts (ONNX, `.pkg.bin`, report JSON) are written under `build/` only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Iterable

if __package__ in (None, ""):
    # Allow `python3 test/model_matrix/verify.py` from any working directory without
    # assuming where the checkout lives.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from litenpu.common import (
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
)
from litenpu.compiler import GoldenTileEmulator, compile_onnx_to_package
from litenpu.compiler import plan_schema as ps
from test.harness.distributions import CANONICAL_DISTRIBUTIONS, generate_input_suite
from test.harness.pipeline import VerificationPipeline
from test.model_matrix.catalog import MatrixModel, get_matrix_catalog, select_matrix_models
from test.model_matrix.fps import estimate_decode_tokens_per_second, estimate_throughput, throughput_table


# Configuration ------------------------------------------------------------------------------------

#: Ops that are structural glue (metadata-only or trivially cheap) and are allowed to execute on
#: the soft core even when every compute-capable operator is accelerated.
GLUE_OPS: frozenset[OpType] = frozenset({
    OpType.FLATTEN_RESHAPE,
    OpType.PAD,
})

#: Canonical host software tiers supported by this suite (removed legacy tiers are rejected).
MATRIX_TIERS: tuple[str, ...] = ("ir", "emulator", "mockplan")

#: Mask candidates used for the minimality probe (the six usable presets + LOWBIT/FULL combos).
PROBE_MASKS: tuple[HWFeature, ...] = (
    HWFeature.CORE_BASE,
    HWFeature.POINTWISE,
    HWFeature.SPATIAL2D,
    HWFeature.CNN,
    HWFeature.TRANSFORMER,
    HWFeature.SEQ_TF,
    HWFeature.SPATIAL2D | HWFeature.TRANSFORMER,
    HWFeature.VIT,
    HWFeature.LOWBIT,
    HWFeature.POINTWISE | HWFeature.LOWBIT,
    HWFeature.CNN | HWFeature.LOWBIT,
    HWFeature.SEQ_TF | HWFeature.LOWBIT,
    HWFeature.FULL,
)


# Result Records -----------------------------------------------------------------------------------

@dataclass
class MatrixResult:
    """Per-model verification evidence."""

    name:                str
    reference:           str
    features:            str
    status:              str = "pending"
    tiers:               list[str] = field(default_factory=list)
    samples:              int = 0
    checked_bytes:        int = 0
    required_features:    str = ""
    hw_layers:            int = 0
    cpu_layers:           int = 0
    glue_layers:          int = 0
    hw_ops:               list[str] = field(default_factory=list)
    pkg_bytes:            int = 0
    im2col_layers:        int = 0
    minimal_mask_ok:      bool | None = None
    lower_masks_tested:   int = 0
    gating_masks_tested:  int = 0
    gating_masks_rejected: int = 0
    elapsed_s:            float = 0.0
    estimated_fps:        float = 0.0
    ideal_fps:            float = 0.0
    decode_tok_s:         float | None = None
    error:                str | None = None
    traceback:            str | None = None
    telemetry:            dict[str, Any] = field(default_factory=dict)


# Helpers ------------------------------------------------------------------------------------------

def _normalized_steps(compiled) -> tuple:
    """Return the v6 canonical normalized steps emitted for one compiled model."""
    layout = getattr(compiled, "normalized_layout", None)
    steps = tuple(getattr(layout, "steps", ()) or ())
    if not steps:
        raise AssertionError("v6 CompiledPackage is missing normalized_layout.steps")
    return steps


def _plan_steps(compiled) -> tuple:
    """Return emitted v6 Plan steps (after verifying plan/wire round-trip agreement)."""
    plan = getattr(compiled, "plan", None)
    parsed = getattr(compiled, "parsed_package", None)
    if plan is None or parsed is None:
        raise AssertionError("v6 CompiledPackage is missing Plan/ParsedPackage")
    plan_steps = tuple(plan.steps)
    parsed_steps = tuple(parsed.steps)
    if len(plan_steps) != len(parsed_steps):
        raise AssertionError(
            f"v6 Plan step count {len(plan_steps)} != parsed package step count {len(parsed_steps)}"
        )
    for idx, (pstep, wstep) in enumerate(zip(plan_steps, parsed_steps)):
        if (
            int(pstep.kind), int(pstep.engine_id), int(pstep.payload_kind),
            int(pstep.payload_offset), int(pstep.payload_size),
        ) != (
            int(wstep.kind), int(wstep.engine_id), int(wstep.payload_kind),
            int(wstep.payload_offset), int(wstep.payload_size),
        ):
            raise AssertionError(f"v6 Plan step {idx} differs from serialized/parsed step")
    return plan_steps


def _required_features(compiled) -> int:
    parsed = getattr(compiled, "parsed_package", None)
    if parsed is None:
        raise AssertionError("v6 CompiledPackage is missing parsed_package")
    return int(parsed.required_features)


def _validate_step_payload_refs(compiled, plan_steps) -> None:
    """Validate closed payload kinds and payload/OpRecord references into v6 CONSTANTS."""
    parsed = getattr(compiled, "parsed_package", None)
    layout = getattr(compiled, "normalized_layout", None)
    if parsed is None or layout is None:
        raise AssertionError("v6 CompiledPackage is missing parsed_package/normalized_layout")
    constants = bytes(parsed.constants)
    chdr = layout.constants_header
    tensor_count = len(parsed.tensors)
    for idx, step in enumerate(plan_steps):
        pk = int(step.payload_kind)
        if pk not in {int(ps.PayloadKind.NONE), int(ps.PayloadKind.GEMM)}:
            raise AssertionError(f"step {idx} has unknown payload_kind {pk}")
        off = int(step.payload_offset)
        size = int(step.payload_size)
        if off + size > len(constants):
            raise AssertionError(
                f"step {idx} payload range [{off}, {off + size}) exceeds CONSTANTS "
                f"size {len(constants)}"
            )
        if pk == int(ps.PayloadKind.GEMM):
            if size != 32:
                raise AssertionError(f"step {idx} GEMM payload_size {size} != 32")
            if off % 64 != 0:
                raise AssertionError(f"step {idx} GEMM payload_offset {off} is not 64B aligned")
            cp = ps.ComputePayload.unpack(constants[off:off + 32])
            if cp.params_size != 128 or cp.params_offset + cp.params_size > len(constants):
                raise AssertionError(
                    f"step {idx} GEMM params range [{cp.params_offset}, "
                    f"{cp.params_offset + cp.params_size}) invalid (size={cp.params_size})"
                )
            if cp.params_offset != off + 32:
                raise AssertionError(
                    f"step {idx} GEMM params_offset {cp.params_offset} != payload_offset+32"
                )
            if cp.reserved0 != 0 or cp.reserved1 != 0:
                raise AssertionError(f"step {idx} GEMM ComputePayload reserved fields non-zero")
            for ref_name in (
                "input_tensor", "input2_tensor", "weight_tensor", "output_tensor",
                "epilogue_tensor", "lut_tensor",
            ):
                ref = int(getattr(cp, ref_name))
                if ref != int(ps.GEMM_TENSOR_REF_NONE) and ref >= tensor_count:
                    raise AssertionError(
                        f"step {idx} GEMM {ref_name}={ref} out of range (tensors={tensor_count})"
                    )
        else:
            if size != 128:
                raise AssertionError(f"step {idx} NONE payload_size {size} != 128")
            expected_off = int(chdr.op_records_offset) + idx * 128
            if off != expected_off:
                raise AssertionError(
                    f"step {idx} NONE payload_offset {off} != OpRecord offset {expected_off}"
                )


def _partition_layers(compiled) -> tuple[list[str], int, int, int]:
    """Return (HW op names, hw layer count, glue layer count, feature-gated CPU layer count).

    Classification comes from the emitted v6 normalized/plan steps and validates that the
    wire-round-tripped plan preserves step kind/engine/payload classification.
    """
    norm_steps = _normalized_steps(compiled)
    plan_steps = _plan_steps(compiled)
    if len(plan_steps) < len(norm_steps):
        raise AssertionError(
            f"v6 Plan has {len(plan_steps)} steps for {len(norm_steps)} lowered layers"
        )
    # Contract: optional trailing final SYNC_RANGE (NOP) step only.
    for extra in plan_steps[len(norm_steps):]:
        if int(extra.kind) != int(ps.StepKind.SYNC_RANGE):
            raise AssertionError(
                f"unexpected trailing non-SYNC_RANGE v6 Plan step "
                f"kind={ps.StepKind(int(extra.kind)).name}"
            )
    hw_ops: list[str] = []
    hw = glue = gated = 0
    for idx, (nstep, pstep) in enumerate(zip(norm_steps, plan_steps)):
        kind = int(nstep.step_kind)
        if kind != int(pstep.kind):
            raise AssertionError(
                f"layer {idx} normalized step_kind {kind} != emitted plan kind {int(pstep.kind)}"
            )
        if int(nstep.engine_id) != int(pstep.engine_id):
            raise AssertionError(
                f"layer {idx} normalized engine_id {int(nstep.engine_id)} != "
                f"emitted plan engine_id {int(pstep.engine_id)}"
            )
        if int(nstep.payload_kind) != int(pstep.payload_kind):
            raise AssertionError(
                f"layer {idx} normalized payload_kind {int(nstep.payload_kind)} != "
                f"emitted plan payload_kind {int(pstep.payload_kind)}"
            )
        if kind not in {int(v) for v in ps.StepKind}:
            raise AssertionError(f"layer {idx} has unknown step kind {kind}")
        if int(pstep.payload_kind) not in {int(ps.PayloadKind.NONE), int(ps.PayloadKind.GEMM)}:
            raise AssertionError(f"layer {idx} has unknown payload kind {int(pstep.payload_kind)}")
        op = OpType(int(nstep.op_type))
        layer_hw = bool(int(nstep.layer_desc.flags) & int(LayerFlags.HW_ACCELERATED))
        if (kind == int(ps.StepKind.COMPUTE_HW)) != layer_hw:
            raise AssertionError(
                f"layer {idx} ({op.name}) step kind {ps.StepKind(kind).name} disagrees with "
                f"HW_ACCELERATED flag={layer_hw}"
            )
        if kind == int(ps.StepKind.COMPUTE_HW):
            hw += 1
            hw_ops.append(op.name)
        elif op in GLUE_OPS:
            glue += 1
        else:
            gated += 1
    return sorted(set(hw_ops)), hw, glue, gated


def _gated_ops(compiled) -> list[str]:
    out: list[str] = []
    for nstep in _normalized_steps(compiled):
        if int(nstep.step_kind) == int(ps.StepKind.COMPUTE_HW):
            continue
        op = OpType(int(nstep.op_type))
        if op not in GLUE_OPS:
            out.append(op.name)
    return out


def _degraded_layers(compiled) -> int:
    """Count HW layers that still need a soft-core im2col materialization prepass.

    Without `SPATIAL2D`, k>1 convolutions can still dispatch to the HW GEMM but the surrounding
    im2col patch buffer is produced on the CPU (`LayerFlags.IM2COL_NEEDED`).  That is a real
    per-layer prepass, so the minimum-mask proof treats an increase in this count as a regression.
    """
    return sum(
        1 for nstep in _normalized_steps(compiled)
        if int(nstep.step_kind) == int(ps.StepKind.COMPUTE_HW)
        and (int(nstep.layer_desc.flags) & int(LayerFlags.IM2COL_NEEDED))
    )


def _lower_masks(declared: HWFeature) -> list[HWFeature]:
    """Masks strictly contained in `declared` that are still meaningful presets."""
    out: list[HWFeature] = []
    for mask in PROBE_MASKS:
        if mask == declared:
            continue
        if (int(mask) & int(declared)) != int(mask):
            continue
        if mask.bit_count() >= declared.bit_count():
            continue
        out.append(mask)
    return out


def _model_cfg(model: MatrixModel) -> HardwareConfig:
    """Reference verification hardware: 8x8 PE array, 16x16x16 tile, 128-bit DMA."""
    return HardwareConfig(
        features=model.features,
        tile_m=16, tile_n=16, tile_k=16,
        simd_k=8, lanes_n=8, dma_bus_width=128,
    )


def _build_samples(model: MatrixModel, compiled, distributions: Iterable[str], seed: int,
                   count: int) -> list:
    dists = [d for d in distributions if d in CANONICAL_DISTRIBUTIONS]
    if not dists:
        dists = ["uniform", "boundary"]
    return generate_input_suite(
        shape         = tuple(compiled.graph_ir.input_nchw_shape),
        in_scale      = compiled.graph_ir.input_scale,
        in_zp         = compiled.graph_ir.input_zp,
        in_dtype      = compiled.graph_ir.input_dtype,
        distributions = tuple(dists[:max(1, count)]),
        seed          = seed,
    )


def _probe_minimality(proto, model: MatrixModel, verbose: bool,
                      declared_degraded: int = 0) -> tuple[bool, int, str]:
    """Return (is_minimal, masks_tested, detail)."""
    tested = 0
    for mask in _lower_masks(model.features):
        tested += 1
        cfg = HardwareConfig(
            features=mask, tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
        )
        try:
            compiled = compile_onnx_to_package(proto, hw_config=cfg)
        except Exception as exc:  # noqa: BLE001 - a compile error is a valid rejection
            if verbose:
                print(f"    lower mask {mask:04x}: compile rejected ({type(exc).__name__})")
            continue
        _, _, _, gated = _partition_layers(compiled)
        degraded = _degraded_layers(compiled)
        req = _required_features(compiled)
        if gated == 0 and (req & ~int(mask)) == 0 and degraded <= declared_degraded:
            return False, tested, (
                f"lower mask 0x{int(mask):02x} already accelerates every layer "
                f"(required=0x{req:02x}, im2col={degraded} <= {declared_degraded})"
            )
        if verbose:
            print(f"    lower mask {mask:04x}: gated_layers={gated} "
                  f"im2col_layers={degraded} required=0x{req:02x}")
    return True, tested, ""


# Single-model Verification ------------------------------------------------------------------------

def verify_matrix_model(
    model: MatrixModel,
    *,
    tiers: tuple[str, ...] = ("ir", "emulator", "mockplan"),
    distributions: tuple[str, ...] = ("uniform", "boundary"),
    work_dir: Path | str | None = None,
    check_minimal: bool = True,
    check_gating: bool = True,
    seed: int = 2026,
    verbose: bool = False,
) -> MatrixResult:
    """Compile and verify one matrix row; never raises (failures are recorded)."""
    work_root = Path(work_dir) if work_dir is not None else get_build_dir("model_matrix")
    model_dir = work_root / model.name
    model_dir.mkdir(parents=True, exist_ok=True)
    # Share one pipeline workspace per feature/config across rows.
    pipeline_dir = work_root / "_pipeline"
    pipeline_dir.mkdir(parents=True, exist_ok=True)

    est = estimate_throughput(model)
    result = MatrixResult(
        name         = model.name,
        reference    = model.reference,
        features     = model.features_expr,
        tiers        = list(tiers),
        estimated_fps= round(est.estimated_fps, 3),
        ideal_fps    = round(est.ideal_fps, 3),
        decode_tok_s = (round(estimate_decode_tokens_per_second(model), 3)
                        if model.family == "llm" else None),
    )
    t0 = time.perf_counter()

    try:
        if verbose:
            print(f"[{model.name}] building proxy + compiling for {model.features_expr}")
        proto = model.build_fn()
        cfg   = _model_cfg(model)

        t_compile = time.perf_counter()
        compiled = compile_onnx_to_package(proto, hw_config=cfg)
        compile_s = time.perf_counter() - t_compile

        hw_ops, hw, glue, gated = _partition_layers(compiled)
        degraded = _degraded_layers(compiled)
        _validate_step_payload_refs(compiled, _plan_steps(compiled))
        req = _required_features(compiled)
        result.required_features = HWFeature.format_expr(HWFeature(req))
        result.hw_layers  = hw
        result.cpu_layers = glue + gated
        result.glue_layers = glue
        result.im2col_layers = degraded
        result.hw_ops     = hw_ops
        result.pkg_bytes  = len(compiled.pkg_bytes)
        result.telemetry["compile_s"] = round(compile_s, 3)

        if (req & ~int(model.features)) != 0:
            raise AssertionError(
                f"package requires 0x{req:02x} "
                f"({HWFeature.format_expr(HWFeature(req))}) but catalog declares "
                f"0x{int(model.features):02x} ({model.features_expr})"
            )
        if gated:
            bad = _gated_ops(compiled)
            raise AssertionError(
                f"{gated} feature-gated layer(s) fell back to the CPU on "
                f"{model.features_expr}: {bad}"
            )

        # --- Minimality probe -------------------------------------------------------------
        if check_minimal:
            ok, tested, detail = _probe_minimality(proto, model, verbose, degraded)
            result.minimal_mask_ok    = ok
            result.lower_masks_tested = tested
            if not ok:
                raise AssertionError(f"declared mask is not minimal: {detail}")

        # --- Capability gating ------------------------------------------------------------
        if check_gating:
            for mask in _lower_masks(model.features):
                bad_cfg = HardwareConfig(
                    features=mask, tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
                )
                if (req & ~int(mask)) == 0:
                    continue
                result.gating_masks_tested += 1
                try:
                    GoldenTileEmulator(compiled.pkg_bytes, hw_config=bad_cfg)
                except ValueError:
                    result.gating_masks_rejected += 1
                else:
                    raise AssertionError(
                        f"GoldenTileEmulator accepted the package on reduced mask "
                        f"0x{int(mask):02x}"
                    )

        # --- 0-ULP simulation tiers -------------------------------------------------------
        pipeline = VerificationPipeline(work_dir=pipeline_dir)
        onnx_path = model_dir / "onnx_models" / f"{model.name}.onnx"
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        import onnx as _onnx
        _onnx.save(proto, str(onnx_path))

        samples = _build_samples(model, compiled, distributions, seed, 2)
        records, fb_n, caps_n = pipeline.verify_compiled_model(
            name                  = model.name,
            compiled              = compiled,
            hw_cfg                = cfg,
            samples               = samples,
            tiers                 = tiers,
            scale                 = "matrix-proxy",
            alignment             = "matrix-proxy",
            max_k_chunk           = 0,
            onnx_path             = str(onnx_path),
        )
        result.samples       = len(records)
        result.checked_bytes = int(sum(r.checked_bytes for r in records))
        result.telemetry["fallbacks_verified"] = fb_n
        result.telemetry["caps_gates_verified"] = caps_n
        result.status = "pass"
    except Exception as exc:  # noqa: BLE001 - report, don't abort the whole matrix
        result.status = "fail"
        result.error  = f"{type(exc).__name__}: {exc}"
        result.traceback = traceback.format_exc()
        if verbose:
            print(f"[{model.name}] FAIL: {result.error}")
    finally:
        result.elapsed_s = round(time.perf_counter() - t0, 2)
    return result


# Batch Runner -------------------------------------------------------------------------------------

def run_matrix_verification(
    models: list[MatrixModel] | None = None,
    *,
    tiers: tuple[str, ...] | str = ("ir", "emulator", "mockplan"),
    distributions: tuple[str, ...] | str = ("uniform", "boundary"),
    work_dir: Path | str | None = None,
    check_minimal: bool = True,
    check_gating: bool = True,
    seed: int = 2026,
    verbose: bool = True,
) -> dict[str, Any]:
    """Verify a list of matrix rows and return a JSON-friendly report."""
    if models is None:
        models = list(get_matrix_catalog().values())
    raw_tiers = [t.strip().lower() for t in (
        tiers.split(",") if isinstance(tiers, str) else tiers
    ) if t.strip()]
    unsupported = [t for t in raw_tiers if t not in MATRIX_TIERS]
    if unsupported:
        raise ValueError(
            f"Tier(s) {unsupported} are not supported by the matrix suite; "
            f"use {MATRIX_TIERS}."
        )
    norm_tiers = VerificationPipeline.normalize_tiers(raw_tiers)
    norm_dists = (
        tuple(d.strip() for d in distributions.split(",") if d.strip())
        if isinstance(distributions, str) else tuple(distributions)
    )

    work_root = Path(work_dir) if work_dir is not None else get_build_dir("model_matrix")
    work_root.mkdir(parents=True, exist_ok=True)

    results: list[MatrixResult] = []
    t0 = time.perf_counter()
    for idx, model in enumerate(models, start=1):
        if verbose:
            print(f"\n=== [{idx}/{len(models)}] {model.name} "
                  f"({model.reference}) features={model.features_expr} ===")
        res = verify_matrix_model(
            model,
            tiers=norm_tiers, distributions=norm_dists, work_dir=work_root,
            check_minimal=check_minimal, check_gating=check_gating, seed=seed,
            verbose=verbose,
        )
        results.append(res)
        if verbose:
            print(f"[{model.name}] {res.status.upper()} in {res.elapsed_s}s "
                  f"(hw={res.hw_layers} glue={res.glue_layers} "
                  f"checked={res.checked_bytes}B)")

    passed = [r for r in results if r.status == "pass"]
    failed = [r for r in results if r.status != "pass"]
    report = {
        "passed":              not failed,
        "total_models":        len(results),
        "passed_models":       len(passed),
        "failed_models":       len(failed),
        "tiers":               norm_tiers,
        "distributions":       list(norm_dists),
        "total_checked_bytes": int(sum(r.checked_bytes for r in results)),
        "elapsed_s":           round(time.perf_counter() - t0, 2),
        "results":             [asdict(r) for r in results],
        "throughput":          throughput_table(models),
    }
    return report


# CLI ----------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the LiteNPU feature-compatibility matrix under simulation.",
    )
    parser.add_argument("--models", default=None,
                        help="Comma-separated matrix model names (default: all).")
    parser.add_argument("--families", default=None,
                        help="Comma-separated families (e.g. classification,detection,llm).")
    parser.add_argument("--cnn-only", action="store_true", help="Only CNN/category rows.")
    parser.add_argument("--tiers", default="ir,emulator,mockplan",
                        help="Comma-separated canonical tiers from ir,emulator,mockplan "
                             "(default: ir,emulator,mockplan).")
    parser.add_argument("--distributions", default="uniform,boundary",
                        help="Comma-separated input distributions (default: uniform,boundary).")
    parser.add_argument("--work-dir", default=None,
                        help="Artifact directory (default: build/model_matrix).")
    parser.add_argument("--out-json", default=None, help="Write the full report JSON here.")
    parser.add_argument("--no-minimal-check", action="store_true",
                        help="Skip the lower-mask minimality proof (faster).")
    parser.add_argument("--no-gating", action="store_true",
                        help="Skip the reduced-mask emulator rejection gate.")
    parser.add_argument("--list", action="store_true", help="List matrix rows and exit.")
    parser.add_argument("--throughput", action="store_true",
                        help="Print the 16x16 @ 133 MHz throughput table and exit.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.models.split(",")] if args.models else None
    families = [f.strip() for f in args.families.split(",")] if args.families else None
    models = select_matrix_models(names=names, families=families, cnn_only=args.cnn_only)

    if args.list:
        for m in models:
            print(f"{m.name:24s} {m.features_expr:16s} {m.reference}")
        return 0

    if args.throughput:
        for row in throughput_table(models):
            print(json.dumps(row))
        return 0

    report = run_matrix_verification(
        models,
        tiers=args.tiers,
        distributions=args.distributions,
        work_dir=args.work_dir,
        check_minimal=not args.no_minimal_check,
        check_gating=not args.no_gating,
        seed=args.seed,
        verbose=not args.quiet,
    )

    out_json = Path(args.out_json) if args.out_json else (
        Path(args.work_dir or get_build_dir("model_matrix")) / "matrix_report.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[MATRIX {'PASS' if report['passed'] else 'FAIL'}] "
          f"models={report['passed_models']}/{report['total_models']} "
          f"tiers={report['tiers']} checked_bytes={report['total_checked_bytes']} "
          f"elapsed={report['elapsed_s']}s")
    print(f"Report: {out_json}")
    for res in report["results"]:
        if res["status"] != "pass":
            print(f"  FAIL {res['name']}: {res['error']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
