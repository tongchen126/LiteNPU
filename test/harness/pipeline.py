#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Multi-tier 0-ULP byte-exact consistency pipeline & fallback verifier for `LiteNPU`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnx

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.compiler import (
    CompiledPackage,
    GoldenTileEmulator,
    compile_onnx_to_package,
)
from test.harness.backends import (
    LITENPU_ERR_HW_CAPS_MISMATCH,
    HostCSWRuntime,
    MigenRTLRunner,
    VivadoXSimRunner,
    retarget_hw_config,
    run_golden_emulator,
    run_ir_reference,
    run_onboard_fpga_batch,
)
from test.harness.distributions import (
    CANONICAL_DISTRIBUTIONS,
    InputSample,
    generate_input_suite,
    load_mnist_samples,
    quantize_for_graph,
)
from test.harness.models import ModelSpec


# Constants & Diagnostics --------------------------------------------------------------------------

ALL_TIERS: tuple[str, ...] = ("ir", "emulator", "mockplan", "c_sw", "migen_sim", "xsim", "fpga")
MIGEN_SIM_OPT_IN_ENV = "LITENPU_HARNESS_ALLOW_MIGEN_SIM"
_MIGEN_SIM_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def migen_sim_opt_in_enabled(allow_flag: bool = False) -> bool:
    """Return True when explicit opt-in for Python `migen_sim` is active."""
    if allow_flag:
        return True
    return os.environ.get(MIGEN_SIM_OPT_IN_ENV, "").strip().lower() in _MIGEN_SIM_TRUE_VALUES


def guard_migen_sim_request(
    tiers: list[str] | tuple[str, ...] | str,
    *,
    scales: tuple[str, ...] | list[str] = (),
    sample_count: int | None = None,
    model_count: int | None = None,
    allow_migen_sim: bool = False,
) -> None:
    """Reject medium/large/multi-sample `migen_sim` sweeps unless explicitly opted in."""
    raw = [t.strip().lower() for t in (tiers.split(",") if isinstance(tiers, str) else tiers) if t.strip()]
    if "migen_sim" not in raw:
        return
    if migen_sim_opt_in_enabled(allow_migen_sim):
        return

    heavy_scales = sorted({str(s).lower() for s in scales if str(s).lower() in ("medium", "large")})
    reasons: list[str] = []
    if heavy_scales:
        reasons.append(f"scale(s)={','.join(heavy_scales)}")
    if model_count is not None and model_count > 1:
        reasons.append(f"models={model_count}")
    if sample_count is not None and sample_count > 1:
        reasons.append(f"samples={sample_count}")
    if reasons:
        raise ValueError(
            "Refusing Python migen.sim (tier 'migen_sim') for "
            + ", ".join(reasons)
            + ": medium/large/multi-sample migen.sim sweeps are forbidden. "
            "Use explicit fast tiers such as 'ir,emulator,c_sw' or single-sample directed Vivado xsim; "
            f"pass --allow-migen-sim or set {MIGEN_SIM_OPT_IN_ENV}=1 only for an intentional small "
            "Migen run."
        )


class TierMismatchError(AssertionError):
    """Structured 0-ULP mismatch exception carrying per-element diff coordinates and telemetry."""

    def __init__(self, message: str, details: dict[str, Any]):
        super().__init__(message)
        self.details = details


def assert_0ulp_byte_exact(
    ref_arr: np.ndarray,
    got_arr: np.ndarray,
    *,
    model_name: str,
    features_expr: str,
    sample_name: str,
    ref_tier: str,
    got_tier: str,
    telemetry: dict[str, Any] | None = None,
) -> int:
    """Assert 0-ULP byte-for-byte equality between `ref_arr` and `got_arr`, returning checked byte count."""
    ref_flat = np.asarray(ref_arr).reshape(-1)
    got_flat = np.asarray(got_arr).reshape(-1)

    if ref_flat.dtype != got_flat.dtype or ref_flat.size != got_flat.size:
        details = {
            "model":      model_name,
            "features":   features_expr,
            "sample":     sample_name,
            "ref_tier":   ref_tier,
            "got_tier":   got_tier,
            "ref_dtype":  str(ref_flat.dtype),
            "got_dtype":  str(got_flat.dtype),
            "ref_bytes":  int(ref_flat.nbytes),
            "got_bytes":  int(got_flat.nbytes),
            "telemetry":  telemetry or {},
        }
        raise TierMismatchError(
            f"[0-ULP SHAPE/DTYPE MISMATCH] model={model_name} features={features_expr} sample={sample_name}: "
            f"{ref_tier}=({ref_flat.dtype}, {ref_flat.size}) vs {got_tier}=({got_flat.dtype}, {got_flat.size})",
            details,
        )

    diffs      = got_flat.astype(np.int32) - ref_flat.astype(np.int32)
    abs_diffs  = np.abs(diffs)
    mismatches = int(np.count_nonzero(abs_diffs))
    if mismatches > 0:
        max_ulp  = int(abs_diffs.max())
        bad_idxs = np.flatnonzero(abs_diffs)[:8]
        first_diffs = [
            {
                "flat_idx": int(i),
                "ref":      int(ref_flat[i]),
                "got":      int(got_flat[i]),
                "diff":     int(diffs[i]),
            }
            for i in bad_idxs
        ]
        details = {
            "model":         model_name,
            "features":      features_expr,
            "sample":        sample_name,
            "ref_tier":      ref_tier,
            "got_tier":      got_tier,
            "checked_bytes": int(ref_flat.nbytes),
            "mismatches":    mismatches,
            "max_abs_diff":  max_ulp,
            "first_diffs":   first_diffs,
            "telemetry":     telemetry or {},
        }
        raise TierMismatchError(
            f"[0-ULP BYTE MISMATCH] model={model_name} features={features_expr} sample={sample_name} "
            f"({ref_tier} vs {got_tier}): mismatches={mismatches}/{ref_flat.nbytes}, "
            f"max_abs_diff={max_ulp}, first_diffs={first_diffs}",
            details,
        )
    return int(ref_flat.nbytes)


# Report Containers --------------------------------------------------------------------------------

@dataclass
class SampleVerificationRecord:
    model_name:    str
    scale:         str
    alignment:     str
    features_expr: str
    sample_name:   str
    checked_bytes: int
    tiers:         list[str]
    telemetry:     dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationReport:
    passed:              bool
    tiers_requested:     list[str]
    total_models:        int
    total_samples:       int
    total_checked_bytes: int
    fallbacks_verified:  int
    caps_gates_verified: int
    records:             list[SampleVerificationRecord] = field(default_factory=list)
    xadc_telemetry:      dict[str, Any] = field(default_factory=dict)
    elapsed_s:           float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Main Multi-Tier Verification Pipeline ------------------------------------------------------------

class VerificationPipeline:
    """Reusable multi-tier 0-ULP verification engine for `unittest` suites and Phase Stage B runners."""

    def __init__(self, work_dir: Path | str = get_build_dir("harness", "pipeline")):
        if work_dir is None:
            work_dir = get_build_dir("harness", "pipeline")
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._c_sw: HostCSWRuntime | None     = None
        self._migen: MigenRTLRunner | None    = None
        self._xsim: VivadoXSimRunner | None   = None

    @property
    def c_sw(self) -> HostCSWRuntime:
        if self._c_sw is None:
            self._c_sw = HostCSWRuntime(self.work_dir)
        return self._c_sw

    @property
    def migen_rtl(self) -> MigenRTLRunner:
        if self._migen is None:
            self._migen = MigenRTLRunner(self.work_dir)
        return self._migen

    @property
    def xsim_rtl(self) -> VivadoXSimRunner:
        if self._xsim is None:
            self._xsim = VivadoXSimRunner(self.work_dir)
        return self._xsim

    @staticmethod
    def normalize_tiers(tiers: list[str] | tuple[str, ...] | str) -> list[str]:
        raw = [t.strip().lower() for t in (tiers.split(",") if isinstance(tiers, str) else tiers) if t.strip()]
        if "all" in raw:
            raise ValueError(
                "Tier 'all' is forbidden because it expands to slow Python migen.sim (tier 'migen_sim') "
                "and every hardware tier. Specify explicit tiers instead, e.g. 'ir,emulator,c_sw' "
                "(fast software) or 'ir,emulator,c_sw,xsim' (single-sample directed RTL)."
            )
        unknown = [t for t in raw if t not in ALL_TIERS]
        if unknown:
            raise ValueError(f"Unsupported verification tier(s) {unknown}; valid tiers: {ALL_TIERS}.")
        if len(raw) < 2:
            raise ValueError(f"At least 2 tiers are required for 0-ULP comparison, got {raw}.")
        return raw

    def _materialize_onnx_source(self, name: str, source: onnx.ModelProto | str | Path) -> str:
        if isinstance(source, onnx.ModelProto):
            out_p = self.work_dir / "onnx_models" / f"{name}.onnx"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            onnx.save(source, str(out_p))
            return str(out_p)
        return str(Path(source).resolve())

    def verify_compiled_model(
        self,
        *,
        name: str,
        compiled: CompiledPackage,
        hw_cfg: HardwareConfig,
        samples: list[InputSample],
        tiers: list[str] | tuple[str, ...] = ("ir", "emulator", "c_sw"),
        scale: str = "custom",
        alignment: str = "custom",
        max_k_chunk: int = 0,
        onnx_path: str | None = None,
        fallback_features: tuple[HWFeature, ...] = (),
        incompatible_features: tuple[HWFeature, ...] = (),
        expected_hw_ops: tuple[OpType, ...] = (),
        allow_migen_sim: bool = False,
    ) -> tuple[list[SampleVerificationRecord], int, int]:
        """Verify one compiled model across software/simulation tiers + optional fallback & caps gates."""
        norm_tiers = [t for t in self.normalize_tiers(tiers) if t != "fpga"]
        guard_migen_sim_request(
            norm_tiers,
            scales=(scale,),
            sample_count=len(samples),
            model_count=1,
            allow_migen_sim=allow_migen_sim,
        )

        if expected_hw_ops:
            hw_op_types = {
                OpType(d.op_type)
                for d in compiled.lowered.layer_descs
                if d.flags & int(LayerFlags.HW_ACCELERATED)
            }
            for exp_op in expected_hw_ops:
                if exp_op not in hw_op_types:
                    raise AssertionError(
                        f"[{name}] Expected {exp_op.name} to be HW_ACCELERATED under {hw_cfg.features_expr}, "
                        f"got HW ops {[o.name for o in sorted(hw_op_types)]}."
                    )

        mockplan_pkg: bytes | None = None
        if "mockplan" in norm_tiers:
            from litenpu.compiler.plan_builder import build_v6_plan_from_compiled, serialize_v6_plan
            from test.harness.mock_plan_runtime import load_v6_package

            try:
                built_v6 = build_v6_plan_from_compiled(compiled)
                v6_result = serialize_v6_plan(built_v6)
                mockplan_pkg = bytes(v6_result.pkg_bytes)
                load_v6_package(mockplan_pkg, hw_config=hw_cfg)
            except Exception as exc:
                raise ValueError(
                    f"[{name}] tier 'mockplan' requires a Phase 3A R1 GEMM-compatible v6 plan "
                    f"under {hw_cfg.features_expr!r}; v6 plan build/validation failed: {exc}"
                ) from exc

        caps_checked = 0
        for bad_feat in incompatible_features:
            bad_cfg = retarget_hw_config(hw_cfg, bad_feat)
            try:
                GoldenTileEmulator(compiled.pkg_bytes, hw_config=bad_cfg)
            except ValueError:
                pass
            else:
                raise AssertionError(
                    f"[{name}] GoldenTileEmulator failed to reject {hw_cfg.features_expr} pkg on {bad_cfg.features_expr}!"
                )
            rc_bad = self.c_sw.check_init(compiled.pkg_bytes, bad_cfg)
            if rc_bad != LITENPU_ERR_HW_CAPS_MISMATCH:
                raise AssertionError(
                    f"[{name}] C litenpu_init returned rc={rc_bad} instead of "
                    f"LITENPU_ERR_HW_CAPS_MISMATCH ({LITENPU_ERR_HW_CAPS_MISMATCH}) on {bad_cfg.features_expr}!"
                )
            if mockplan_pkg is not None:
                from test.harness.mock_plan_runtime import load_v6_package as load_v6_mockplan

                try:
                    load_v6_mockplan(mockplan_pkg, hw_config=bad_cfg)
                except Exception as exc:
                    if getattr(exc, "code", None) != LITENPU_ERR_HW_CAPS_MISMATCH:
                        raise AssertionError(
                            f"[{name}] mockplan loader rejected {bad_cfg.features_expr} with "
                            f"{type(exc).__name__} code={getattr(exc, 'code', None)} instead of "
                            f"LITENPU_ERR_HW_CAPS_MISMATCH ({LITENPU_ERR_HW_CAPS_MISMATCH})!"
                        ) from exc
                else:
                    raise AssertionError(
                        f"[{name}] mockplan loader failed to reject {hw_cfg.features_expr} v6 pkg "
                        f"on {bad_cfg.features_expr}!"
                    )
            caps_checked += 1

        fallback_pkgs: list[tuple[HardwareConfig, CompiledPackage]] = []
        if onnx_path and fallback_features:
            for fb_feat in fallback_features:
                fb_cfg  = retarget_hw_config(hw_cfg, fb_feat)
                fb_comp = compile_onnx_to_package(onnx_path, hw_config=fb_cfg)
                fallback_pkgs.append((fb_cfg, fb_comp))

        records: list[SampleVerificationRecord] = []
        fb_verified = 0

        for s_idx, sample in enumerate(samples):
            q_in = quantize_for_graph(compiled.graph_ir, sample.x_fp32, sample.q_override)
            outputs_by_tier: dict[str, np.ndarray] = {}
            telemetry: dict[str, Any] = {}

            if "ir" in norm_tiers:
                ir_q, _ = run_ir_reference(compiled, sample.x_fp32)
                outputs_by_tier["ir"] = ir_q

            if "emulator" in norm_tiers:
                outputs_by_tier["emulator"] = run_golden_emulator(
                    compiled.pkg_bytes, q_in, hw_cfg, max_k_chunk=max_k_chunk
                )

            if "mockplan" in norm_tiers:
                from test.harness.mock_plan_runtime import run_mockplan_tier

                assert mockplan_pkg is not None
                mp_out, mp_meta = run_mockplan_tier(mockplan_pkg, q_in, hw_cfg)
                outputs_by_tier["mockplan"] = mp_out
                telemetry["mockplan"] = mp_meta

            if "c_sw" in norm_tiers:
                c_out, c_meta = self.c_sw.run_package(
                    compiled.pkg_bytes, q_in, hw_cfg, max_k_chunk=max_k_chunk
                )
                outputs_by_tier["c_sw"] = c_out
                telemetry["c_sw"] = {k: v for k, v in c_meta.items() if k != "layer_profs"}

            if "migen_sim" in norm_tiers:
                m_out, m_meta = self.migen_rtl.run_package(
                    compiled.pkg_bytes, q_in, hw_cfg, max_k_chunk=max_k_chunk, seed=(0x1206 + s_idx)
                )
                outputs_by_tier["migen_sim"] = m_out
                telemetry["migen_sim"] = m_meta

            if "xsim" in norm_tiers:
                x_out, x_meta = self.xsim_rtl.run_package(
                    compiled.pkg_bytes, q_in, hw_cfg, max_k_chunk=max_k_chunk, seed=(0x5150 + s_idx)
                )
                outputs_by_tier["xsim"] = x_out
                telemetry["xsim"] = x_meta

            ref_tier = norm_tiers[0]
            ref_out  = outputs_by_tier[ref_tier]
            checked  = int(ref_out.nbytes)

            for other_tier in norm_tiers[1:]:
                checked = assert_0ulp_byte_exact(
                    ref_out,
                    outputs_by_tier[other_tier],
                    model_name    = name,
                    features_expr = hw_cfg.features_expr,
                    sample_name   = sample.name,
                    ref_tier      = ref_tier,
                    got_tier      = other_tier,
                    telemetry     = telemetry,
                )

            # Verify fallback-compiled packages match the primary reference 0-ULP on Emulator & C99 SW-HAL.
            for fb_cfg, fb_comp in fallback_pkgs:
                fb_emu = run_golden_emulator(fb_comp.pkg_bytes, q_in, fb_cfg, max_k_chunk=max_k_chunk)
                assert_0ulp_byte_exact(
                    ref_out, fb_emu,
                    model_name=name, features_expr=f"fallback:{fb_cfg.features_expr}",
                    sample_name=sample.name, ref_tier=ref_tier, got_tier="emulator_fallback",
                )
                fb_c, fb_meta = self.c_sw.run_package(fb_comp.pkg_bytes, q_in, fb_cfg, max_k_chunk=max_k_chunk)
                assert_0ulp_byte_exact(
                    ref_out, fb_c,
                    model_name=name, features_expr=f"fallback:{fb_cfg.features_expr}",
                    sample_name=sample.name, ref_tier=ref_tier, got_tier="c_sw_fallback",
                    telemetry=fb_meta,
                )
                fb_verified += 1

            records.append(
                SampleVerificationRecord(
                    model_name    = name,
                    scale         = scale,
                    alignment     = alignment,
                    features_expr = hw_cfg.features_expr,
                    sample_name   = sample.name,
                    checked_bytes = checked,
                    tiers         = list(norm_tiers),
                    telemetry     = telemetry,
                )
            )

        return records, fb_verified, caps_checked

    def verify_model_specs(
        self,
        specs: list[ModelSpec],
        *,
        tiers: list[str] | tuple[str, ...] | str = ("ir", "emulator", "c_sw"),
        distributions: list[str] | tuple[str, ...] = ("uniform", "boundary", "checkerboard"),
        mnist_samples: int = 0,
        onchip_arena_kb: int | None = None,
        hw_config_override: HardwareConfig | None = None,
        hw_dir: Path | str | None = None,
        load_bitstream: bool = False,
        port: str = "/dev/ttyUSB0",
        baud: int = 115200,
        cable: str | None = None,
        rebuild_firmware: bool | None = None,
        idle_timeout: float | None = None,
        external_samples: np.ndarray | str | os.PathLike | list[InputSample] | None = None,
        check_fallbacks: bool = True,
        seed: int = 1234,
        allow_migen_sim: bool = False,
    ) -> VerificationReport:
        """Compile and verify a list of `ModelSpec`s across all requested software, RTL, and FPGA tiers."""
        t0_wall    = time.perf_counter()
        norm_tiers = self.normalize_tiers(tiers)
        want_fpga  = "fpga" in norm_tiers
        if want_fpga and hw_dir is None:
            raise ValueError("`--hw-dir` is required when `fpga` is included in `tiers`.")
        if "migen_sim" in norm_tiers:
            base_samples = len(distributions) if distributions else len(CANONICAL_DISTRIBUTIONS[:3])
            est_samples = max(1, base_samples) * max(1, len(specs)) + max(0, int(mnist_samples))
            if external_samples is not None:
                est_samples = max(est_samples, 2)
            guard_migen_sim_request(
                norm_tiers,
                scales=tuple(s.scale for s in specs),
                sample_count=est_samples,
                model_count=len(specs),
                allow_migen_sim=allow_migen_sim,
            )

        default_oc_bytes = max(0, int(onchip_arena_kb)) * 1024 if onchip_arena_kb is not None else 0
        base_hw = (
            hw_config_override
            if hw_config_override is not None
            else (
                load_hw_config_from_dir(hw_dir)
                if hw_dir is not None
                else HardwareConfig(onchip_arena_bytes=default_oc_bytes)
            )
        )

        # Ensure at least one golden reference tier runs alongside `fpga`.
        sw_tiers = [t for t in norm_tiers if t != "fpga"]
        if not sw_tiers:
            sw_tiers = ["emulator"]
        elif want_fpga and len(sw_tiers) == 1:
            # Add `emulator` if only one sw tier was passed so `verify_compiled_model` has >=2 or we compare fpga directly.
            sw_tiers = list(dict.fromkeys([*sw_tiers, "emulator"]))

        all_records: list[SampleVerificationRecord] = []
        fpga_batch_entries: list[dict[str, Any]]    = []
        golden_for_fpga: dict[tuple[str, str], tuple[str, np.ndarray, SampleVerificationRecord]] = {}
        tot_fb   = 0
        tot_caps = 0

        for idx, spec in enumerate(specs):
            # When tied to a concrete `--hw-dir`, compile for that bitstream's `HWFeature`;
            # otherwise compile for `spec.primary_features` (or `hw_config_override.features`).
            target_cfg = (
                base_hw
                if (hw_dir is not None or hw_config_override is not None)
                else retarget_hw_config(base_hw, spec.primary_features)
            )
            onnx_src  = spec.build_fn(self.work_dir)
            onnx_path = self._materialize_onnx_source(spec.name, onnx_src)
            compiled  = compile_onnx_to_package(onnx_path, hw_config=target_cfg)

            # Build deterministic input suite (automatically using real MNIST digits for `mnist_real` family!).
            if spec.family == "mnist_real" and "mnist" not in [d.lower() for d in distributions]:
                samples = load_mnist_samples(
                    target_shape = spec.input_shape,
                    num_samples  = max(2, len(distributions), int(mnist_samples)),
                    in_scale     = compiled.graph_ir.input_scale,
                    in_zp        = compiled.graph_ir.input_zp,
                    in_dtype     = compiled.graph_ir.input_dtype,
                    seed         = seed + idx,
                )
                if external_samples is not None:
                    samples.extend(
                        generate_input_suite(
                            spec.input_shape,
                            compiled.graph_ir.input_scale,
                            compiled.graph_ir.input_zp,
                            compiled.graph_ir.input_dtype,
                            distributions    = (),
                            external_samples = external_samples,
                        )
                    )
            else:
                samples = generate_input_suite(
                    shape            = spec.input_shape,
                    in_scale         = compiled.graph_ir.input_scale,
                    in_zp            = compiled.graph_ir.input_zp,
                    in_dtype         = compiled.graph_ir.input_dtype,
                    distributions    = distributions if distributions else CANONICAL_DISTRIBUTIONS[:3],
                    seed             = seed + idx * 31,
                    external_samples = external_samples,
                    mnist_samples    = max(0, int(mnist_samples)),
                )

            use_primary_contracts = (target_cfg.features == spec.primary_features)
            recs, fb_n, caps_n = self.verify_compiled_model(
                name                  = spec.name,
                compiled              = compiled,
                hw_cfg                = target_cfg,
                samples               = samples,
                tiers                 = sw_tiers,
                scale                 = spec.scale,
                alignment             = spec.alignment,
                max_k_chunk           = spec.max_k_chunk_override,
                onnx_path             = onnx_path,
                fallback_features     = spec.fallback_features if (check_fallbacks and use_primary_contracts) else (),
                incompatible_features = spec.incompatible_features if (check_fallbacks and use_primary_contracts) else (),
                expected_hw_ops       = spec.expected_hw_ops if use_primary_contracts else (),
                allow_migen_sim       = allow_migen_sim,
            )
            all_records.extend(recs)
            tot_fb   += fb_n
            tot_caps += caps_n

            if want_fpga:
                q_pairs: list[tuple[str, np.ndarray]] = []
                for sample, rec in zip(samples, recs):
                    q_in = quantize_for_graph(compiled.graph_ir, sample.x_fp32, sample.q_override)
                    q_pairs.append((sample.name, q_in))
                    ref_out = run_golden_emulator(
                        compiled.pkg_bytes, q_in, target_cfg, max_k_chunk=spec.max_k_chunk_override
                    )
                    golden_for_fpga[(spec.name, sample.name)] = ("emulator", ref_out, rec)
                fpga_batch_entries.append({
                    "name":        spec.name,
                    "pkg_bytes":   compiled.pkg_bytes,
                    "compiled":    compiled,
                    "max_k_chunk": spec.max_k_chunk_override,
                    "samples":     q_pairs,
                })

        xadc_telem: dict[str, Any] = {}
        if want_fpga and fpga_batch_entries:
            assert hw_dir is not None
            fpga_outs = run_onboard_fpga_batch(
                hw_dir           = hw_dir,
                work_dir         = self.work_dir,
                models_inputs    = fpga_batch_entries,
                port             = port,
                baud             = baud,
                cable            = cable,
                load_bitstream   = load_bitstream,
                rebuild_firmware = rebuild_firmware,
                idle_timeout     = idle_timeout,
            )
            for (m_name, s_name), (fpga_arr, fpga_meta) in fpga_outs.items():
                if not xadc_telem and isinstance(fpga_meta.get("xadc"), dict):
                    xadc_telem = dict(fpga_meta["xadc"])
                ref_tier, ref_arr, rec = golden_for_fpga[(m_name, s_name)]
                assert_0ulp_byte_exact(
                    ref_arr,
                    fpga_arr,
                    model_name    = m_name,
                    features_expr = rec.features_expr,
                    sample_name   = s_name,
                    ref_tier      = ref_tier,
                    got_tier      = "fpga",
                    telemetry     = fpga_meta,
                )
                rec.tiers = list(norm_tiers)
                rec.telemetry["fpga"] = fpga_meta
            for rec in all_records:
                rec.tiers = list(norm_tiers)

        total_bytes = sum(r.checked_bytes for r in all_records)
        return VerificationReport(
            passed              = True,
            tiers_requested     = list(norm_tiers),
            total_models        = len(specs),
            total_samples       = len(all_records),
            total_checked_bytes = total_bytes,
            fallbacks_verified  = tot_fb,
            caps_gates_verified = tot_caps,
            records             = all_records,
            xadc_telemetry      = xadc_telem,
            elapsed_s           = round(time.perf_counter() - t0_wall, 3),
        )
