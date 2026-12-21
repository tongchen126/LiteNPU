#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Ownership/complexity metrics gate for `LiteNPU` (P5.S2+ / P6.S1+).

Stdlib-only CLI that imports the shared `OWNERSHIP_MANIFEST`, scanners, and rule
constants from `tools/check_layers.py` (no rule logic is duplicated here).
Outputs deterministic JSON with a fixed schema and no timestamps. P6.S1 activates
the runner split include-direction/restricted-header matrix edges (manifest
`runner` owner group / P6.S1 include rules); runner private-field thresholds remain
informational `pending_legacy` until P6.S2. P6.S2 activates the `runtime`/`runner`
owner-group private-field thresholds (core/runner/executor/scheduler/backends/
entry/liveness/model_api -> runner/workspace/runtime mutable private fields) and
reports the informational H1 runtime caller-allocated complete-type/narrow-accessor
contract check (`metrics.runtime_caller_allocated_contract_failures`). P6.S3 adds the
active `runtime_probe_direct_field_accesses=0` threshold: embedded C harness strings in
`test/test_*.py`/`test/profiling/**/*.py` must not directly read/write runtime private
fields (the guard's synthetic-fixture suite is exempt); P6.S3/S4/P6/P7/P8/P10 keep the
probe metric active together with the P5/P6.S2 metrics. P6.S4 finalizes the representative
public-entry call-chain audit (`call_chain_max_hops<=3` with recorded baseline 3,
`direct_bypass_calls=0`, `representative_call_chains_incomplete=0`): public
Context/Session entries resolve through Tier1 execution core into Tier2
runner/executor/scheduler/runtime helpers and a Tier3 backend_ops/backend leaf; any
unresolved non-ops/external symbol on a selected representative chain makes that chain
incomplete (`call_chain_incomplete:<entry>`), while non-representative auxiliary unknown
symbols remain informational in `unresolved_calls` only.

P7.S1 activates no new metric keys: it retains the 9-key P6.S3/P6.S4/P6 active
set and thresholds unchanged (relocation/binding single-authority evidence is
reported by the stage report/tests; scheduler/kernel owner-group activations
remain at P7.S2 and P7.S3/P8/P10 thresholds stay inactive/fail-closed until
their stages are reached).

P7.S2 keeps the same fixed 9-key active metric set/thresholds (no fake new
metrics) and activates the kernel/userspace scheduler/runner/session boundary:
scheduler/kernel_core/kernel_bus owner groups and the kernel-restricted
`litenpu_device_t`/`litenpu_core_state_t` scheduler state plus session/context
handle fields become threshold-enforced, kernel core/bus include-direction rules
(no `litenpu_internal.h`/scheduler-private/runner/session headers) become active,
and scheduler-owned `pending_legacy` entries become zero (empty at P7.S2).
P7.S1 output semantics remain unchanged (same thresholds, informational
pending_legacy while scheduler/kernel groups are not yet active).

P7.S3 activates the kernel batch/fence/graph-handle single-owner boundary:
`prepared_graph_cross_layer_ptrs=0` (core/entry/session/executor production
files must not use `prepared_graph`/`prepared_bindings`/`kernel_graph_handle`
internal pointers), `session_executor_direct_kops=0` (session.c/executor.c must
not reference `litenpu_kernel_backend_ops_t`/`kops` directly), and
`graph_handle_owner_violations=0` (runner kg cache is the single owner of graph
handle cache state/lifecycle; no duplicate cache/commit/invalidate ownership;
`backend_npu_dev.c`/`linux_file_io.c` include-direction residual edges removed).
P7.S3/P7 and P8.S1-P8.S3 keep the 9-key P6 active set plus these 3 P7 keys (12
active metrics for P7.S3/P7/P8.S1-S3); P7.S1/P7.S2 keep the 9-key set/thresholds
with the P7 keys computed informationally (never `null`). P8.S4 activates
`validator_submodule_violations=0` from the shared `check_layers.py`
`validator_submodule_ownership` scanner (13-key active set for P8.S4-S6).
P8.S7 activates `operator_registry_parity_failures=0` from the shared
`check_layers.collect_operator_registry_parity_findings()` evaluator (14-key
active set for P8.S7; real static parity across spec/generated/consumers/frozen/
dispatch/liveness/diagnostics/test-matrix surfaces, never a fake zero).
P8.S8 activates `operator_metadata_manual_mirror_findings=0` from the shared
`check_layers.collect_operator_metadata_manual_mirror_findings()` zero-baseline
mirror guard (15-key active set for P8.S8/P8.S9/P8/P10/P10.S1/P10.S2; the guard
is accepted by check_layers with the exact seven hand policy/fusion/lowering
exemptions and the descriptor-opcode alias exception). Before their activation
stages the validator, operator-parity, and manual-mirror metrics stay `null`
(not yet active).

Stage activation follows plan section 1.5.3. Metrics that are not active for a
stage are computed only for information where available or reported as `null`
(never as a fake `0` PASS); stage-required metrics whose scanner is not yet
implemented fail closed with `metric_not_implemented:<metric>`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import check_layers as cl  # noqa: E402

VALID_STAGES = (
    "P5.S2", "P5.S3", "P5.S4", "P5",
    "P6.S1", "P6.S2", "P6.S3", "P6.S4", "P6",
    "P7.S1", "P7.S2", "P7.S3", "P7",
    "P8.S1", "P8.S2", "P8.S3", "P8.S4", "P8.S5", "P8.S6", "P8.S7", "P8.S8", "P8.S9", "P8",
    "P10.S1", "P10.S2", "P10",
)

_METRIC_UNIMPLEMENTED = None

# Stage activation matrix (plan section 1.5.3). Thresholds are maximum allowed values
# (all active thresholds are 0 except representative call-chain hops <= 3).
_P5_BASE = {
    "ownership_include_direction": 0,
    "cross_layer_private_field_accesses": 0,
}
_P5_S3 = {
    **_P5_BASE,
    "session_shell_violations": 0,
}
_P5_S4 = {
    **_P5_S3,
    "single_error_diag_owner_failures": 0,
    "last_error_storage_declarations": cl.SINGLE_ERROR_DIAG_OWNER_LAST_ERROR_COUNT,
    "call_chain_max_hops": cl.CALL_CHAIN_HOP_BASELINE,
    "direct_bypass_calls": 0,
    "representative_call_chains_incomplete": 0,
}
# P6.S1 keeps the P5 metrics active and adds the runner split include-direction /
# restricted-header edges via manifest activation (runner group fields: P6.S2).
# P6.S2 keeps the same active threshold keys while the runtime/runner/executor/
# scheduler/entry(liveness,model_api,backends...) owner-group field activations take
# effect via OWNERSHIP_GROUP_ACTIVATION, and reports the informational H1 runtime
# caller-allocated complete-type/narrow-accessor contract check.
_P6_BASE = dict(_P5_S4)
# P6.S3 activates the test/profiling probe audit metric (direct private-field access
# inside embedded C harness strings must be zero; P6.S2 keeps the original key set).
_P6_S3 = {
    **_P6_BASE,
    "runtime_probe_direct_field_accesses": 0,
}
# P6.S4 finalizes the representative call-chain/direct-bypass audit already
# recorded from P5.S4 with the same active P6 metric set (the call-chain scanner
# now resolves header-defined helpers, detects calls inside conditions/parens,
# and treats representative-chain unresolved symbols as incomplete chains).
_P6_S4 = dict(_P6_S3)
_P7_EXTRA = {
    "prepared_graph_cross_layer_ptrs": 0,
    "session_executor_direct_kops": 0,
    "graph_handle_owner_violations": 0,
}
_P8_S4 = {
    **_P6_S3,
    "validator_submodule_violations": 0,
}
_P8_S7 = {
    **_P8_S4,
    "operator_registry_parity_failures": 0,
}
_P8_S8 = {
    **_P8_S7,
    "operator_metadata_manual_mirror_findings": 0,
}
_P10_ALL = {
    **_P8_S8,
    **_P7_EXTRA,
}

STAGE_THRESHOLDS: dict[str, dict[str, int]] = {
    "P5.S2": dict(_P5_BASE),
    "P5.S3": dict(_P5_S3),
    "P5.S4": dict(_P5_S4),
    "P5": dict(_P5_S4),
    "P6.S1": dict(_P6_BASE),
    "P6.S2": dict(_P6_BASE),
    "P6.S3": dict(_P6_S3),
    "P6.S4": dict(_P6_S4),
    "P6": dict(_P6_S4),
    # P7.S1 has no new active thresholds (retains P5/P6 active metrics; info-only).
    "P7.S1": dict(_P6_S3),
    # P7.S2 keeps the same 9-key active metric set/thresholds; scheduler/kernel_core/
    # kernel_bus owner-group and kernel-restricted field activations plus kernel
    # include-direction rules take effect via the manifest activation/group stage.
    "P7.S2": dict(_P6_S3),
    "P7.S3": {**_P6_S3, **_P7_EXTRA},
    "P7": {**_P6_S3, **_P7_EXTRA},
    "P8.S1": {**_P6_S3, **_P7_EXTRA},
    "P8.S2": {**_P6_S3, **_P7_EXTRA},
    "P8.S3": {**_P6_S3, **_P7_EXTRA},
    "P8.S4": {**_P8_S4, **_P7_EXTRA},
    "P8.S5": {**_P8_S4, **_P7_EXTRA},
    "P8.S6": {**_P8_S4, **_P7_EXTRA},
    "P8.S7": {**_P8_S7, **_P7_EXTRA},
    "P8.S8": {**_P8_S8, **_P7_EXTRA},
    "P8.S9": {**_P8_S8, **_P7_EXTRA},
    "P8": {**_P8_S8, **_P7_EXTRA},
    "P10.S1": dict(_P10_ALL),
    "P10.S2": dict(_P10_ALL),
    "P10": dict(_P10_ALL),
}

# Metrics whose scanners are not implemented yet; active threshold checks fail closed.
# All P5-P8/P10 metrics are implemented as of P8.S8 (the manual-mirror guard is
# active via `check_layers.collect_operator_metadata_manual_mirror_findings()`).
_UNIMPLEMENTED_METRICS: frozenset[str] = frozenset()


def _git_head(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _read_source_files(repo_root: Path) -> list[tuple[str, str]]:
    files: list[tuple[str, str]] = []
    for rel in cl.list_working_files(repo_root):
        path = repo_root / rel
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        files.append((rel, text))
    return files


def _field_access_payload(access: cl.OwnershipFieldAccess, *, rule: str) -> dict[str, Any]:
    return {
        "path": access.path,
        "line": int(access.line),
        "symbol": access.symbol,
        "rule": rule,
        "owner_group": access.owner_group,
    }


def _pending_legacy_payload(access: cl.OwnershipFieldAccess) -> dict[str, Any]:
    return {
        "path": access.path,
        "line": int(access.line),
        "symbol": access.symbol,
        "struct": access.struct,
        "field": access.field,
        "owner_group": access.owner_group,
    }


def _single_error_owner_group(rel_path: str) -> str:
    """Deterministically map a single-error finding path to its owner group."""
    path = Path(rel_path).as_posix()
    name = Path(path).name
    if name.startswith("litenpu_exec_error"):
        return "exec_error"
    if name == "litenpu_runtime.h" or name.startswith("litenpu_runtime."):
        return "runtime"
    if name.startswith("litenpu_context") or name.startswith("litenpu_session"):
        return "entry"
    if name.startswith("litenpu_model"):
        return "model_api"
    group = cl.ownership_owner_group(rel_path)
    if group:
        return group
    if "runtime" in name:
        return "runtime"
    if "model" in name:
        return "model_api"
    if "session" in name or "context" in name:
        return "entry"
    if (
        "exec_core" in name
        or "exec_io" in name
        or "exec_async" in name
        or "exec_shape_cache" in name
    ):
        return "core"
    return "exec_error"


def build_metrics_payload(
    stage: str,
    *,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Compute the deterministic ownership metrics JSON payload for `stage`."""
    root = Path(repo_root)
    manifest = cl.OWNERSHIP_MANIFEST
    source_files = _read_source_files(root)

    # Private field accesses (raw scanner; classify into active violations vs pending_legacy).
    active_field: list[cl.OwnershipFieldAccess] = []
    pending_legacy: list[cl.OwnershipFieldAccess] = []
    for rel, text in source_files:
        if not cl.is_ownership_field_scan_target(rel):
            continue
        for access in cl.collect_ownership_private_field_accesses(rel, text, manifest=manifest):
            activation = cl.ownership_private_field_access_activation(
                access, manifest=manifest
            )
            if activation is not None and cl.ownership_stage_active(stage, activation):
                active_field.append(access)
            else:
                pending_legacy.append(access)

    # Direct include-direction violations active for this stage.
    include_violations: list[cl.Violation] = []
    for rel, text in source_files:
        if not rel.startswith("driver/") or Path(rel).suffix not in (".c", ".h"):
            continue
        include_violations.extend(
            cl.scan_ownership_include_direction(rel, text, manifest=manifest, stage=stage)
        )
    include_violations = sorted(set(include_violations), key=lambda v: v.sort_key())
    closure = cl.ownership_include_closure_violations(root, manifest=manifest, stage=stage)

    # Informational future-stage metrics are always computed with their real scanner (never
    # a hardcoded 0) but only threshold-checked when active for the requested stage.
    shell_findings = cl.scan_session_shell_ownership(root, strict=True, stage="P5.S3")
    error_analysis = cl.analyze_single_error_diag_owner(root, manifest=manifest)
    error_findings = list(error_analysis["findings"])
    call_graph = cl.analyze_ownership_call_chains(root, manifest=manifest)
    incomplete_chains = [c["entry"] for c in call_graph["call_chains"] if not c["complete"]]
    runtime_contract_failures = cl.ownership_runtime_caller_allocated_contract_failures(
        root, manifest=manifest
    )
    runtime_probe_accesses = cl.collect_runtime_probe_direct_field_accesses(
        root, manifest=manifest
    )
    prepared_graph_findings = cl.collect_prepared_graph_cross_layer_ptr_violations(
        root, manifest=manifest
    )
    kops_findings = cl.collect_session_executor_direct_kops_violations(
        root, manifest=manifest
    )
    graph_handle_findings = cl.collect_graph_handle_owner_violations(
        root, manifest=manifest
    )
    validator_findings = cl.scan_validator_submodule_ownership(
        root, manifest=manifest, stage="P8.S4"
    )
    operator_parity_active = cl.ownership_stage_active(stage, "P8.S7")
    operator_parity_findings: list[cl.Violation] = (
        cl.collect_operator_registry_parity_findings(root)
        if operator_parity_active else []
    )
    manual_mirror_active = cl.ownership_stage_active(
        stage, cl.OPERATOR_METADATA_MANUAL_MIRROR_ACTIVATION
    )
    manual_mirror_findings: list[cl.Violation] = (
        cl.collect_operator_metadata_manual_mirror_findings(root)
        if manual_mirror_active else []
    )

    violations: list[dict[str, Any]] = []
    for access in active_field:
        violations.append(_field_access_payload(
            access, rule=cl.RULE_OWNERSHIP_PRIVATE_FIELD_ACCESS
        ))
    for violation in include_violations:
        # Recover source owner group deterministically for the fixed schema.
        owner_group = cl.ownership_owner_group(violation.path) or "unknown"
        violations.append({
            "path": violation.path,
            "line": int(violation.line),
            "symbol": violation.symbol,
            "rule": violation.rule,
            "owner_group": owner_group,
        })
    # P5.S3 session-shell violations are active findings from P5.S3 onward; at P5.S2 the same
    # real scanner output is informational (metrics.session_shell_violations) and not thresholds.
    if cl.ownership_stage_active(stage, "P5.S3"):
        for violation in shell_findings:
            owner_group = cl.ownership_owner_group(violation.path) or "entry"
            violations.append({
                "path": violation.path,
                "line": int(violation.line),
                "symbol": violation.symbol,
                "rule": violation.rule,
                "owner_group": owner_group,
            })
    # P5.S4 single error/diag owner findings are active from P5.S4 onward (informational before).
    if cl.ownership_stage_active(stage, "P5.S4"):
        for violation in error_findings:
            violations.append({
                "path": violation.path,
                "line": int(violation.line),
                "symbol": violation.symbol,
                "rule": violation.rule,
                "owner_group": _single_error_owner_group(violation.path),
            })
    # P6.S3 test/profiling probe guard is active from P6.S3 onward; computed informationally
    # (metrics.runtime_probe_direct_field_accesses) before activation and never a fake 0.
    if cl.ownership_stage_active(stage, cl.RUNTIME_PROBE_GUARD_ACTIVATION):
        for access in runtime_probe_accesses:
            violations.append(_field_access_payload(
                access, rule=cl.RULE_RUNTIME_PROBE_DIRECT_FIELD_ACCESS
            ))
    # P7.S3 kernel batch/fence/graph-handle single-owner findings are active from
    # P7.S3 onward; at P7.S1/P7.S2 the same real scanner output is informational
    # in metrics only (never null/fake-zero, never threshold-checked).
    if cl.ownership_stage_active(stage, "P7.S3"):
        for violation in prepared_graph_findings:
            owner_group = cl.ownership_owner_group(violation.path) or "core"
            violations.append({
                "path": violation.path,
                "line": int(violation.line),
                "symbol": violation.symbol,
                "rule": violation.rule,
                "owner_group": owner_group,
            })
        for violation in kops_findings:
            owner_group = cl.ownership_owner_group(violation.path) or "executor"
            violations.append({
                "path": violation.path,
                "line": int(violation.line),
                "symbol": violation.symbol,
                "rule": violation.rule,
                "owner_group": owner_group,
            })
        for violation in graph_handle_findings:
            owner_group = cl.ownership_owner_group(violation.path) or "runner"
            violations.append({
                "path": violation.path,
                "line": int(violation.line),
                "symbol": violation.symbol,
                "rule": violation.rule,
                "owner_group": owner_group,
            })
    # P8.S4 validator submodule ownership findings are active from P8.S4 onward
    # (real shared scanner count; no null/fake zero).
    if cl.ownership_stage_active(stage, "P8.S4"):
        for violation in validator_findings:
            owner_group = cl.ownership_owner_group(violation.path) or "validator_main"
            violations.append({
                "path": violation.path,
                "line": int(violation.line),
                "symbol": violation.symbol,
                "rule": violation.rule,
                "owner_group": owner_group,
            })
    # P8.S7 operator-registry parity findings are active from P8.S7 onward and are
    # produced by the shared check_layers parity evaluator (real static checks).
    if operator_parity_active:
        for violation in operator_parity_findings:
            violations.append({
                "path": violation.path,
                "line": int(violation.line),
                "symbol": violation.symbol,
                "rule": violation.rule,
                "owner_group": cl.OPERATOR_REGISTRY_PARITY_OWNER_GROUP,
            })
    # P8.S8 operator-metadata manual-mirror findings are active from P8.S8 onward
    # via the shared check_layers zero-baseline scanner (never a fake zero).
    if manual_mirror_active:
        for violation in manual_mirror_findings:
            violations.append({
                "path": violation.path,
                "line": int(violation.line),
                "symbol": violation.symbol,
                "rule": violation.rule,
                "owner_group": cl.OPERATOR_METADATA_MANUAL_MIRROR_OWNER_GROUP,
            })
    violations.sort(key=lambda v: (
        str(v["path"]), int(v["line"]), str(v["rule"]),
        str(v["symbol"]), str(v["owner_group"]),
    ))

    pending_list = sorted(
        (_pending_legacy_payload(a) for a in pending_legacy),
        key=lambda p: (
            str(p["path"]), int(p["line"]), str(p["struct"]),
            str(p["field"]), str(p["symbol"]), str(p["owner_group"]),
        ),
    )

    metrics: dict[str, Any] = {
        "ownership_include_direction": len(include_violations),
        "forbidden_include_edges": len(include_violations),
        "cross_layer_private_field_accesses": len(active_field),
        "session_shell_violations": len(shell_findings),
        "single_error_diag_owner_failures": len(error_findings),
        "last_error_storage_declarations": int(
            error_analysis["last_error_declaration_count"]
        ),
        "single_error_diag_owner_conversion_helpers": len(
            error_analysis["conversion_helpers"]
        ),
        "call_chain_max_hops": int(call_graph["max_public_to_leaf_hops"]),
        "call_chain_hop_baseline": int(cl.CALL_CHAIN_HOP_BASELINE),
        "direct_bypass_calls": int(call_graph["direct_bypass_calls"]),
        "representative_call_chains_incomplete": len(incomplete_chains),
        "runtime_caller_allocated_contract_failures": len(runtime_contract_failures),
        "runtime_probe_direct_field_accesses": len(runtime_probe_accesses),
        "validator_submodule_violations": (
            len(validator_findings)
            if cl.ownership_stage_active(stage, "P8.S4")
            else _METRIC_UNIMPLEMENTED
        ),
        "operator_registry_parity_failures": (
            len(operator_parity_findings)
            if operator_parity_active
            else _METRIC_UNIMPLEMENTED
        ),
        "operator_metadata_manual_mirror_findings": (
            len(manual_mirror_findings)
            if manual_mirror_active
            else _METRIC_UNIMPLEMENTED
        ),
        "prepared_graph_cross_layer_ptrs": len(prepared_graph_findings),
        "session_executor_direct_kops": len(kops_findings),
        "graph_handle_owner_violations": len(graph_handle_findings),
    }

    thresholds = STAGE_THRESHOLDS[stage]
    active_metrics = sorted(thresholds)
    active_thresholds = {key: thresholds[key] for key in active_metrics}
    threshold_failures: list[str] = []
    for key in active_metrics:
        threshold = thresholds[key]
        value = metrics.get(key)
        if value is None:
            if key in _UNIMPLEMENTED_METRICS:
                threshold_failures.append(f"metric_not_implemented:{key}")
            else:
                threshold_failures.append(f"metric_unavailable:{key}")
            continue
        if key == "representative_call_chains_incomplete":
            if int(value) > 0:
                for entry in sorted(incomplete_chains):
                    threshold_failures.append(f"call_chain_incomplete:{entry}")
            continue
        if key == "last_error_storage_declarations":
            expected_count = int(cl.SINGLE_ERROR_DIAG_OWNER_LAST_ERROR_COUNT)
            if int(value) != expected_count:
                threshold_failures.append(
                    f"last_error_storage_declarations:{value}!={expected_count}"
                )
            continue
        if int(value) > int(threshold):
            threshold_failures.append(f"{key}:{value}>{threshold}")
    threshold_failures.sort()

    payload: dict[str, Any] = {
        "schema_version": 1,
        "stage": stage,
        "base_commit": _git_head(root),
        "head_commit": _git_head(root),
        "active_metrics": active_metrics,
        "active_thresholds": active_thresholds,
        "metrics": metrics,
        "violations": violations,
        "include_closure_violations": closure,
        "call_chains": call_graph["call_chains"],
        "max_public_to_leaf_hops": int(call_graph["max_public_to_leaf_hops"]),
        "direct_bypass_calls": int(call_graph["direct_bypass_calls"]),
        "unresolved_calls": call_graph["unresolved_calls"],
        "pending_legacy": pending_list,
        "threshold_failures": threshold_failures,
    }
    return payload


def _dump_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LiteNPU ownership/complexity metrics gate."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=VALID_STAGES,
        help="Activation stage identifier (e.g. P5.S2, P5, P6.S4, P10.S1).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional JSON output path (default: stdout).",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repository root path (default: repository root derived from this tool).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    repo_root = _REPO_ROOT if args.repo_root is None else Path(args.repo_root)
    if not repo_root.is_absolute():
        # Relative to current working directory; no absolute-path default is embedded.
        repo_root = Path.cwd() / repo_root
    payload = build_metrics_payload(args.stage, repo_root=repo_root)
    rendered = _dump_json(payload)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 1 if payload["threshold_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
