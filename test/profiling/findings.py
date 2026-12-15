#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Normalized software-stack finding schema, attribution constants and emitters.

Software-layer attribution
--------------------------
Findings target one explicit software layer, an optional component/leaf id,
a ``stack`` scope tag and a ``path_relevance`` label:

==================================== ============================================== ============================
layer                                component examples                             path_relevance default
==================================== ============================================== ============================
kernel_driver                        ``driver/kernel``                              ``linux``
shared_common_library                ``driver/common``, ``c_sw_host_runtime``      ``shared`` / ``host_c_sw``
linux_specific_library               ``driver/backends_linux``,                     ``linux``
                                     ``driver/platform_linux``
baremetal_specific_code              ``driver/backends_baremetal``,                 ``baremetal_main``
                                     ``baremetal_main``, ``baremetal_hal``
runtime_adapter_code                 ``onnxruntime``, ``executorch``                ``linux``
demo                                 (low-priority demo/feeder helpers)             ``shared``
compiler_rtl_adjacent                compiler/lowering/packer diagnostics + RTL     ``shared``
==================================== ============================================== ============================

``path_relevance`` values are ``linux``, ``baremetal_main``, ``legacy_lxsl``
(reserved/out-of-scope label only), ``host_c_sw`` and ``shared``.  The current
bare-metal production path is ``demo/baremetal/main.c`` + shared
``driver/common`` + ``driver/backends/backend_baremetal.c``; LXSL legacy
scheduler/firmware is out of scope and no tooling or findings target it.
``c_sw`` is a host software-tier harness (not LXSL firmware profiling).

``kernel_driver`` is Linux-only: bare-metal has no kernel driver, so
``layer='kernel_driver'`` combined with ``stack='baremetal'`` or
``path_relevance='baremetal_main'`` is rejected.

Necessity values: ``must_fix``, ``should_fix``, ``optional``.
Criticality values: ``critical``, ``high``, ``medium``, ``low``.
Stack values: ``linux``, ``baremetal``, ``shared``, ``unknown``.

Usage (Python)::

    from test.profiling.findings import make_finding, emit_findings

    f = make_finding(
        title="Entry channel PAD forces CPU fallback",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="high",
        summary="...",
        evidence=["entry_ch_align_pad L0 is non-HW_ACCELERATED"],
        locations=["compiler/lowering_passes.py:402-487"],
        metrics={"cpu_fallback_layers": 1},
        recommendation="Eliminate entry PAD or implement runtime input prepack",
        model="resnet18", family="classification", config="baseline",
        tags=["boundary", "padding"],
    )
    emit_findings([f], json_path="build/profiling/findings.json",
                  markdown_path="build/profiling/findings.md")
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable

FINDINGS_SCHEMA_VERSION = "litenpu.findings.v1"

#: Explicit top-level software attribution layers.
SOFTWARE_LAYERS = (
    "kernel_driver",
    "shared_common_library",
    "linux_specific_library",
    "baremetal_specific_code",
    "runtime_adapter_code",
    "demo",
    "compiler_rtl_adjacent",
)

#: Allowed subcomponents per top-level layer.  Layers with an empty tuple accept a
#: descriptive free-form component path (e.g. ``demo/wishbone_feeder``).
SOFTWARE_LAYER_COMPONENTS: dict[str, tuple[str, ...]] = {
    "kernel_driver": ("driver/kernel",),
    "shared_common_library": ("driver/common", "c_sw_host_runtime"),
    "linux_specific_library": ("driver/backends_linux", "driver/platform_linux"),
    "baremetal_specific_code": (
        "driver/backends_baremetal",
        "baremetal_main",
        "baremetal_hal",
    ),
    "runtime_adapter_code": ("onnxruntime", "executorch"),
    "demo": (),
    "compiler_rtl_adjacent": (),
}

#: Canonical leaf identifiers for grouping and reporting.
SOFTWARE_LAYER_LEAVES = (
    "kernel_driver:driver/kernel",
    "shared_common_library:driver/common",
    "shared_common_library:c_sw_host_runtime",
    "linux_specific_library:driver/backends_linux",
    "linux_specific_library:driver/platform_linux",
    "baremetal_specific_code:driver/backends_baremetal",
    "baremetal_specific_code:baremetal_main",
    "baremetal_specific_code:baremetal_hal",
    "runtime_adapter_code:onnxruntime",
    "runtime_adapter_code:executorch",
    "demo",
    "compiler_rtl_adjacent",
)

NECESSITY_VALUES = ("must_fix", "should_fix", "optional")
CRITICALITY_VALUES = ("critical", "high", "medium", "low")
STACK_VALUES = ("linux", "baremetal", "shared", "unknown")

#: Path relevance labels.  ``legacy_lxsl`` is reserved and out-of-scope: the
#: toolkit does not profile LXSL legacy scheduler/firmware.
PATH_RELEVANCE_VALUES = (
    "linux",
    "baremetal_main",
    "legacy_lxsl",
    "host_c_sw",
    "shared",
)

_LAYER_ALIASES: dict[str, tuple[str, str | None]] = {
    "driver/kernel": ("kernel_driver", "driver/kernel"),
    "driver/common": ("shared_common_library", "driver/common"),
    "c_sw": ("shared_common_library", "c_sw_host_runtime"),
    "c_sw_host_runtime": ("shared_common_library", "c_sw_host_runtime"),
    "software/src": ("shared_common_library", "c_sw_host_runtime"),
    "driver/backends_linux": ("linux_specific_library", "driver/backends_linux"),
    "backend_npu_dev": ("linux_specific_library", "driver/backends_linux"),
    "backend_linux_uio": ("linux_specific_library", "driver/backends_linux"),
    "backend_pcie": ("linux_specific_library", "driver/backends_linux"),
    "driver/platform_linux": ("linux_specific_library", "driver/platform_linux"),
    "linux_platform": ("linux_specific_library", "driver/platform_linux"),
    "linux_file_io": ("linux_specific_library", "driver/platform_linux"),
    "driver/backends_baremetal": ("baremetal_specific_code", "driver/backends_baremetal"),
    "backend_baremetal": ("baremetal_specific_code", "driver/backends_baremetal"),
    "baremetal/backend": ("baremetal_specific_code", "driver/backends_baremetal"),
    "baremetal_main": ("baremetal_specific_code", "baremetal_main"),
    "demo/baremetal": ("baremetal_specific_code", "baremetal_main"),
    "demo/baremetal/main.c": ("baremetal_specific_code", "baremetal_main"),
    "baremetal_hal": ("baremetal_specific_code", "baremetal_hal"),
    "baremetal/hal_litex": ("baremetal_specific_code", "baremetal_hal"),
    "onnxruntime": ("runtime_adapter_code", "onnxruntime"),
    "executorch": ("runtime_adapter_code", "executorch"),
    "ort": ("runtime_adapter_code", "onnxruntime"),
    "et": ("runtime_adapter_code", "executorch"),
    "runtime_adapters": ("runtime_adapter_code", None),
    "compiler": ("compiler_rtl_adjacent", None),
    "rtl": ("compiler_rtl_adjacent", None),
    "driver_kernel": ("kernel_driver", "driver/kernel"),
}


def default_stack_for_layer(layer: str, component: str | None = None) -> str:
    """Infer a stack scope from layer/component attribution."""
    top = str(layer).split(":", 1)[0]
    if top == "kernel_driver":
        return "linux"
    if top == "linux_specific_library":
        return "linux"
    if top == "runtime_adapter_code":
        return "linux"
    if top == "baremetal_specific_code":
        return "baremetal"
    if top == "shared_common_library":
        return "shared"
    if top in ("demo", "compiler_rtl_adjacent"):
        return "shared"
    return "unknown"


def default_path_relevance(layer: str, component: str | None = None) -> str:
    """Infer path relevance from layer/component attribution."""
    top = str(layer).split(":", 1)[0]
    comp = str(component or "")
    if top in ("kernel_driver", "linux_specific_library", "runtime_adapter_code"):
        return "linux"
    if top == "baremetal_specific_code":
        return "baremetal_main"
    if top == "shared_common_library":
        return "host_c_sw" if comp == "c_sw_host_runtime" else "shared"
    if top in ("demo", "compiler_rtl_adjacent"):
        return "shared"
    return "shared"


def canonicalize_layer(
    layer: str,
    component: str | None = None,
) -> tuple[str, str | None, str]:
    """Return ``(layer, component, layer_id)`` and validate attribution values."""
    raw = str(layer or "").strip()
    comp = str(component).strip() if component not in (None, "") else None

    if raw in SOFTWARE_LAYER_LEAVES and ":" in raw:
        top, leaf_comp = raw.split(":", 1)
        if comp is not None and comp != leaf_comp:
            raise ValueError(f"Conflicting layer_id={raw!r} and component={comp!r}.")
        return top, leaf_comp, raw

    if raw in _LAYER_ALIASES:
        top, alias_comp = _LAYER_ALIASES[raw]
        if comp is not None and alias_comp is not None and comp != alias_comp:
            raise ValueError(f"Conflicting layer={raw!r} and component={comp!r}.")
        if alias_comp is not None:
            comp = alias_comp
        raw = top

    if raw == "library":
        # Backwards-compatible mapping for earlier toolkit callers.
        if comp == "driver/common":
            raw = "shared_common_library"
        elif comp in ("driver/backends", "backend_baremetal", "baremetal/backend"):
            raw = "baremetal_specific_code"
            comp = "driver/backends_baremetal"
        elif comp in ("software/src", "c_sw_host_runtime", None):
            raw = "shared_common_library"
            comp = "c_sw_host_runtime" if comp == "software/src" else comp
        else:
            raise ValueError(
                "Layer alias 'library' is ambiguous; use one of "
                "shared_common_library / linux_specific_library / baremetal_specific_code "
                "with an explicit component."
            )
    elif raw == "baremetal_firmware":
        raw = "baremetal_specific_code"

    if raw not in SOFTWARE_LAYERS:
        raise ValueError(
            f"Unsupported software layer {layer!r}; expected one of "
            f"{SOFTWARE_LAYERS} or leaf ids {SOFTWARE_LAYER_LEAVES}."
        )
    top = raw
    allowed = SOFTWARE_LAYER_COMPONENTS.get(top, ())
    if comp is not None:
        if allowed:
            if comp not in allowed:
                raise ValueError(
                    f"Unsupported component {comp!r} for layer {top!r}; "
                    f"expected one of {allowed} or None."
                )
        else:
            comp = comp.strip("/")
    if comp is None:
        layer_id = top
    else:
        layer_id = f"{top}:{comp}"
    return top, comp, layer_id


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def make_finding(
    *,
    title: str,
    layer: str,
    necessity: str,
    criticality: str,
    summary: str = "",
    component: str | None = None,
    model: str | None = None,
    family: str | None = None,
    config: str | None = None,
    evidence: Iterable[Any] | Any | None = None,
    locations: Iterable[str] | str | None = None,
    metrics: dict[str, Any] | None = None,
    recommendation: str = "",
    tags: Iterable[str] | str | None = None,
    stack: str | None = None,
    path_relevance: str | None = None,
    finding_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Create a validated, JSON-serializable finding dictionary."""
    top, comp, layer_id = canonicalize_layer(layer, component)
    nec = str(necessity).strip().lower()
    crit = str(criticality).strip().lower()
    stk = str(stack).strip().lower() if stack not in (None, "") else default_stack_for_layer(top, comp)
    path = (
        str(path_relevance).strip().lower()
        if path_relevance not in (None, "")
        else default_path_relevance(top, comp)
    )
    if nec not in NECESSITY_VALUES:
        raise ValueError(f"Unsupported necessity {necessity!r}; expected {NECESSITY_VALUES}.")
    if crit not in CRITICALITY_VALUES:
        raise ValueError(f"Unsupported criticality {criticality!r}; expected {CRITICALITY_VALUES}.")
    if stk not in STACK_VALUES:
        raise ValueError(f"Unsupported stack {stack!r}; expected {STACK_VALUES}.")
    if path not in PATH_RELEVANCE_VALUES:
        raise ValueError(f"Unsupported path_relevance {path_relevance!r}; expected {PATH_RELEVANCE_VALUES}.")
    if top == "kernel_driver" and (stk != "linux" or path != "linux"):
        raise ValueError(
            "layer='kernel_driver' requires stack='linux' and path_relevance='linux' "
            f"(got stack={stk!r}, path_relevance={path!r}); the Linux kernel driver is "
            "Linux-only and bare-metal has no kernel driver."
        )
    if not str(title).strip():
        raise ValueError("Finding title must be non-empty.")
    ev_list = _as_list(evidence)
    loc_list = [str(v) for v in _as_list(locations)]
    tag_list = [str(v) for v in _as_list(tags)]
    finding: dict[str, Any] = {
        "schema_version": FINDINGS_SCHEMA_VERSION,
        "id": finding_id,
        "title": str(title).strip(),
        "layer": top,
        "component": comp,
        "layer_id": layer_id,
        "stack": stk,
        "path_relevance": path,
        "necessity": nec,
        "criticality": crit,
        "model": model,
        "family": family,
        "config": config,
        "summary": str(summary or ""),
        "evidence": ev_list,
        "locations": loc_list,
        "metrics": dict(metrics or {}),
        "recommendation": str(recommendation or ""),
        "tags": tag_list,
        "created_at": created_at,
    }
    return finding


def validate_finding(finding: dict[str, Any]) -> dict[str, Any]:
    """Validate/normalize a finding produced by a family agent and return a fresh dict."""
    if not isinstance(finding, dict):
        raise ValueError(f"Finding must be a JSON object, got {type(finding).__name__}.")
    schema = finding.get("schema_version", FINDINGS_SCHEMA_VERSION)
    if schema != FINDINGS_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported finding schema_version {schema!r}; expected {FINDINGS_SCHEMA_VERSION!r}."
        )
    top, comp, layer_id = canonicalize_layer(
        str(finding.get("layer", "")),
        finding.get("component"),
    )
    nec = str(finding.get("necessity", "")).strip().lower()
    crit = str(finding.get("criticality", "")).strip().lower()
    if nec not in NECESSITY_VALUES:
        raise ValueError(f"Unsupported necessity {finding.get('necessity')!r}; expected {NECESSITY_VALUES}.")
    if crit not in CRITICALITY_VALUES:
        raise ValueError(f"Unsupported criticality {finding.get('criticality')!r}; expected {CRITICALITY_VALUES}.")
    stk_raw = finding.get("stack")
    stk = str(stk_raw).strip().lower() if stk_raw not in (None, "") else default_stack_for_layer(top, comp)
    if stk not in STACK_VALUES:
        raise ValueError(f"Unsupported stack {stk_raw!r}; expected {STACK_VALUES}.")
    path_raw = finding.get("path_relevance")
    path = (
        str(path_raw).strip().lower()
        if path_raw not in (None, "")
        else default_path_relevance(top, comp)
    )
    if path not in PATH_RELEVANCE_VALUES:
        raise ValueError(f"Unsupported path_relevance {path_raw!r}; expected {PATH_RELEVANCE_VALUES}.")
    if top == "kernel_driver" and (stk != "linux" or path != "linux"):
        raise ValueError(
            "layer='kernel_driver' requires stack='linux' and path_relevance='linux' "
            f"(got stack={stk!r}, path_relevance={path!r}); the Linux kernel driver is "
            "Linux-only and bare-metal has no kernel driver."
        )
    title = str(finding.get("title", "")).strip()
    if not title:
        raise ValueError("Finding title must be non-empty.")
    out = dict(finding)
    out.update({
        "schema_version": FINDINGS_SCHEMA_VERSION,
        "title": title,
        "layer": top,
        "component": comp,
        "layer_id": layer_id,
        "stack": stk,
        "path_relevance": path,
        "necessity": nec,
        "criticality": crit,
        "summary": str(finding.get("summary", "") or ""),
        "evidence": _as_list(finding.get("evidence")),
        "locations": [str(v) for v in _as_list(finding.get("locations"))],
        "metrics": dict(finding.get("metrics", {}) or {}),
        "recommendation": str(finding.get("recommendation", "") or ""),
        "tags": [str(v) for v in _as_list(finding.get("tags"))],
        "model": finding.get("model"),
        "family": finding.get("family"),
        "config": finding.get("config"),
        "id": finding.get("id"),
        "created_at": finding.get("created_at"),
    })
    return out


def load_findings(path: str | Path) -> list[dict[str, Any]]:
    """Load findings from a JSON file (list, ``{"findings": [...]}`` or single object)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "findings" in data and isinstance(data["findings"], list):
        raw_list = data["findings"]
    elif isinstance(data, list):
        raw_list = data
    elif isinstance(data, dict):
        raw_list = [data]
    else:
        raise ValueError(f"Unsupported findings JSON root type in {p}: {type(data).__name__}")
    return [validate_finding(f) for f in raw_list]


def findings_summary(findings: list[dict[str, Any]]) -> dict[str, Any]:
    by_layer = Counter(f["layer_id"] for f in findings)
    by_necessity = Counter(f["necessity"] for f in findings)
    by_criticality = Counter(f["criticality"] for f in findings)
    by_path = Counter(f.get("path_relevance", "shared") for f in findings)
    return {
        "total": len(findings),
        "by_layer": dict(sorted(by_layer.items())),
        "by_path_relevance": dict(sorted(by_path.items())),
        "by_necessity": dict(sorted(by_necessity.items())),
        "by_criticality": dict(sorted(by_criticality.items())),
    }


def findings_to_json_dict(findings: list[dict[str, Any]]) -> dict[str, Any]:
    normalized = [validate_finding(f) for f in findings]
    return {
        "schema_version": FINDINGS_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(normalized),
        "summary": findings_summary(normalized),
        "findings": normalized,
    }


def render_findings_markdown(
    findings: list[dict[str, Any]],
    *,
    title: str = "LiteNPU Software-Stack Findings",
) -> str:
    norm = [validate_finding(f) for f in findings]
    lines: list[str] = [f"# {title}", ""]
    summary = findings_summary(norm)
    lines.append(f"- **Total findings**: {summary['total']}")
    if summary["by_necessity"]:
        lines.append("- **By necessity**: " + ", ".join(f"`{k}`={v}" for k, v in summary["by_necessity"].items()))
    if summary["by_criticality"]:
        lines.append("- **By criticality**: " + ", ".join(f"`{k}`={v}" for k, v in summary["by_criticality"].items()))
    if summary["by_layer"]:
        lines.append("- **By layer**: " + ", ".join(f"`{k}`={v}" for k, v in summary["by_layer"].items()))
    if summary["by_path_relevance"]:
        lines.append("- **By path relevance**: " + ", ".join(f"`{k}`={v}" for k, v in summary["by_path_relevance"].items()))
    lines.extend(["", "## Summary Table", ""])
    lines.append("| # | ID | Model/Config | Layer | Stack | Path | Necessity | Criticality | Title |")
    lines.append("|---:|---|---|---|---|---|---|---|---|")
    for i, f in enumerate(norm, start=1):
        mc = "/".join(x for x in (f.get("model"), f.get("config")) if x) or "-"
        fid = f.get("id") or f"F{i:02d}"
        title_cell = str(f["title"]).replace("|", "\\|")
        lines.append(
            f"| {i} | {fid} | {mc} | `{f['layer_id']}` | `{f.get('stack', 'unknown')}` | "
            f"`{f.get('path_relevance', '-')}` | `{f['necessity']}` | `{f['criticality']}` | {title_cell} |"
        )
    lines.extend(["", "## Details", ""])
    for i, f in enumerate(norm, start=1):
        fid = f.get("id") or f"F{i:02d}"
        lines.append(f"### {fid} — {f['title']}")
        lines.append("")
        meta_bits = [
            f"**Layer**: `{f['layer_id']}`",
            f"**Necessity**: `{f['necessity']}`",
            f"**Criticality**: `{f['criticality']}`",
        ]
        if f.get("model"):
            meta_bits.append(f"**Model**: `{f['model']}`")
        if f.get("family"):
            meta_bits.append(f"**Family**: `{f['family']}`")
        if f.get("config"):
            meta_bits.append(f"**Config**: `{f['config']}`")
        meta_bits.append(f"**Stack**: `{f.get('stack', 'unknown')}`")
        meta_bits.append(f"**Path relevance**: `{f.get('path_relevance', '-')}`")
        lines.append(" · ".join(meta_bits))
        lines.append("")
        if f.get("summary"):
            lines.append(str(f["summary"]))
            lines.append("")
        if f.get("evidence"):
            lines.append("**Evidence**")
            lines.append("")
            for ev in f["evidence"]:
                if isinstance(ev, (dict, list)):
                    lines.append(f"- `{json.dumps(ev, sort_keys=True)}`")
                else:
                    lines.append(f"- {ev}")
            lines.append("")
        if f.get("locations"):
            lines.append("**Locations**")
            lines.append("")
            for loc in f["locations"]:
                lines.append(f"- `{loc}`")
            lines.append("")
        if f.get("metrics"):
            lines.append("**Metrics**")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(f["metrics"], indent=2, sort_keys=True))
            lines.append("```")
            lines.append("")
        if f.get("recommendation"):
            lines.append("**Recommendation**")
            lines.append("")
            lines.append(str(f["recommendation"]))
            lines.append("")
        if f.get("tags"):
            lines.append("**Tags**: " + ", ".join(f"`{t}`" for t in f["tags"]))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def emit_findings(
    findings: list[dict[str, Any]],
    *,
    json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
    title: str = "LiteNPU Software-Stack Findings",
) -> dict[str, Any]:
    """Normalize and write findings JSON and/or Markdown; returns the JSON document."""
    doc = findings_to_json_dict(findings)
    if json_path is not None:
        p = Path(json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if markdown_path is not None:
        p = Path(markdown_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_findings_markdown(doc["findings"], title=title), encoding="utf-8")
    return doc


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate/normalize LiteNPU findings JSON and emit JSON+Markdown.",
    )
    parser.add_argument("--input", required=True, help="Input findings JSON file.")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory for findings.json + findings.md (default: alongside input).")
    parser.add_argument("--json-name", default="findings.json")
    parser.add_argument("--md-name", default="findings.md")
    parser.add_argument("--title", default="LiteNPU Software-Stack Findings")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)

    findings = load_findings(args.input)
    if args.validate_only:
        doc = findings_to_json_dict(findings)
        print(json.dumps({"valid": True, "count": doc["count"], "summary": doc["summary"]}, indent=2))
        return 0
    out_dir = Path(args.output_dir) if args.output_dir else Path(args.input).resolve().parent
    doc = emit_findings(
        findings,
        json_path=out_dir / args.json_name,
        markdown_path=out_dir / args.md_name,
        title=args.title,
    )
    print(f"[findings] normalized={doc['count']} -> {out_dir / args.json_name}, {out_dir / args.md_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "FINDINGS_SCHEMA_VERSION",
    "SOFTWARE_LAYERS",
    "SOFTWARE_LAYER_COMPONENTS",
    "SOFTWARE_LAYER_LEAVES",
    "NECESSITY_VALUES",
    "CRITICALITY_VALUES",
    "STACK_VALUES",
    "PATH_RELEVANCE_VALUES",
    "default_stack_for_layer",
    "default_path_relevance",
    "canonicalize_layer",
    "make_finding",
    "validate_finding",
    "load_findings",
    "findings_summary",
    "findings_to_json_dict",
    "render_findings_markdown",
    "emit_findings",
]
