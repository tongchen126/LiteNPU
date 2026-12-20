#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Host-side ONNX Runtime / ExecuTorch partition and driver/session analysis.

No FPGA or proprietary runtime SDK is required:

* **Partitioners**: runs the repository's real ORT
  :func:`adapters.onnxruntime.ep_partitioner.partition_onnx_for_litenpu` and the
  ET/ORT node eligibility predicate
  :func:`adapters.executorch.aot_partitioner.can_partition_onnx_node` for the
  selected ``HardwareConfig`` under both ``disabled`` and ``auto_cpu`` policies.
  (The real ExecuTorch Edge-dialect path needs optional ``torch``/``executorch``;
  availability is reported and ONNX node decisions are used as the host-side proxy.)
* **Boundary IO / layout / copy model**: mirrors the framework-wrapper host-view
  path through the Phase 6 thin adapters (``litenpu_context_*`` ->
  ``driver/common/litenpu_exec_io.c``, the sole user tensor boundary: LOGICAL
  layout detection, fused single-pass FP32 quantize/dequantize + layout/strided
  staging without an FP32 temp buffer, staging allocation, prepack, tensor layout
  transpose), ``driver/common/litenpu_exec_shape_cache.c`` (shape cache, ext-BO,
  staging/pin/sequence and eviction ownership), ``driver/common/litenpu_exec_core.c``
  (execution-core lifecycle/mode orchestration), ``driver/common/litenpu_exec_async.c``
  (async slots/batch orchestration), ``driver/common/litenpu_exec_error.c``
  (per-core error state), ``driver/common/litenpu_session.c`` (public session
  entry wrappers/defaults), and the split runner owner modules
  (``litenpu_runner.c`` lifecycle/introspection + ``litenpu_runner_io.c``
  IO/prepack/cache/copies/hot sync helpers + ``litenpu_runner_templates.c`` +
  ``litenpu_runner_kg.c`` + ``litenpu_runner_async.c`` synchronous/async/batch +
  ``litenpu_runner_rows.c``; staging -> arena
  input copy and arena -> staging output copy live in the rows module, while
  direct-BO zero-copy is skipped when layout != NONE or no BO).
  The ORT ``KernelComputeV2`` and ET
  ``BackendInterface::execute`` wrappers build LOGICAL host views without a BO;
  the direct C / ET standalone tensor-view APIs forward caller views unchanged
  (RAW/LOGICAL and optional BO).
* **Runner/session boundary metrics**: mirrors static runner plan flags
  (``pure_hw_single_seg``, ``num_steps``, direct-in/out eligibility, batch/async
  fast-path eligibility) without executing hardware.
* **Adapter / runtime pattern audit**: lightweight regex audit of current adapter
  and driver source files for Phase 6 thin-adapter markers (ORT shared model +
  pooled per-request contexts + stack/slot-owned views, no session-per-execute or
  per-execute heap views; ET shared model + per-thread TLS context + fixed stack
  views, no delegate/session), the intentional LOGICAL host views and explicit
  default-disabled fallback policy, plus driver layout/copy/FP32/session/runner
  markers.
"""

from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path
import re
import time
from typing import Any

import onnx

from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    TRANSPOSE_SUBOP_MAT2D,
    IO_PREPACK_NONE,
    IO_PREPACK_KIND_NAMES,
    dtype_element_bytes,
    io_binding_logical_channels,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
)
from litenpu.compiler import CompiledPackage
from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
    partition_onnx_for_litenpu,
)
from litenpu.adapters.executorch.aot_partitioner import (
    _CPU_ONLY_OPS as ET_CPU_ONLY_OPS,
    _POINTWISE_DMA_OPS as ET_POINTWISE_DMA_OPS,
    _SPATIAL_POOL_OPS as ET_SPATIAL_POOL_OPS,
    _TRANSFORMER_OPS as ET_TRANSFORMER_OPS,
    _ZERO_COST_OPS as ET_ZERO_COST_OPS,
    can_partition_onnx_node,
)

from test.profiling.catalog import repo_root, resolve_onnx_path
from test.profiling.structural import (
    _is_noop_alias,
    _runner_total_out_rows,
    compute_runner_plan,
)


# Source Pattern Audit (static grep-style evidence hooks) ----------------------------------------

_SOURCE_PATTERNS: tuple[tuple[str, str, str], ...] = (
    ("ort_logical_layout_view", "adapters/onnxruntime/litenpu_ort_custom_op.c", r"LITENPU_IO_LAYOUT_LOGICAL"),
    ("ort_context_pool_slots", "adapters/onnxruntime/litenpu_ort_custom_op.c", r"litenpu_ort_ctx_slot_t"),
    ("ort_context_run_calls", "adapters/onnxruntime/litenpu_ort_custom_op.c", r"litenpu_context_run(?:_batch)?\("),
    ("ort_shared_model_context_create", "adapters/onnxruntime/litenpu_ort_custom_op.c", r"litenpu_model_(?:load_buffer_ex|create_context_ex)\("),
    ("ort_kernel_mutex_guard", "adapters/onnxruntime/litenpu_ort_custom_op.c", r"pthread_mutex_lock\(&kernel->mu\)"),
    ("ort_default_fallback_disabled", "adapters/onnxruntime/litenpu_ort_custom_op.c", r"policy\s*=\s*LITENPU_FALLBACK_DISABLED"),
    ("ort_stack_io_views", "adapters/onnxruntime/litenpu_ort_custom_op.c", r"LITENPU_ORT_STACK_IO"),
    ("ort_slot_owned_view_buffers", "adapters/onnxruntime/litenpu_ort_custom_op.c", r"slot->(?:in|out)_views"),
    ("et_logical_layout_view", "adapters/executorch/litenpu_et_backend.cpp", r"LITENPU_IO_LAYOUT_LOGICAL"),
    ("et_per_thread_tls_context_cache", "adapters/executorch/litenpu_et_backend.cpp", r"thread_local\s+ThreadContextCache\s+g_thread_context_cache"),
    ("et_context_acquire", "adapters/executorch/litenpu_et_backend.cpp", r"acquire_thread_context\("),
    ("et_shared_model_load", "adapters/executorch/litenpu_et_backend.cpp", r"litenpu_model_load_buffer\("),
    ("et_context_create_from_shared_model", "adapters/executorch/litenpu_et_backend.cpp", r"litenpu_model_create_context_ex\("),
    ("et_context_api_execution", "adapters/executorch/litenpu_et_backend.cpp", r"litenpu_context_(?:run(?:_async|_batch)?|poll|wait|cancel)\("),
    ("et_fixed_stack_io_views", "adapters/executorch/litenpu_et_backend.cpp", r"kMaxIoViews"),
    ("et_handle_mutex_guard", "adapters/executorch/litenpu_et_backend.cpp", r"MutexGuard\s+\w+\(handle->mu\)"),
    ("et_default_fallback_disabled", "adapters/executorch/litenpu_et_backend.cpp", r"cfg\.fallback_policy\s*=\s*LITENPU_FALLBACK_DISABLED"),
    ("session_layout_transpose_scalar_loops", "driver/common/litenpu_exec_io.c", r"static void sess_(?:pack_strided|unpack_strided|pack_layout_to_nhwc|unpack_nhwc_to_layout)\("),
    ("session_staging_buffer_cache", "driver/common/litenpu_exec_io.c", r"staging_host"),
    ("session_fp32_quant_dequant_calls", "driver/common/litenpu_exec_io.c", r"(?:litenpu_cpu_(?:quantize|dequantize)_f32|lp_layout_(?:quantize|dequantize)_f32_strided)\("),
    ("session_sync_single_sample_api", "driver/common/litenpu_session.c", r"int litenpu_session_run\("),
    ("session_batch_fastpath_guard", "driver/common/litenpu_exec_async.c", r"if \(!litenpu_runner_is_pure_hw_single_seg\("),
    ("session_shape_cache", "driver/common/litenpu_exec_shape_cache.c", r"(?:sess_cache_key_matches|litenpu_exec_shape_cache_try_lookup)\("),
    ("runner_input_memcpy_to_arena", "driver/common/litenpu_runner_rows.c", r"int ltr_copy_input_rows\("),
    ("runner_output_copy_from_arena", "driver/common/litenpu_runner_rows.c", r"int ltr_copy_output_logical\("),
    ("runner_pure_hw_single_seg_check", "driver/common/litenpu_runner.c", r"bool litenpu_runner_is_pure_hw_single_seg"),
    ("runner_async_requires_pure_hw", "driver/common/litenpu_runner_async.c", r"if \(!litenpu_runner_is_pure_hw_single_seg\(runner\)\)"),
)

_SOURCE_AUDIT_CACHE: dict[str, Any] | None = None


def source_pattern_audit(force: bool = False) -> dict[str, Any]:
    """Scan adapter/driver sources for current thin-adapter and runtime patterns (cached)."""
    global _SOURCE_AUDIT_CACHE
    if _SOURCE_AUDIT_CACHE is not None and not force:
        return _SOURCE_AUDIT_CACHE
    root = repo_root()
    patterns_out: list[dict[str, Any]] = []
    by_name: dict[str, Any] = {}
    for name, rel_file, pattern in _SOURCE_PATTERNS:
        path = root / rel_file
        hits: list[dict[str, Any]] = []
        if path.is_file():
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                lines = []
            regex = re.compile(pattern)
            for lineno, line in enumerate(lines, start=1):
                if regex.search(line):
                    hits.append({
                        "line": lineno,
                        "text": line.strip()[:200],
                    })
        rec = {
            "name": name,
            "file": rel_file,
            "pattern": pattern,
            "hit_count": len(hits),
            "hits": hits[:6],
        }
        patterns_out.append(rec)
        by_name[name] = rec["hit_count"]
    audit = {
        "kind": "static_source_audit",
        "files_scanned": len({p[1] for p in _SOURCE_PATTERNS}),
        "pattern_count": len(patterns_out),
        "patterns": patterns_out,
        "summary_counts": by_name,
    }
    _SOURCE_AUDIT_CACHE = audit
    return audit


# ONNX Runtime / ExecuTorch Partitioner Analysis --------------------------------------------------

def _const_init_names(model: onnx.ModelProto) -> set[str]:
    return {init.name for init in model.graph.initializer if init.name}


def _is_const_dq(node: onnx.NodeProto, init_names: set[str]) -> bool:
    return node.op_type == "DequantizeLinear" and all(
        (not x) or (x in init_names) for x in node.input
    )


def _node_reject_reason(
    node: onnx.NodeProto,
    init_names: set[str],
    hw_config: HardwareConfig,
    fallback_policy: str,
) -> str | None:
    """Return a concise rejection reason for a node under the given policy, or None."""
    op = str(node.op_type)
    if fallback_policy == "disabled":
        if _is_const_dq(node, init_names):
            return "const_weight_dequantize (folded/cluster metadata)"
        if op in ET_CPU_ONLY_OPS:
            return "cpu_only_op"
        if op == "MatMulNBits" and HWFeature.LOWBIT not in hw_config.features:
            return "missing_feature:LOWBIT"
        if op in ET_SPATIAL_POOL_OPS and HWFeature.SPATIAL2D not in hw_config.features:
            return "missing_feature:SPATIAL2D"
        if op in ET_TRANSFORMER_OPS and HWFeature.TRANSFORMER not in hw_config.features:
            return "missing_feature:TRANSFORMER"
        if op in ET_POINTWISE_DMA_OPS and op not in ("Relu", "Clip") and HWFeature.POINTWISE not in hw_config.features:
            return "missing_feature:POINTWISE"
        if op == "Resize":
            for attr in node.attribute:
                if attr.name == "mode" and attr.type == onnx.AttributeProto.STRING and attr.s:
                    mode = attr.s.decode("utf-8", errors="replace").lower()
                    if mode != "nearest":
                        return f"unsupported_resize_mode:{mode}"
            return "resize_partitioner_rejected_or_attr"
        if op == "Pad":
            for attr in node.attribute:
                if attr.name == "mode" and attr.type == onnx.AttributeProto.STRING and attr.s:
                    mode = attr.s.decode("utf-8", errors="replace").lower()
                    if mode != "constant":
                        return f"unsupported_pad_mode:{mode}"
            return "pad_partitioner_rejected_or_attr"
        if op not in ET_ZERO_COST_OPS and op not in ET_CPU_ONLY_OPS and op not in (
            "Conv", "QLinearConv", "Gemm", "MatMul", "QLinearMatMul", "BatchNormalization",
            "Resize", "Pad", "Gather", "MaxPool", "AveragePool", "GlobalAveragePool",
            "GlobalMaxPool", "QLinearAveragePool", "QLinearGlobalAveragePool",
        ):
            return "op_not_in_frontend_dispatch"
    # If the real predicate rejects despite our heuristics, fall back to generic reason.
    try:
        ok = bool(can_partition_onnx_node(node, hw_config=hw_config, fallback_policy=fallback_policy))
    except Exception as exc:  # noqa: BLE001
        return f"predicate_error:{type(exc).__name__}"
    if ok:
        return None
    return "partitioner_predicate_rejected"


def _partition_summary(model: onnx.ModelProto, hw_config: HardwareConfig, policy: str) -> dict[str, Any]:
    init_names = _const_init_names(model)
    orig_nodes = list(model.graph.node)
    orig_count = len(orig_nodes)
    orig_const_dq = sum(1 for n in orig_nodes if _is_const_dq(n, init_names))

    node_decisions: list[dict[str, Any]] = []
    eligible_count = 0
    rejected_by_op: Counter[str] = Counter()
    rejected_by_reason: Counter[str] = Counter()
    for idx, node in enumerate(orig_nodes):
        try:
            eligible = bool(can_partition_onnx_node(
                node, hw_config=hw_config, fallback_policy=policy
            ))
        except Exception as exc:  # noqa: BLE001
            eligible = False
            reason = f"predicate_error:{type(exc).__name__}"
        else:
            reason = None if eligible else _node_reject_reason(
                node, init_names, hw_config, policy
            )
        if _is_const_dq(node, init_names) and policy == "disabled":
            # Partitioner treats constant DQs as metadata, not delegated compute nodes.
            eligible = False
            reason = reason or "const_weight_dequantize"
        if eligible:
            eligible_count += 1
        else:
            rejected_by_op[str(node.op_type)] += 1
            rejected_by_reason[reason or "unknown"] += 1
        node_decisions.append({
            "index": idx,
            "name": node.name or f"{node.op_type}_{idx}",
            "op_type": str(node.op_type),
            "eligible": eligible,
            "reason": reason,
        })

    t0 = time.perf_counter()
    partition_error: str | None = None
    custom_nodes: list[dict[str, Any]] = []
    remaining_nodes: list[dict[str, Any]] = []
    try:
        part_model = partition_onnx_for_litenpu(
            model, hw_config=hw_config, fallback_policy=policy
        )
        for nd in part_model.graph.node:
            if nd.domain == LITENPU_CUSTOM_OP_DOMAIN or nd.op_type == LITENPU_CUSTOM_OP_NAME:
                attrs: dict[str, Any] = {}
                pkg_len = 0
                for attr in nd.attribute:
                    if attr.name == "required_features":
                        attrs["required_features"] = int(attr.i)
                    elif attr.name == "num_layers":
                        attrs["num_layers"] = int(attr.i)
                    elif attr.name == "arena_bytes":
                        attrs["arena_bytes"] = int(attr.i)
                    elif attr.name == "fallback_policy":
                        attrs["fallback_policy"] = attr.s.decode("utf-8", errors="replace") if attr.s else ""
                    elif attr.name == "litenpu_pkg_tensor" and attr.type == onnx.AttributeProto.TENSOR:
                        t = attr.t
                        if t.raw_data:
                            pkg_len = len(t.raw_data)
                        else:
                            pkg_len = len(t.int32_data)
                    elif attr.name == "litenpu_pkg_blob" and attr.type == onnx.AttributeProto.STRING:
                        pkg_len = len(attr.s)
                custom_nodes.append({
                    "name": nd.name,
                    "inputs": [x for x in nd.input if x],
                    "outputs": [x for x in nd.output if x],
                    "pkg_bytes": int(pkg_len),
                    **attrs,
                })
            else:
                remaining_nodes.append({
                    "name": nd.name or f"{nd.op_type}",
                    "op_type": str(nd.op_type),
                    "domain": str(nd.domain),
                })
    except Exception as exc:  # noqa: BLE001
        partition_error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - t0
    remaining_const_dq = sum(
        1 for n in remaining_nodes if n["op_type"] == "DequantizeLinear"
    )
    removed_const_dq = max(0, orig_const_dq - remaining_const_dq)
    delegated_est = max(0, orig_count - len(remaining_nodes) - removed_const_dq) if partition_error is None else 0
    remaining_by_op = Counter(n["op_type"] for n in remaining_nodes)
    return {
        "policy": policy,
        "original_nodes": orig_count,
        "eligible_nodes_by_predicate": eligible_count,
        "predicate_rejected_by_op": dict(sorted(rejected_by_op.items())),
        "predicate_rejected_by_reason": dict(sorted(rejected_by_reason.items())),
        "custom_subgraphs": len(custom_nodes),
        "delegated_nodes_estimate": int(delegated_est),
        "remaining_cpu_nodes_count": len(remaining_nodes),
        "remaining_cpu_nodes_by_op": dict(sorted(remaining_by_op.items())),
        "remaining_cpu_nodes": remaining_nodes,
        "custom_subgraph_nodes": custom_nodes,
        "total_subgraph_pkg_bytes": int(sum(n.get("pkg_bytes", 0) for n in custom_nodes)),
        "partition_error": partition_error,
        "elapsed_s": round(elapsed, 6),
    }


def analyze_partitioners(
    onnx_path: Path | str,
    hw_config: HardwareConfig,
    *,
    policies: tuple[str, ...] = ("disabled", "auto_cpu"),
) -> dict[str, Any]:
    """Run ORT/ET partitioner host-side decisions and node eligibility summaries."""
    path = Path(onnx_path)
    if not path.is_file():
        return {
            "available": False,
            "error": f"ONNX file not found: {path.name}",
        }
    try:
        model = onnx.load(str(path))
        try:
            inferred = onnx.shape_inference.infer_shapes(model)
            model_for_part = inferred if inferred is not None else model
        except Exception:
            model_for_part = model
        out: dict[str, Any] = {
            "available": True,
            "onnx_sha_note": "host-side ONNX partitioner analysis; no framework SDK required",
            "torch_available": bool(importlib.util.find_spec("torch") is not None),
            "executorch_available": bool(importlib.util.find_spec("executorch") is not None),
            "policies": {},
            "executorch": {
                "mode": "onnx_node_eligibility_proxy",
                "note": (
                    "ExecuTorch AOT ONNX path uses the same can_partition_onnx_node predicate; "
                    "real Edge-dialect partitioner requires optional torch/executorch."
                ),
            },
        }
        for pol in policies:
            out["policies"][pol] = _partition_summary(model_for_part, hw_config, pol)
        # Convenience top-level summaries used in reports / finding hints.
        dis = out["policies"].get("disabled", {})
        auto = out["policies"].get("auto_cpu", {})
        out["summary"] = {
            "disabled_subgraphs": int(dis.get("custom_subgraphs", 0)),
            "disabled_delegated_nodes_estimate": int(dis.get("delegated_nodes_estimate", 0)),
            "disabled_remaining_cpu_nodes": int(dis.get("remaining_cpu_nodes_count", 0)),
            "auto_cpu_subgraphs": int(auto.get("custom_subgraphs", 0)),
            "auto_cpu_delegated_nodes_estimate": int(auto.get("delegated_nodes_estimate", 0)),
            "auto_cpu_remaining_cpu_nodes": int(auto.get("remaining_cpu_nodes_count", 0)),
        }
        out["executorch"]["node_eligibility_disabled"] = {
            k: dis.get(k) for k in (
                "eligible_nodes_by_predicate", "predicate_rejected_by_op",
                "predicate_rejected_by_reason",
            )
        }
        return out
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


# Boundary IO / Layout / Copy Static Analysis -----------------------------------------------------

_LAYOUT_NAMES = {0: "RAW", 1: "NCHW", 2: "NCL"}
_DTYPE_BYTES = {
    int(DType.INT8): 1,
    int(DType.UINT8): 1,
    int(DType.INT16): 2,
    int(DType.INT32): 4,
    int(DType.FP32): 4,
    int(DType.INT4): 0.5,
    int(DType.UINT4): 0.5,
}


def _binding_layout_xform(layout_code: int, ndim: int, shape: list[int]) -> str | None:
    if layout_code == 1 and ndim == 4 and len(shape) >= 4 and shape[1] > 1 and (shape[2] * shape[3]) > 1:
        return "nchw_nhwc"
    if layout_code == 2 and ndim == 3 and len(shape) >= 3 and shape[1] > 1 and shape[2] > 1:
        return "ncl_nlc"
    return None


def analyze_boundary_io(compiled: CompiledPackage, hw_config: HardwareConfig) -> dict[str, Any]:
    """Static model of Phase 6 thin-adapter/session boundary transforms, staging and copy passes."""
    lowered = compiled.lowered
    gir = compiled.graph_ir
    bindings = list(compiled.io_bindings)
    in_bindings = [b for b in bindings if int(b.direction) in (0, 2)]
    out_bindings = [b for b in bindings if int(b.direction) in (1, 2)]
    in_float_flags = list(gir.input_is_floats or [gir.input_is_float])
    out_float_flags = list(gir.output_is_floats or [gir.output_is_float])

    copy_passes: list[dict[str, Any]] = []
    io_records: list[dict[str, Any]] = []

    def _record(
        binding,
        direction: str,
        idx: int,
        is_float_boundary: bool,
    ) -> None:
        ndim = max(1, min(4, int(binding.ndim)))
        shape4 = [int(binding.shape0), int(binding.shape1), int(binding.shape2), int(binding.shape3)]
        shape = shape4[:ndim]
        elem_count = int(binding.byte_size / _DTYPE_BYTES.get(int(binding.dtype), 1)) if _DTYPE_BYTES.get(int(binding.dtype), 0) else int(binding.byte_size)
        if all(v > 0 for v in shape):
            prod = 1
            for v in shape:
                prod *= v
            if prod > 0:
                elem_count = prod
        layout = _LAYOUT_NAMES.get(int(binding.layout), f"LAYOUT_{int(binding.layout)}")
        layout_xform = _binding_layout_xform(int(binding.layout), ndim, shape)
        dtype_code = int(binding.dtype)
        quant_dtype = dtype_code in (int(DType.INT8), int(DType.UINT8))
        needs_quant = bool(direction == "input" and is_float_boundary and quant_dtype)
        needs_dequant = bool(direction == "output" and is_float_boundary and quant_dtype)
        prepack_kind = int(getattr(binding, "prepack_kind", IO_PREPACK_NONE))
        prepack_req = io_binding_requires_prepack(binding)
        storage_bytes = io_binding_storage_bytes(binding) if prepack_req else int(binding.byte_size)
        elem_b = dtype_element_bytes(dtype_code)
        logical_ch = int(io_binding_logical_channels(binding))
        padded_ch = int(getattr(binding, "row_stride_bytes", 0) // elem_b) if elem_b > 0 else 0
        staging_required = bool(layout_xform is not None or needs_quant or needs_dequant or prepack_req)
        fp32_bytes = int(elem_count * 4)
        q_bytes = int(binding.byte_size)

        if direction == "input":
            if prepack_req:
                if needs_quant:
                    copy_passes.append({
                        "stage": "input_prepack_fused_quant" + ("_layout" if layout_xform else ""),
                        "direction": "input",
                        "io_name": binding.name,
                        "bytes": storage_bytes,
                        "bytes_read": fp32_bytes,
                        "note": (
                            "fused input FP32 quantize" +
                            (" + layout transpose" if layout_xform else "") +
                            " + channel pad/zero-fill into padded staging rows"
                        ),
                    })
                elif layout_xform:
                    copy_passes.append({
                        "stage": "input_prepack_fused_layout",
                        "direction": "input",
                        "io_name": binding.name,
                        "bytes": storage_bytes,
                        "bytes_read": q_bytes,
                        "note": "fused layout transpose + channel pad/zero-fill into padded staging rows",
                    })
                else:
                    copy_passes.append({
                        "stage": "input_channel_prepack",
                        "direction": "input",
                        "io_name": binding.name,
                        "bytes": storage_bytes,
                        "bytes_read": q_bytes,
                        "note": "row copy + trailing-channel zero-point fill into padded staging rows",
                    })
            elif not prepack_req and needs_quant:
                if layout_xform:
                    # MF-17 fused input: lp_layout_quantize_f32_strided writes quantized
                    # bytes directly into staging_host (no intermediate FP32 temp).
                    copy_passes.append({
                        "stage": "input_fp32_quantize_layout_to_session_staging",
                        "direction": "input",
                        "io_name": binding.name,
                        "bytes": q_bytes,
                        "bytes_read": fp32_bytes,
                        "note": (
                            "lp_layout_quantize_f32_strided fused FP32 quantize + layout "
                            "transpose directly into quantized staging (no FP32 temp)"
                        ),
                    })
                else:
                    copy_passes.append({
                        "stage": "fp32_quantize_to_session_staging",
                        "direction": "input",
                        "io_name": binding.name,
                        "bytes": q_bytes,
                        "bytes_read": fp32_bytes,
                        "note": "litenpu_cpu_quantize_f32 with fixed-point rounding (no FP32 temp)",
                    })
            elif not prepack_req and layout_xform:
                copy_passes.append({
                    "stage": "framework_layout_transpose_quantized",
                    "direction": "input",
                    "io_name": binding.name,
                    "bytes": q_bytes,
                    "note": "sess_pack_layout_to_nhwc into quantized staging",
                })
            if staging_required or True:
                # Framework wrapper views (ORT KernelComputeV2 / ET BackendInterface::execute)
                # are LOGICAL host pointers without a BO -> runner copies host/staged data to arena.
                # Direct C/ET standalone tensor-view APIs can pass BO-backed RAW views unchanged.
                copy_passes.append({
                    "stage": "session_staging_to_runner_arena",
                    "direction": "input",
                    "io_name": binding.name,
                    "bytes": int(storage_bytes),
                    "note": (
                        "runner_copy_inputs_to_workspace / ltr_copy_input_rows memcpy or "
                        "row-pad copy of staged input bytes into the arena slot; framework "
                        "wrapper LOGICAL host views (ORT KernelComputeV2 / ET wrapper execute) "
                        "do not pass a BO, while direct C/ET tensor-view APIs may pass "
                        "BO-backed RAW views unchanged"
                    ),
                })
        else:
            # Framework wrapper output views are host LOGICAL pointers without BO -> runner
            # copies arena to staging; direct C/ET tensor-view APIs may pass BO-backed RAW views.
            copy_passes.append({
                "stage": "runner_arena_to_session_staging",
                "direction": "output",
                "io_name": binding.name,
                "bytes": q_bytes,
                "note": (
                    "runner_copy_outputs_from_workspace / ltr_copy_output_logical memcpy "
                    "or row-compact copy; framework wrapper LOGICAL host views do not pass "
                    "a BO, while direct C/ET tensor-view APIs may pass BO-backed RAW views "
                    "unchanged"
                ),
            })
            if needs_dequant:
                if layout_xform:
                    # MF-17 fused output: lp_layout_dequantize_f32_strided writes FP32
                    # directly into the caller view (no intermediate FP32 temp).
                    copy_passes.append({
                        "stage": "output_dequantize_layout_to_view",
                        "direction": "output",
                        "io_name": binding.name,
                        "bytes": fp32_bytes,
                        "bytes_read": q_bytes,
                        "note": (
                            "lp_layout_dequantize_f32_strided fused dequantize + layout "
                            "unpack directly into caller view (no FP32 temp)"
                        ),
                    })
                else:
                    copy_passes.append({
                        "stage": "dequantize_staging_to_fp32",
                        "direction": "output",
                        "io_name": binding.name,
                        "bytes": fp32_bytes,
                        "bytes_read": q_bytes,
                        "note": "litenpu_cpu_dequantize_f32 directly into contiguous caller view",
                    })
            elif layout_xform:
                copy_passes.append({
                    "stage": "framework_unpack_layout_quantized",
                    "direction": "output",
                    "io_name": binding.name,
                    "bytes": q_bytes,
                    "note": "sess_unpack_nhwc_to_layout scalar nested loops",
                })

        rec = {
            "io_index": idx,
            "direction": direction,
            "name": binding.name,
            "dtype": next((d.name for d in DType if int(d) == dtype_code), f"DTYPE_{dtype_code}"),
            "dtype_code": dtype_code,
            "layout": layout,
            "layout_code": int(binding.layout),
            "ndim": ndim,
            "shape": shape,
            "byte_size": int(binding.byte_size),
            "row_stride_bytes": int(binding.row_stride_bytes),
            "prepack_kind": prepack_kind,
            "prepack_kind_name": IO_PREPACK_KIND_NAMES.get(prepack_kind, f"PREPACK_{prepack_kind}"),
            "prepack_pad_value": int(getattr(binding, "prepack_pad_value", 0)) & 0xFF,
            "prepack_required": prepack_req,
            "storage_bytes": int(storage_bytes),
            "logical_channels": logical_ch,
            "padded_channels": padded_ch,
            "channel_expansion": round(float(padded_ch) / float(logical_ch), 6) if (logical_ch > 0 and padded_ch) else None,
            "prepack_fused_with_layout": bool(prepack_req and layout_xform is not None),
            "prepack_fused_with_fp32_quant": bool(prepack_req and needs_quant),
            "element_count": int(elem_count),
            "layout_xform": layout_xform,
            "layout_transpose_required_logical_view": layout_xform is not None,
            "framework_float_boundary": bool(is_float_boundary),
            "needs_fp32_quantize": needs_quant,
            "needs_fp32_dequantize": needs_dequant,
            "staging_required_logical_view": staging_required,
            "zero_copy_bo_possible_adapter_logical_view": bool(
                not staging_required and layout_xform is None
            ),
        }
        io_records.append(rec)

    for i, b in enumerate(in_bindings):
        _record(b, "input", i, bool(in_float_flags[i]) if i < len(in_float_flags) else True)
    for i, b in enumerate(out_bindings):
        _record(b, "output", i, bool(out_float_flags[i]) if i < len(out_float_flags) else True)

    total_passes = len(copy_passes)
    total_bytes = int(sum(int(p.get("bytes", 0)) for p in copy_passes))
    layout_inputs = sum(1 for r in io_records if r["direction"] == "input" and r["layout_xform"])
    layout_outputs = sum(1 for r in io_records if r["direction"] == "output" and r["layout_xform"])
    quant_inputs = sum(1 for r in io_records if r["needs_fp32_quantize"])
    dequant_outputs = sum(1 for r in io_records if r["needs_fp32_dequantize"])
    return {
        "kind": "static_estimate",
        "note": (
            "Mirrors driver/common/litenpu_exec_io.c LOGICAL-view handling (fused single-pass "
            "FP32 quantize/dequantize + layout staging per MF-17, no trailing FP32 temp) and "
            "the split runner owner modules (litenpu_runner.c/io/templates/kg/async) plus "
            "litenpu_runner_rows.c staging/arena copies. "
            "Phase 6 thin adapters execute via the public litenpu_context_* API; the framework "
            "wrappers (ORT KernelComputeV2 / ET BackendInterface::execute) pass FP32 for float "
            "QDQ boundaries with LOGICAL host views and no BO, while direct C/ET standalone "
            "tensor-view APIs forward caller views unchanged (RAW/LOGICAL and optional BO). "
            "This copy-pass estimate models the framework-wrapper LOGICAL host-view path; actual "
            "discrete-device BO_SYNC copies depend on backend; measured host wall timing is in phases.driver_probe."
        ),
        "io_bindings": io_records,
        "input_bindings": [r for r in io_records if r["direction"] == "input"],
        "output_bindings": [r for r in io_records if r["direction"] == "output"],
        "layout_transpose": {
            "input_count": layout_inputs,
            "output_count": layout_outputs,
            "any_required": bool(layout_inputs or layout_outputs),
            "input_elements_total": int(sum(r["element_count"] for r in io_records if r["direction"] == "input" and r["layout_xform"])),
            "output_elements_total": int(sum(r["element_count"] for r in io_records if r["direction"] == "output" and r["layout_xform"])),
        },
        "fp32_boundary": {
            "quantize_inputs": quant_inputs,
            "dequantize_outputs": dequant_outputs,
            "any_required": bool(quant_inputs or dequant_outputs),
        },
        "input_prepack": {
            "required": bool(any(r["prepack_required"] for r in io_records)),
            "input_count": int(sum(1 for r in io_records if r["direction"] == "input" and r["prepack_required"])),
            "fused_with_layout_count": int(sum(1 for r in io_records if r["prepack_fused_with_layout"])),
            "fused_with_fp32_quant_count": int(sum(1 for r in io_records if r["prepack_fused_with_fp32_quant"])),
            "logical_bytes_total": int(sum(r["byte_size"] for r in io_records if r["direction"] == "input" and r["prepack_required"])),
            "storage_bytes_total": int(sum(r["storage_bytes"] for r in io_records if r["direction"] == "input" and r["prepack_required"])),
            "bindings": [
                {
                    "name": r["name"],
                    "prepack_kind": r["prepack_kind"],
                    "prepack_kind_name": r["prepack_kind_name"],
                    "prepack_pad_value": r["prepack_pad_value"],
                    "logical_channels": r["logical_channels"],
                    "padded_channels": r["padded_channels"],
                    "channel_expansion": r["channel_expansion"],
                    "logical_bytes": r["byte_size"],
                    "storage_bytes": r["storage_bytes"],
                    "row_stride_bytes": r["row_stride_bytes"],
                    "fused_with_layout": r["prepack_fused_with_layout"],
                    "fused_with_fp32_quant": r["prepack_fused_with_fp32_quant"],
                }
                for r in io_records if r["direction"] == "input" and r["prepack_required"]
            ],
            "note": "Session/emulator/runtime prepack input rows into padded internal layout; no graph CPU PAD layer.",
        },
        "estimated_copy_passes": copy_passes,
        "estimated_copy_pass_count": total_passes,
        "estimated_copy_bytes_total": total_bytes,
    }


# Driver / Runner / Session Static Boundary Metrics -----------------------------------------------

def _direct_in_eligible(compiled: CompiledPackage, hw_config: HardwareConfig, kinds: list[str]) -> tuple[bool, str]:
    lowered = compiled.lowered
    in_bindings = [b for b in compiled.io_bindings if int(b.direction) in (0, 2)]
    if len(in_bindings) != 1:
        return False, "requires single input binding"
    if int(in_bindings[0].direction) != 0:
        return False, "input binding direction is not INPUT"
    first_idx = next((i for i, k in enumerate(kinds) if k != "noop"), None)
    if first_idx is None:
        return False, "no non-noop layers"
    if kinds[first_idx] != "pure_hw":
        return False, f"first non-noop layer is {kinds[first_idx]} (must be pure_hw)"
    d = lowered.layer_descs[first_idx]
    if int(d.out_dtype) & (1 << 13):  # LAYER_SPACE_IN_ONCHIP
        return False, "first layer input is on-chip"
    if int(d.in_arena_off) != int(in_bindings[0].arena_offset):
        return False, "first layer input offset != input binding offset"
    if (int(d.out_dtype) & (1 << 15)) == 0 and int(d.out_arena_off) == int(in_bindings[0].arena_offset):
        return False, "first layer output aliases input arena offset"
    if int(d.op_type) in (int(OpType.WHERE_SELECT), int(OpType.CONCAT), int(OpType.GATHER)):
        return False, "first op type not direct-in eligible"
    blocked_flags = int(LayerFlags.STRIDED_IN | LayerFlags.PAD64_IN | LayerFlags.TILE_BLOCKED_IN)
    if int(d.flags) & blocked_flags:
        return False, "first layer has strided/pad64/tile-blocked input"
    # Check later readers of input binding arena interval.
    for li in range(first_idx + 1, len(lowered.layer_descs)):
        if kinds[li] == "noop":
            continue
        lk = lowered.layer_descs[li]
        in_onchip = bool(int(lk.out_dtype) & (1 << 13))
        if (not in_onchip) and int(lk.in_arena_off) == int(in_bindings[0].arena_offset):
            return False, f"later layer L{li} also reads input arena offset"
    in_storage_b = int(io_binding_storage_bytes(in_bindings[0])) if io_binding_requires_prepack(in_bindings[0]) else int(in_bindings[0].byte_size)
    if int(d.op_type) in (int(OpType.GEMM), int(OpType.CONV2D)):
        if int(d.flags) & int(LayerFlags.SPATIAL_IM2COL):
            frame_b = int(d.in_h) * int(d.in_w) * int(d.in_c)
            dma_bytes = max(int(hw_config.dma_bus_width // 8), 1)
            if not ((int(d.in_c) == int(hw_config.tile_k) or (int(d.in_c) % dma_bytes) == 0) and
                    frame_b <= in_storage_b):
                return False, "spatial_im2col direct-in alignment/frame constraint not met"
        else:
            m_log = int(d.out_h) * int(d.out_w)
            if m_log == 0 or m_log > int(d.m_padded):
                m_log = int(d.m_padded)
            if not (int(d.k_padded) == int(d.in_c) and
                    m_log * int(d.k_padded) <= in_storage_b):
                return False, "GEMM/CONV direct-in requires k_padded==in_c and input span enough"
    else:
        return False, "first op not GEMM/CONV2D"
    if io_binding_requires_prepack(in_bindings[0]):
        return True, "static runner direct-in eligibility met (requires prepacked caller BO of storage_bytes for zero-copy)"
    return True, "static runner direct-in eligibility met (requires caller BO for zero-copy)"


def _direct_out_eligible(compiled: CompiledPackage, hw_config: HardwareConfig, kinds: list[str]) -> tuple[bool, str]:
    lowered = compiled.lowered
    out_bindings = [b for b in compiled.io_bindings if int(b.direction) in (1, 2)]
    if len(out_bindings) != 1:
        return False, "requires single output binding"
    if int(out_bindings[0].direction) != 1:
        return False, "output binding direction is not OUTPUT"
    last_idx = next((i for i in range(len(kinds) - 1, -1, -1) if kinds[i] != "noop"), None)
    if last_idx is None:
        return False, "no non-noop layers"
    if kinds[last_idx] != "pure_hw":
        return False, f"last non-noop layer is {kinds[last_idx]} (must be pure_hw)"
    ll = lowered.layer_descs[last_idx]
    if int(ll.out_dtype) & (1 << 15):
        return False, "last layer output is on-chip"
    if int(ll.out_arena_off) != int(out_bindings[0].arena_offset):
        return False, "last layer output offset != output binding offset"
    if int(ll.op_type) == int(OpType.CONCAT):
        return False, "last op CONCAT not direct-out eligible"
    blocked_flags = int(LayerFlags.STRIDED_OUT | LayerFlags.PAD64_OUT | LayerFlags.TILE_BLOCKED_OUT)
    if int(ll.flags) & blocked_flags:
        return False, "last layer has strided/pad64/tile-blocked output"
    for li in range(0, last_idx):
        if kinds[li] == "noop":
            continue
        lk = lowered.layer_descs[li]
        out_onchip = bool(int(lk.out_dtype) & (1 << 15))
        if (not out_onchip) and int(lk.out_arena_off) == int(out_bindings[0].arena_offset):
            return False, f"earlier layer L{li} also writes output arena offset"
    if int(ll.op_type) in (int(OpType.GEMM), int(OpType.CONV2D)) and int(ll.aux_u16) <= 1:
        m_log = int(ll.out_h) * int(ll.out_w)
        if m_log == 0 or m_log > int(ll.m_padded):
            m_log = int(ll.m_padded)
        if not (int(ll.n_padded) == int(ll.out_c) and
                m_log * int(ll.n_padded) == int(out_bindings[0].byte_size)):
            return False, "GEMM/CONV direct-out requires n_padded==out_c and exact output bytes"
        return True, "static runner direct-out eligibility met (requires caller BO for zero-copy)"
    return False, "last op not GEMM/CONV2D (aux groups <=1)"


def analyze_driver_static(
    compiled: CompiledPackage,
    hw_config: HardwareConfig,
    structure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Static session/context/runner boundary metrics matching compiler/runner semantics."""
    if structure is None:
        from test.profiling.structural import profile_structure
        structure = profile_structure(compiled, hw_config)
    comp = structure["compile"]
    kinds = compute_runner_plan(compiled.lowered.layer_descs, hw_config)["layer_kinds"]
    direct_in_ok, direct_in_reason = _direct_in_eligible(compiled, hw_config, kinds)
    direct_out_ok, direct_out_reason = _direct_out_eligible(compiled, hw_config, kinds)
    pure = bool(comp["pure_hw_single_seg"])
    return {
        "runner_plan": {
            "pure_hw_single_seg": pure,
            "num_steps": int(comp["num_steps"]),
            "hw_segments": int(comp["hw_segments"]),
            "hybrid_steps": int(comp["hybrid_steps"]),
            "cpu_steps": int(comp["cpu_steps"]),
            "hw_submission_estimate": int(comp["hw_submission_estimate"]),
            "estimated_total_tile_descriptors": int(comp["estimated_total_tile_descriptors"]),
            "hw_layers": int(comp["hw_layers"]),
            "hybrid_layers": int(comp["hybrid_layers"]),
            "cpu_fallback_layers": int(comp["cpu_fallback_layers"]),
            "alias_layers": int(comp["alias_layers"]),
            "steps": comp["steps"],
        },
        "session_boundary": {
            "run_batch_fastpath_eligible": pure,
            "async_submit_fastpath_eligible": pure,
            "non_pure_hw_async_uses_sync_fallback": not pure,
            "generic_batch_window_w1_for_non_pure_hw": not pure,
            "default_arena_slots_on_ddr_single_core": 2,
            "shape_cache_entries": 8,
            "session_lock_held_during_sync_run": True,
            "note": (
                "Static mirror of driver session/context/runner decisions; Phase 6 adapters "
                "execute through litenpu_context_* (ORT pooled per-request contexts; ET "
                "per-thread TLS context) without holding an adapter lock across execute; "
                "no execution."
            ),
        },
        "direct_io_eligibility": {
            "direct_in_static_eligible": bool(direct_in_ok),
            "direct_in_reason": direct_in_reason,
            "direct_out_static_eligible": bool(direct_out_ok),
            "direct_out_reason": direct_out_reason,
            "adapter_path_zero_copy_bo_possible": True,
            "note": (
                "Runner direct-in/out zero-copy requires caller-passed 64B-aligned BO and "
                "layout_xform==NONE. Phase 6 direct C/ET standalone tensor-view APIs forward "
                "caller views unchanged, so BO-backed zero-copy is possible through those "
                "APIs; framework-wrapper paths (ORT KernelComputeV2 / ET "
                "BackendInterface::execute) still build LOGICAL host views without a BO and "
                "use the staging copies modeled by analyze_boundary_io()."
            ),
        },
        "memory_boundaries": {
            "arena_bytes": int(comp["arena_bytes"]),
            "scratch_bytes": int(comp["scratch_bytes"]),
            "onchip_bytes_used": int(comp["onchip_bytes_used"]),
            "required_onchip_kb": int(comp["required_onchip_kb"]),
            "weights_bytes": int(comp["weights_bytes"]),
            "epilogue_bytes": int(comp["epilogue_bytes"]),
            "input_bytes": int(comp["input_bytes"]),
            "input_storage_bytes": int(comp.get("input_storage_bytes", comp["input_bytes"])),
            "input_prepack_required": bool(comp.get("input_prepack_required", False)),
            "input_prepack": comp.get("input_prepack"),
            "output_bytes": int(comp["output_bytes"]),
        },
    }


# Combined Adapter + Driver Analysis Entry ---------------------------------------------------------

def analyze_adapters(
    compiled: CompiledPackage,
    hw_config: HardwareConfig,
    *,
    model_entry=None,
    onnx_path: Path | str | None = None,
    structure: dict[str, Any] | None = None,
    run_partitioner: bool = True,
) -> dict[str, Any]:
    """Return ``adapter_analysis`` dict (partitioners + boundary IO + source patterns)."""
    out: dict[str, Any] = {
        "available": True,
        "source_patterns": source_pattern_audit(),
        "boundary_io": analyze_boundary_io(compiled, hw_config),
    }
    if run_partitioner:
        if onnx_path is None and model_entry is not None:
            try:
                onnx_path = resolve_onnx_path(model_entry, auto_materialize=True)
            except Exception as exc:  # noqa: BLE001
                out["partitioners"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
                onnx_path = None
        if onnx_path is not None:
            out["partitioners"] = analyze_partitioners(onnx_path, hw_config)
        else:
            out["partitioners"] = {"available": False, "error": "no ONNX path provided"}
    else:
        out["partitioners"] = {"available": False, "error": "skipped by option"}

    # Cross-check compiler-inserted CPU/hybrid layers against the disabled policy.
    # ORT/ET `disabled` policy rejects a subgraph if compile lowering yields any
    # non-HW_ACCELERATED layer outside the boundary pass set (e.g. entry channel PAD).
    if structure is not None:
        boundary_pass_ops = {"NOP", "FLATTEN_RESHAPE", "QUANTIZE_INPUT", "DEQUANTIZE_OUTPUT"}
        cpu_blockers = []
        hybrid_blockers = []
        for layer in structure.get("layers", []):
            if layer.get("execution_class") == "cpu" and layer.get("op") not in boundary_pass_ops:
                cpu_blockers.append({
                    "index": layer["index"],
                    "name": layer["name"],
                    "op": layer["op"],
                    "reasons": layer.get("reasons", []),
                })
            if layer.get("execution_class") == "hybrid":
                hybrid_blockers.append({
                    "index": layer["index"],
                    "name": layer["name"],
                    "op": layer["op"],
                    "reasons": layer.get("hybrid_reasons", []),
                })
        out["compiler_policy_cross_check"] = {
            "compiler_non_boundary_cpu_layers": cpu_blockers,
            "compiler_hybrid_layers": hybrid_blockers,
            "disabled_policy_blocked_by_compiler_cpu_layers": bool(cpu_blockers),
            "note": (
                "`disabled` partitioners reject subgraphs whose compiled package has any "
                "non-HW_ACCELERATED layer outside ORT/ET boundary-pass ops; hybrid layers "
                "are HW_ACCELERATED but introduce extra CPU prepass/postpass steps."
            ),
        }
    return out


__all__ = [
    "source_pattern_audit",
    "analyze_partitioners",
    "analyze_boundary_io",
    "analyze_driver_static",
    "analyze_adapters",
]
