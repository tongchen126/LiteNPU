#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX Runtime Execution-Provider / CustomOp graph partitioner for LiteNPU."""

from copy import deepcopy
import heapq
import json
from typing import Any

import onnx
from onnx import helper

from litenpu.common import HardwareConfig, HWFeature, LayerFlags, OpType
from litenpu.compiler import capabilities
from litenpu.compiler.packer import compile_onnx_to_package

LITENPU_CUSTOM_OP_DOMAIN = "com.litenpu"
LITENPU_CUSTOM_OP_NAME   = "LiteNPUSubgraph"

# Compatibility aliases derived from the single-source `compiler.capabilities` tables.
_TRIVIAL_GLUE_OPS = capabilities.ONNX_BOUNDARY_OPS
_BOUNDARY_PASS_OPS = capabilities.BOUNDARY_PASS_LAYER_OPS
_PARTITION_METADATA_KEY = "litenpu.partition.diagnostics"


def _is_const_dq_node(node: onnx.NodeProto, init_map: dict[str, onnx.TensorProto]) -> bool:
    """Return True if `node` is a constant-weight/constant DequantizeLinear fed solely by initializers."""
    return node.op_type == "DequantizeLinear" and all(
        (not x) or (x in init_map) for x in node.input
    )


def _graph_free_names(graph: onnx.GraphProto) -> list[str]:
    """Return names used inside `graph` (recursively) that it neither defines nor receives as inputs."""
    defined: set[str] = {vi.name for vi in graph.input if vi.name}
    defined.update(init.name for init in graph.initializer if init.name)
    defined.update(si.values.name for si in graph.sparse_initializer if si.values.name)
    for nd in graph.node:
        defined.update(out for out in nd.output if out)

    free: list[str] = []
    seen: set[str] = set()
    for nd in graph.node:
        for name in _node_all_inputs(nd):
            if name not in defined and name not in seen:
                seen.add(name)
                free.append(name)
    return free


def _node_all_inputs(node: onnx.NodeProto) -> list[str]:
    """Return non-empty `node.input` names plus outer-scope names captured by GRAPH/GRAPHS attributes.

    `If`/`Loop`/`Scan` bodies may reference tensors of the enclosing graph without listing them in
    `node.input`; such free variables are real data dependencies for clustering, toposort, liveness
    and initializer retention. Order is first-seen and names are de-duplicated.
    """
    names: list[str] = []
    seen: set[str] = set()
    for inp in node.input:
        if inp and inp not in seen:
            seen.add(inp)
            names.append(inp)
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
            subgraphs = [attr.g]
        elif attr.type == onnx.AttributeProto.GRAPHS:
            subgraphs = list(attr.graphs)
        else:
            continue
        for sg in subgraphs:
            for name in _graph_free_names(sg):
                if name not in seen:
                    seen.add(name)
                    names.append(name)
    return names


def _toposort_onnx_nodes(nodes: list[onnx.NodeProto]) -> list[onnx.NodeProto]:
    """Topologically sort `nodes` using Kahn's algorithm with stable original-order tie-breaking."""
    n = len(nodes)
    if n <= 1:
        return list(nodes)
    prod_of: dict[str, int] = {}
    for idx, nd in enumerate(nodes):
        for out in nd.output:
            if out:
                prod_of[out] = idx
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for idx, nd in enumerate(nodes):
        seen_deps: set[int] = set()
        for inp in _node_all_inputs(nd):
            p = prod_of.get(inp)
            if p is not None and p != idx and p not in seen_deps:
                seen_deps.add(p)
                adj[p].append(idx)
                indeg[idx] += 1
    heap: list[int] = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    ordered: list[onnx.NodeProto] = []
    while heap:
        u = heapq.heappop(heap)
        ordered.append(nodes[u])
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    if len(ordered) != n:
        raise ValueError("Cycle detected while topologically sorting partitioned ONNX graph.")
    return ordered


def _clone_value_info_map(model: onnx.ModelProto) -> dict[str, onnx.ValueInfoProto]:
    vi_map: dict[str, onnx.ValueInfoProto] = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if vi.name and vi.name not in vi_map:
            vi_map[vi.name] = deepcopy(vi)
    return vi_map


def _build_subgraph_model(
    base_model: onnx.ModelProto,
    node_indices: list[int],
    vi_map: dict[str, onnx.ValueInfoProto],
    init_map: dict[str, onnx.TensorProto],
    producer_of: dict[str, int],
    consumers_of: dict[str, list[int]],
    graph_outputs: set[str],
    subgraph_name: str,
) -> tuple[onnx.ModelProto, list[str], list[str]] | None:
    """Extract a standalone `onnx.ModelProto` for `node_indices` with resolved IO & initializers."""
    nodes = [deepcopy(base_model.graph.node[i]) for i in node_indices]
    idx_set = set(node_indices)

    # Pull in constant-only DequantizeLinear nodes feeding this cluster if needed.
    extra_const_nodes: list[onnx.NodeProto] = []
    extra_seen: set[int] = set()
    for n in nodes:
        for inp in _node_all_inputs(n):
            p_idx = producer_of.get(inp)
            if p_idx is None or p_idx in idx_set or p_idx in extra_seen:
                continue
            p_node = base_model.graph.node[p_idx]
            if _is_const_dq_node(p_node, init_map):
                extra_seen.add(p_idx)
                extra_const_nodes.append(deepcopy(p_node))

    all_nodes = extra_const_nodes + nodes
    produced_inside: set[str] = set()
    for n in all_nodes:
        for out in n.output:
            if out:
                produced_inside.add(out)

    sub_input_names: list[str] = []
    sub_input_seen: set[str] = set()
    sub_init_names: list[str] = []
    sub_init_seen: set[str] = set()

    for n in all_nodes:
        for inp in _node_all_inputs(n):
            if inp in produced_inside:
                continue
            if inp in init_map:
                if inp not in sub_init_seen:
                    sub_init_seen.add(inp)
                    sub_init_names.append(inp)
            elif inp not in sub_input_seen:
                sub_input_seen.add(inp)
                sub_input_names.append(inp)

    sub_output_names: list[str] = []
    sub_output_seen: set[str] = set()
    for n in nodes:
        for out in n.output:
            if not out or out in sub_output_seen:
                continue
            is_ext_consumed = any(c not in idx_set for c in consumers_of.get(out, ()))
            if out in graph_outputs or is_ext_consumed:
                sub_output_seen.add(out)
                sub_output_names.append(out)

    if not sub_input_names or not sub_output_names:
        return None

    sub_inputs: list[onnx.ValueInfoProto] = []
    for name in sub_input_names:
        vi = vi_map.get(name)
        if vi is None:
            return None
        sub_inputs.append(deepcopy(vi))

    sub_outputs: list[onnx.ValueInfoProto] = []
    for name in sub_output_names:
        vi = vi_map.get(name)
        if vi is None:
            return None
        sub_outputs.append(deepcopy(vi))

    sub_inits = [deepcopy(init_map[name]) for name in sub_init_names]
    sub_graph = helper.make_graph(
        nodes=all_nodes,
        name=subgraph_name,
        inputs=sub_inputs,
        outputs=sub_outputs,
        initializer=sub_inits,
    )
    sub_model = helper.make_model(
        sub_graph,
        opset_imports=[deepcopy(op) for op in base_model.opset_import],
    )
    sub_model.ir_version = base_model.ir_version
    return sub_model, sub_input_names, sub_output_names


def _find_convex_clusters(
    graph: onnx.GraphProto,
    eligible: list[bool],
) -> list[list[int]]:
    """Group contiguous topological eligible nodes into cycle-free convex clusters."""
    num_nodes = len(graph.node)
    producer_of: dict[str, int] = {}
    for idx, node in enumerate(graph.node):
        for out in node.output:
            if out:
                producer_of[out] = idx

    clusters: list[list[int]] = []
    cur_cluster: list[int] = []
    cur_set: set[int] = set()
    tainted: set[int] = set()

    def _flush() -> None:
        nonlocal cur_cluster, cur_set, tainted
        if cur_cluster:
            clusters.append(cur_cluster)
        cur_cluster = []
        cur_set = set()
        tainted = set()

    for idx, node in enumerate(graph.node):
        node_inputs = _node_all_inputs(node)
        preds_tainted = any((producer_of.get(inp) in tainted) for inp in node_inputs)
        preds_in_cur = any((producer_of.get(inp) in cur_set) for inp in node_inputs)
        if eligible[idx]:
            if preds_tainted:
                # Adding `idx` to `cur_cluster` would create a cycle through an external node.
                _flush()
            cur_cluster.append(idx)
            cur_set.add(idx)
        else:
            if preds_in_cur or preds_tainted:
                tainted.add(idx)

    _flush()
    return clusters


def _is_const_onnx_expr(
    name: str,
    producer_of: dict[str, int],
    nodes: list[onnx.NodeProto],
    init_map: dict[str, onnx.TensorProto],
    memo: dict[str, bool],
) -> bool:
    """Return True when `name` is an initializer or constant-foldable expression."""
    if not name:
        return False
    if name in init_map:
        return True
    if name in memo:
        return memo[name]
    memo[name] = False  # Cycle guard.
    idx = producer_of.get(name)
    if idx is None:
        return False
    node = nodes[idx]
    op = str(node.op_type)
    if op == "Constant":
        ok = True
    elif op == "DequantizeLinear":
        ok = bool(node.input) and all(
            (not inp) or _is_const_onnx_expr(inp, producer_of, nodes, init_map, memo)
            for inp in node.input
        )
    elif op in ("Identity", "Cast", "Reshape", "Squeeze", "Unsqueeze", "Transpose") and node.input:
        ok = _is_const_onnx_expr(node.input[0], producer_of, nodes, init_map, memo)
    else:
        ok = False
    memo[name] = bool(ok)
    return bool(ok)


def _onnx_value_shape(
    name: str,
    vi_map: dict[str, onnx.ValueInfoProto],
    init_map: dict[str, onnx.TensorProto],
) -> tuple[int, ...] | None:
    if name in init_map:
        return tuple(int(d) for d in init_map[name].dims)
    vi = vi_map.get(name)
    if vi is None or not vi.HasField("type") or not vi.type.HasField("tensor_type"):
        return None
    dims: list[int] = []
    for d in vi.type.tensor_type.shape.dim:
        if d.dim_value <= 0:
            return None
        dims.append(int(d.dim_value))
    return tuple(dims) if dims else None


def _onnx_value_elem_type(
    name: str,
    vi_map: dict[str, onnx.ValueInfoProto],
    init_map: dict[str, onnx.TensorProto],
) -> int | None:
    if name in init_map:
        return int(init_map[name].data_type)
    vi = vi_map.get(name)
    if vi is None or not vi.HasField("type") or not vi.type.HasField("tensor_type"):
        return None
    et = int(vi.type.tensor_type.elem_type)
    return et if et != onnx.TensorProto.UNDEFINED else None


def _compute_fusion_contexts(
    graph: onnx.GraphProto,
    init_map: dict[str, onnx.TensorProto],
    vi_map: dict[str, onnx.ValueInfoProto],
    producer_of: dict[str, int],
    consumers_of: dict[str, list[int]],
    graph_outputs: set[str],
    hw_config: HardwareConfig,
) -> list[capabilities.OnnxFusionContext]:
    """Build graph-local CORE_BASE fusion facts for every ONNX node in `graph`."""
    nodes = list(graph.node)
    memo_ctx: dict[int, capabilities.OnnxFusionContext] = {}
    memo_prod: dict[int, bool] = {}
    const_memo: dict[str, bool] = {}

    def _is_core_base_producer(idx: int) -> bool:
        if idx in memo_prod:
            return memo_prod[idx]
        memo_prod[idx] = False  # Cycle guard.
        node = nodes[idx]
        op = str(node.op_type)
        if op in ("Conv", "Gemm", "MatMul"):
            ok = True
        elif op == "MatMulNBits":
            ok = capabilities.has_feature(hw_config, HWFeature.LOWBIT)
        elif op == "Add":
            ctx = _context_for(idx)
            ok = bool(capabilities.core_base_can_fuse_op("Add", fusion_context=ctx))
        else:
            ok = False
        memo_prod[idx] = bool(ok)
        return bool(ok)

    def _context_for(idx: int) -> capabilities.OnnxFusionContext:
        if idx in memo_ctx:
            return memo_ctx[idx]
        memo_ctx[idx] = capabilities.OnnxFusionContext()
        node = nodes[idx]
        op = str(node.op_type)
        ctx = capabilities.OnnxFusionContext()
        if op in ("Relu", "Clip") and node.input:
            pidx = producer_of.get(node.input[0])
            if pidx is not None:
                pnode = nodes[pidx]
                p_out = node.input[0]
                p_users = consumers_of.get(p_out, [])
                p_is_go = p_out in graph_outputs
                act_outs = [o for o in node.output if o]
                act_consumers: list[int] = []
                for out_name in act_outs:
                    act_consumers.extend(consumers_of.get(out_name, []))
                trailing_ok = (
                    not any(out_name in graph_outputs for out_name in act_outs) and
                    len(act_consumers) == 1 and
                    str(nodes[act_consumers[0]].op_type) == "QuantizeLinear"
                )
                ctx = capabilities.OnnxFusionContext(
                    producer_op_name=str(pnode.op_type),
                    producer_core_base_compute=_is_core_base_producer(pidx),
                    producer_single_consumer=(len(p_users) == 1 and not p_is_go),
                    producer_is_graph_output=p_is_go,
                    trailing_qdq=trailing_ok,
                )
        elif op == "Add":
            produced_inputs = [inp for inp in node.input if inp and inp in producer_of]
            if produced_inputs:
                prod_in = produced_inputs[0]
                prod_idx = producer_of.get(prod_in)
                others = [inp for inp in node.input if inp and inp != prod_in]
                other_in = others[0] if others else ""
                if prod_idx is not None:
                    pnode = nodes[prod_idx]
                    p_users = consumers_of.get(prod_in, [])
                    p_is_go = prod_in in graph_outputs
                    other_const = (
                        _is_const_onnx_expr(other_in, producer_of, nodes, init_map, const_memo)
                        if other_in else False
                    )
                    other_affine = False
                    if other_const:
                        o_sh = _onnx_value_shape(other_in, vi_map, init_map)
                        p_sh = _onnx_value_shape(prod_in, vi_map, init_map)
                        if o_sh is not None and p_sh is not None and len(p_sh) >= 1:
                            oc = int(p_sh[-1])
                            n_el = 1
                            for d in o_sh:
                                n_el *= int(d)
                            other_affine = (
                                n_el == oc and len(o_sh) >= 1 and int(o_sh[-1]) == oc
                            )
                    ctx = capabilities.OnnxFusionContext(
                        producer_op_name=str(pnode.op_type),
                        producer_core_base_compute=_is_core_base_producer(prod_idx),
                        producer_single_consumer=(len(p_users) == 1 and not p_is_go),
                        producer_is_graph_output=p_is_go,
                        other_input_is_constant=bool(other_const),
                        other_input_channel_affine=bool(other_affine),
                    )
        memo_ctx[idx] = ctx
        return ctx

    return [_context_for(i) for i in range(len(nodes))]


def _attach_partition_diagnostics(model: onnx.ModelProto, summary: dict[str, Any]) -> None:
    """Attach deterministic partition-policy diagnostics to `model.metadata_props`."""
    payload = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    preserved = [mp for mp in model.metadata_props if mp.key != _PARTITION_METADATA_KEY]
    del model.metadata_props[:]
    model.metadata_props.extend(preserved)
    prop = model.metadata_props.add()
    prop.key = _PARTITION_METADATA_KEY
    prop.value = payload


def partition_onnx_for_litenpu(
    onnx_model: str | onnx.ModelProto,
    hw_config: HardwareConfig = HardwareConfig(),
    fallback_policy: str = "disabled",
    min_nodes: int = 1,
    device_uri: str | None = None,
    *,
    diagnostics_out: list[dict[str, Any]] | None = None,
) -> onnx.ModelProto:
    """Partition an ONNX model into `com.litenpu::LiteNPUSubgraph` CustomOp nodes + CPU EP nodes.

    Every node is classified through `compiler.capabilities.onnx_node_partition_decision` (with
    graph-local CORE_BASE fusion facts).  Policies:
      - `disabled`: only pure-HW clusters (plus boundary/layout ops) are offloaded; clusters with
        CPU-fallback layers or compile errors are recursively split so supported regions remain
        delegated rather than silently leaving the whole graph on CPU;
      - `auto_cpu`/`force_cpu`: compiler-supported nodes may be delegated with CPU fallback layers.
    Deterministic per-node diagnostics are appended to `diagnostics_out` when provided and always
    embedded in the returned model as JSON metadata prop `litenpu.partition.diagnostics`.
    """
    pol_norm = capabilities.normalize_fallback_policy(fallback_policy)

    orig = onnx.load(onnx_model) if isinstance(onnx_model, str) else deepcopy(onnx_model)
    try:
        model = onnx.shape_inference.infer_shapes(orig)
    except Exception:
        model = orig

    graph = model.graph
    num_nodes = len(graph.node)
    if num_nodes == 0:
        return model

    vi_map = _clone_value_info_map(model)
    init_map = {init.name: init for init in graph.initializer}
    graph_outputs = {out.name for out in graph.output if out.name}

    producer_of: dict[str, int] = {}
    consumers_of: dict[str, list[int]] = {}
    for idx, node in enumerate(graph.node):
        for out in node.output:
            if out:
                producer_of[out] = idx
        for inp in _node_all_inputs(node):
            consumers_of.setdefault(inp, []).append(idx)

    fusion_contexts = _compute_fusion_contexts(
        graph, init_map, vi_map, producer_of, consumers_of, graph_outputs, hw_config
    )
    decisions = [
        capabilities.onnx_node_partition_decision(
            node,
            hw_config=hw_config,
            fallback_policy=pol_norm,
            fusion_context=fusion_contexts[idx],
        )
        for idx, node in enumerate(graph.node)
    ]
    const_dq_flags = [_is_const_dq_node(node, init_map) for node in graph.node]
    eligible = [
        (not const_dq_flags[idx]) and decisions[idx].eligible
        for idx in range(num_nodes)
    ]
    node_diags: dict[int, dict[str, Any]] = {}
    for idx, node in enumerate(graph.node):
        dec = decisions[idx]
        if const_dq_flags[idx]:
            action, reason = "metadata", "const_weight_dequantize"
            constraint, detail = "", ""
        elif eligible[idx]:
            action, reason = "candidate", dec.reason_code
            constraint, detail = dec.constraint, dec.detail
        else:
            action, reason = "cpu", dec.reason_code
            constraint, detail = dec.constraint, dec.detail
        node_diags[idx] = {
            "index": idx,
            "name": node.name or f"{node.op_type}_{idx}",
            "op_type": str(node.op_type),
            "action": action,
            "eligible": bool(eligible[idx]),
            "reason_code": reason,
            "decision_reason_code": dec.reason_code,
            "constraint": constraint,
            "detail": detail,
            "hw_capable": bool(dec.hw_capable),
            "fused_core_base": bool(dec.fused_core_base),
            "required_features": None if dec.required_features is None else int(dec.required_features),
            "missing_features": int(dec.missing_features),
        }

    clusters = _find_convex_clusters(graph, eligible)
    replacements: dict[int, onnx.NodeProto] = {}
    replaced_indices: set[int] = set()
    preserved_vi_names: set[str] = set()
    sub_count = 0

    def _mark_cpu(node_indices: list[int], reason: str, detail: str = "") -> None:
        for node_idx in node_indices:
            if node_diags[node_idx]["action"] != "delegated":
                node_diags[node_idx]["action"] = "cpu"
                node_diags[node_idx]["reason_code"] = reason
                node_diags[node_idx]["detail"] = detail

    def _try_compile_cluster(cluster: list[int]) -> tuple[Any | None, str, str, list[str]]:
        has_compute = any(
            str(graph.node[i].op_type) not in _TRIVIAL_GLUE_OPS for i in cluster
        )
        if not has_compute:
            return None, "glue_only", "", []
        if len(cluster) < int(min_nodes):
            return None, "below_min_nodes", f"nodes={len(cluster)};min_nodes={int(min_nodes)}", []
        extracted = _build_subgraph_model(
            base_model=model,
            node_indices=cluster,
            vi_map=vi_map,
            init_map=init_map,
            producer_of=producer_of,
            consumers_of=consumers_of,
            graph_outputs=graph_outputs,
            subgraph_name=f"litenpu_subgraph_{sub_count}",
        )
        if extracted is None:
            return None, "no_io_boundary", "", []
        sub_model, sub_ins, sub_outs = extracted
        cluster_names = {str(graph.node[i].name) for i in cluster if graph.node[i].name}
        try:
            compiled = compile_onnx_to_package(
                sub_model,
                hw_config=hw_config,
                include_io_bindings=True,
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            offending = sorted(name for name in cluster_names if name in str(exc))
            return None, "compile_error", msg, offending
        if pol_norm == "disabled":
            cpu_layers = [
                (i, OpType(d.op_type).name, str(compiled.lowered.layer_names[i]))
                for i, d in enumerate(compiled.lowered.layer_descs)
                if not (d.flags & int(LayerFlags.HW_ACCELERATED))
                and int(d.op_type) not in _BOUNDARY_PASS_OPS
            ]
            if cpu_layers:
                detail = ",".join(f"L{i}:{name}" for i, name, _ln in cpu_layers)
                offending = sorted({
                    ln for _i, _nm, ln in cpu_layers if ln in cluster_names
                })
                return None, "disabled_cpu_fallback_layer", detail, offending
        return (sub_model, sub_ins, sub_outs, compiled), "", "", []

    def _safe_split_position(cluster: list[int]) -> int | None:
        """Return a QDQ-safe cut position within `cluster`, or None."""
        candidates: list[int] = []
        for pos in range(1, len(cluster)):
            left_idx = cluster[pos - 1]
            right_idx = cluster[pos]
            left_node = graph.node[left_idx]
            right_node = graph.node[right_idx]
            left_op = str(left_node.op_type)
            right_op = str(right_node.op_type)
            left_ok = left_op in (
                "QuantizeLinear", "DequantizeLinear", "Identity", "Dropout", "Cast",
                "Flatten", "Reshape", "Squeeze", "Unsqueeze",
            )
            if not left_ok and left_node.output:
                et = _onnx_value_elem_type(left_node.output[0], vi_map, init_map)
                left_ok = et is not None and et != onnx.TensorProto.FLOAT
            right_ok = right_op in ("QuantizeLinear", "DequantizeLinear")
            if not right_ok and right_node.input:
                et = _onnx_value_elem_type(right_node.input[0], vi_map, init_map)
                right_ok = et is not None and et != onnx.TensorProto.FLOAT
            if left_ok and right_ok:
                candidates.append(pos)
        if not candidates:
            return None
        return min(candidates, key=lambda p: abs(p - len(cluster) // 2))

    def _emit_subgraph(cluster: list[int], extracted: Any) -> None:
        nonlocal sub_count
        sub_model, sub_ins, sub_outs, compiled = extracted
        pkg_tensor_attr = helper.make_tensor(
            name="litenpu_pkg_tensor",
            data_type=onnx.TensorProto.UINT8,
            dims=[len(compiled.pkg_bytes)],
            vals=compiled.pkg_bytes,
            raw=True,
        )
        node_attrs: dict[str, object] = {
            "litenpu_pkg_blob": compiled.pkg_bytes,
            "litenpu_pkg_tensor": pkg_tensor_attr,
            "fallback_policy": pol_norm,
            "required_features": int(compiled.required_features),
            "num_layers": int(compiled.header.num_steps),
            "arena_bytes": int(compiled.header.arena_bytes),
        }
        if device_uri is not None and str(device_uri).strip():
            node_attrs["device_uri"] = str(device_uri).strip()
        custom_node = helper.make_node(
            LITENPU_CUSTOM_OP_NAME,
            inputs=sub_ins,
            outputs=sub_outs,
            name=f"LiteNPUSubgraph_{sub_count}",
            domain=LITENPU_CUSTOM_OP_DOMAIN,
            **node_attrs,
        )
        replacements[cluster[-1]] = custom_node
        replaced_indices.update(cluster)
        preserved_vi_names.update(sub_ins)
        preserved_vi_names.update(sub_outs)
        for node_idx in cluster:
            node_diags[node_idx]["action"] = "delegated"
            node_diags[node_idx]["reason_code"] = "delegated"
            node_diags[node_idx]["constraint"] = ""
            node_diags[node_idx]["detail"] = f"subgraph={sub_count}"
        sub_count += 1

    def _process_cluster(cluster: list[int]) -> None:
        if not cluster:
            return
        extracted, reason, detail, offending_names = _try_compile_cluster(cluster)
        if extracted is not None:
            _emit_subgraph(cluster, extracted)
            return
        if offending_names:
            blocked = {
                i for i in cluster
                if graph.node[i].name and str(graph.node[i].name) in offending_names
            }
            if blocked:
                for i in blocked:
                    node_diags[i]["action"] = "cpu"
                    node_diags[i]["reason_code"] = reason
                    node_diags[i]["detail"] = detail
                sub_mask = [False] * num_nodes
                for i in cluster:
                    if i not in blocked:
                        sub_mask[i] = eligible[i]
                for subcluster in _find_convex_clusters(graph, sub_mask):
                    _process_cluster(subcluster)
                return
        if len(cluster) > 1 and reason not in ("glue_only", "below_min_nodes"):
            cut = _safe_split_position(cluster)
            if cut is not None:
                _process_cluster(cluster[:cut])
                _process_cluster(cluster[cut:])
                return
        _mark_cpu(cluster, reason, detail=detail)

    for cluster in clusters:
        _process_cluster(cluster)

    diag_nodes = [node_diags[i] for i in range(num_nodes)]
    summary = {
        "policy": pol_norm,
        "custom_subgraphs": int(sub_count),
        "delegated_nodes": int(sum(1 for d in diag_nodes if d["action"] == "delegated")),
        "cpu_nodes": int(sum(1 for d in diag_nodes if d["action"] == "cpu")),
        "metadata_nodes": int(sum(1 for d in diag_nodes if d["action"] == "metadata")),
        "nodes": diag_nodes,
    }
    if diagnostics_out is not None:
        diagnostics_out.extend(deepcopy(diag_nodes))

    if sub_count == 0:
        _attach_partition_diagnostics(model, summary)
        return model

    new_nodes: list[onnx.NodeProto] = []
    for idx, node in enumerate(graph.node):
        if idx in replaced_indices:
            if idx in replacements:
                new_nodes.append(replacements[idx])
        else:
            new_nodes.append(deepcopy(node))

    # Drop dead constant DequantizeLinear nodes whose outputs were only used inside extracted clusters.
    live_consumers: set[str] = set(graph_outputs)
    for node in new_nodes:
        if not _is_const_dq_node(node, init_map):
            live_consumers.update(_node_all_inputs(node))
    new_nodes = [
        node
        for node in new_nodes
        if (not _is_const_dq_node(node, init_map))
        or any(out in live_consumers for out in node.output if out)
    ]
    new_nodes = _toposort_onnx_nodes(new_nodes)

    # Keep only initializers still referenced by remaining CPU/CustomOp nodes or graph outputs.
    used_names: set[str] = set(graph_outputs)
    for node in new_nodes:
        used_names.update(_node_all_inputs(node))
        for out in node.output:
            if out:
                used_names.add(out)
    kept_inits = [
        deepcopy(init) for init in graph.initializer if init.name in used_names
    ]

    graph_io_names = {i.name for i in graph.input if i.name} | graph_outputs
    new_value_info: list[onnx.ValueInfoProto] = []
    seen_vi: set[str] = set()
    for vi in graph.value_info:
        if vi.name and vi.name not in seen_vi and vi.name not in graph_io_names:
            if vi.name in used_names or vi.name in preserved_vi_names:
                new_value_info.append(deepcopy(vi))
                seen_vi.add(vi.name)
    for name in preserved_vi_names:
        if name and name not in seen_vi and name not in graph_io_names:
            vi = vi_map.get(name)
            if vi is not None:
                new_value_info.append(deepcopy(vi))
                seen_vi.add(name)

    new_graph = helper.make_graph(
        nodes=new_nodes,
        name=graph.name or "litenpu_partitioned",
        inputs=[deepcopy(i) for i in graph.input],
        outputs=[deepcopy(o) for o in graph.output],
        initializer=kept_inits,
        value_info=new_value_info,
    )
    opsets = [deepcopy(op) for op in model.opset_import]
    if not any(op.domain == LITENPU_CUSTOM_OP_DOMAIN for op in opsets):
        opsets.append(helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1))

    out_model = helper.make_model(new_graph, opset_imports=opsets)
    out_model.ir_version = model.ir_version
    _attach_partition_diagnostics(out_model, summary)
    return out_model
