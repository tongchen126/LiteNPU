#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX Runtime Execution-Provider / CustomOp graph partitioner for LiteNPU."""

from copy import deepcopy
import heapq

import onnx
from onnx import helper

from litenpu.common import HardwareConfig, LayerFlags, OpType
from litenpu.compiler.packer import compile_onnx_to_package
try:
    from litenpu.adapters.executorch.aot_partitioner import can_partition_onnx_node
except ImportError:
    from adapters.executorch.aot_partitioner import can_partition_onnx_node

LITENPU_CUSTOM_OP_DOMAIN = "com.litenpu"
LITENPU_CUSTOM_OP_NAME   = "LiteNPUSubgraph"

_TRIVIAL_GLUE_OPS = frozenset({
    "Identity",
    "Dropout",
    "Cast",
    "Flatten",
    "Reshape",
    "Squeeze",
    "Unsqueeze",
    "QuantizeLinear",
    "DequantizeLinear",
})

_BOUNDARY_PASS_OPS = frozenset({
    int(OpType.NOP),
    int(OpType.FLATTEN_RESHAPE),
    int(OpType.QUANTIZE_INPUT),
    int(OpType.DEQUANTIZE_OUTPUT),
})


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


def partition_onnx_for_litenpu(
    onnx_model: str | onnx.ModelProto,
    hw_config: HardwareConfig = HardwareConfig(),
    fallback_policy: str = "disabled",
    min_nodes: int = 1,
    device_uri: str | None = None,
) -> onnx.ModelProto:
    """Partition an ONNX model into `com.litenpu::LiteNPUSubgraph` CustomOp nodes + CPU EP nodes."""
    pol_norm = str(fallback_policy).strip().lower()
    if pol_norm == "auto":
        pol_norm = "auto_cpu"
    if pol_norm not in ("disabled", "auto_cpu", "force_cpu"):
        raise ValueError(
            f"Unsupported fallback_policy={fallback_policy!r}; "
            "expected 'disabled', 'auto_cpu', or 'force_cpu'."
        )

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

    eligible = [
        (not _is_const_dq_node(node, init_map))
        and can_partition_onnx_node(node, hw_config=hw_config, fallback_policy=pol_norm)
        for node in graph.node
    ]

    clusters = _find_convex_clusters(graph, eligible)
    replacements: dict[int, onnx.NodeProto] = {}
    replaced_indices: set[int] = set()
    preserved_vi_names: set[str] = set()
    sub_count = 0

    for cluster in clusters:
        has_compute = any(
            graph.node[i].op_type not in _TRIVIAL_GLUE_OPS for i in cluster
        )
        if not has_compute or len(cluster) < int(min_nodes):
            continue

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
            continue

        sub_model, sub_ins, sub_outs = extracted
        try:
            compiled = compile_onnx_to_package(
                sub_model,
                hw_config=hw_config,
                include_io_bindings=True,
            )
        except Exception:
            continue

        if pol_norm == "disabled":
            has_cpu_layer = any(
                not (d.flags & int(LayerFlags.HW_ACCELERATED))
                and int(d.op_type) not in _BOUNDARY_PASS_OPS
                for d in compiled.lowered.layer_descs
            )
            if has_cpu_layer:
                continue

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
            "required_features": int(compiled.header.required_features),
            "num_layers": int(compiled.header.num_layers),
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
        sub_count += 1

    if sub_count == 0:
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
    return out_model
