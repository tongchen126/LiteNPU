#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX Runtime Execution-Provider / CustomOp graph partitioner for LiteNPU."""

from copy import deepcopy
import heapq
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

from litenpu.adapters.parallel_policy import (
    OUT_MAP_SLICE_AXIS,
    OUT_MAP_WHOLE,
    PARALLEL_MODE_DAG_BRANCH,
    PARALLEL_MODE_NONE,
    PARALLEL_MODE_ROW_STRIP,
    PARALLEL_MODE_TENSOR_SHARD,
    ResolvedParallelProfile,
    ShardOutputBinding,
    compute_balanced_channel_slices,
    encode_sharded_subgraph_attrs,
    resolve_parallel_profile,
)
from litenpu.common import HardwareConfig, HWFeature, LayerFlags, OpType
from litenpu.compiler import capabilities
from litenpu.compiler.packer import compile_onnx_to_package

try:
    from litenpu.adapters import (
        LITENPU_CUSTOM_OP_DOMAIN,
        LITENPU_CUSTOM_OP_NAME,
    )
    from litenpu.adapters.onnxruntime import ep_context as _ep_context
except ImportError:
    from adapters import (
        LITENPU_CUSTOM_OP_DOMAIN,
        LITENPU_CUSTOM_OP_NAME,
    )
    from adapters.onnxruntime import ep_context as _ep_context

# Compatibility aliases derived from the single-source `compiler.capabilities` tables.
_TRIVIAL_GLUE_OPS = capabilities.ONNX_BOUNDARY_OPS
_BOUNDARY_PASS_OPS = capabilities.BOUNDARY_PASS_LAYER_OPS
_PARTITION_METADATA_KEY = "litenpu.partition.diagnostics"


def _is_const_dq_node(node: onnx.NodeProto, init_map: dict[str, onnx.TensorProto]) -> bool:
    """Return True if `node` is a constant-weight/constant DequantizeLinear fed solely by initializers."""
    return node.op_type == "DequantizeLinear" and all(
        (not x) or (x in init_map) for x in node.input
    )


def _compute_static_foldable_nodes(
    graph: onnx.GraphProto,
    init_map: dict[str, onnx.TensorProto],
    vi_map: dict[str, onnx.ValueInfoProto],
    graph_outputs: set[str],
) -> set[int]:
    """Return indices of nodes foldable at compile time by the compiler frontend.

    Covers `Constant`, constant `DequantizeLinear`, static-shape `Shape`, and pure
    shape/constant-expression chains (`Gather`/`Unsqueeze`/`Squeeze`/`Concat`/`Slice`/
    `Cast`/`ConstantOfShape`/`Add`/`Sub`/`Mul`/`Div`/`Identity`/`Reshape`/`Transpose`)
    whose non-empty inputs are all initializers or earlier foldable outputs.
    """
    foldable_tensors: set[str] = set(init_map.keys())
    foldable_nodes: set[int] = set()
    for idx, node in enumerate(graph.node):
        outs = [o for o in node.output if o]
        if not outs or any(o in graph_outputs for o in outs):
            continue
        op = str(node.op_type)
        is_foldable = False
        if op == "Constant":
            is_foldable = True
        elif op == "DequantizeLinear":
            is_foldable = bool(node.input) and all(
                (not inp) or (inp in foldable_tensors) for inp in node.input
            )
        elif op == "Shape":
            is_foldable = (
                bool(node.input)
                and bool(node.input[0])
                and (_onnx_value_shape(node.input[0], vi_map, init_map) is not None)
            )
        elif op in (
            "Gather",
            "Unsqueeze",
            "Squeeze",
            "Concat",
            "Slice",
            "Cast",
            "ConstantOfShape",
            "Add",
            "Sub",
            "Mul",
            "Div",
            "Identity",
            "Reshape",
            "Transpose",
        ):
            is_foldable = bool(node.input) and all(
                (not inp) or (inp in foldable_tensors) for inp in node.input
            )
        if is_foldable:
            foldable_nodes.add(idx)
            foldable_tensors.update(outs)
    return foldable_nodes


def _materialize_static_shape_node(
    node: onnx.NodeProto,
    vi_map: dict[str, onnx.ValueInfoProto],
    init_map: dict[str, onnx.TensorProto],
) -> onnx.NodeProto:
    """Convert a static-shape `Shape` node into a self-contained `Constant` node."""
    dims = _onnx_value_shape(node.input[0], vi_map, init_map)
    assert dims is not None
    start = 0
    end: int | None = None
    for a in node.attribute:
        if a.name == "start":
            start = int(a.i)
        elif a.name == "end":
            end = int(a.i)
    sliced = dims[start:] if end is None else dims[start:end]
    val_tensor = numpy_helper.from_array(np.asarray(sliced, dtype=np.int64))
    return helper.make_node(
        "Constant",
        inputs=[],
        outputs=list(node.output),
        name=node.name or f"{node.output[0]}_const_shape",
        value=val_tensor,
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
    static_foldable_nodes: set[int] | None = None,
) -> tuple[onnx.ModelProto, list[str], list[str]] | None:
    """Extract a standalone `onnx.ModelProto` for `node_indices` with resolved IO & initializers."""
    nodes = [deepcopy(base_model.graph.node[i]) for i in node_indices]
    idx_set = set(node_indices)
    foldable_set = static_foldable_nodes or set()

    # Pull in constant-only DequantizeLinear and static-foldable Constant/Shape chains
    # feeding this cluster (transitively in topological order).
    extra_by_idx: dict[int, onnx.NodeProto] = {}
    worklist: list[onnx.NodeProto] = list(nodes)
    while worklist:
        cur_node = worklist.pop()
        for inp in _node_all_inputs(cur_node):
            p_idx = producer_of.get(inp)
            if p_idx is None or p_idx in idx_set or p_idx in extra_by_idx:
                continue
            p_node = base_model.graph.node[p_idx]
            if _is_const_dq_node(p_node, init_map):
                cp = deepcopy(p_node)
                extra_by_idx[p_idx] = cp
                worklist.append(cp)
            elif p_idx in foldable_set:
                if str(p_node.op_type) == "Shape":
                    # Replace static Shape(x) with a self-contained Constant so `x` is not
                    # pulled in as an extra runtime dependency or cycle edge.
                    extra_by_idx[p_idx] = _materialize_static_shape_node(p_node, vi_map, init_map)
                else:
                    cp = deepcopy(p_node)
                    extra_by_idx[p_idx] = cp
                    worklist.append(cp)

    extra_const_nodes = [extra_by_idx[k] for k in sorted(extra_by_idx)]
    # Identify pulled foldable nodes whose outputs are consumed solely within this cluster
    # (directly or via other cluster-private foldable nodes), so a `Shape(y)` consumed only
    # by an internal `Reshape` does not force `y` to be exported as an extra subgraph output.
    private_foldable: set[int] = set(extra_by_idx.keys()) & foldable_set
    if private_foldable:
        pruned_changed = True
        while pruned_changed:
            pruned_changed = False
            for f_idx in list(private_foldable):
                f_node = base_model.graph.node[f_idx]
                for out in f_node.output:
                    if not out:
                        continue
                    if out in graph_outputs or any(
                        c not in idx_set and c not in private_foldable
                        for c in consumers_of.get(out, ())
                    ):
                        private_foldable.discard(f_idx)
                        pruned_changed = True
                        break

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
            is_ext_consumed = any(
                c not in idx_set and c not in private_foldable
                for c in consumers_of.get(out, ())
            )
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
    static_foldable_nodes: set[int] | None = None,
) -> list[list[int]]:
    """Group contiguous topological eligible nodes into cycle-free convex clusters."""
    producer_of: dict[str, int] = {}
    for idx, node in enumerate(graph.node):
        for out in node.output:
            if out:
                producer_of[out] = idx
    foldable_set = static_foldable_nodes or set()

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
        elif idx not in foldable_set:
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


def _get_int_attr(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    return int(default)


def _estimate_node_macs(
    node: onnx.NodeProto,
    vi_map: dict[str, onnx.ValueInfoProto],
    init_map: dict[str, onnx.TensorProto],
) -> int:
    op = str(node.op_type)
    if op == "Conv" and len(node.input) >= 2 and node.output:
        w_shp = _onnx_value_shape(node.input[1], vi_map, init_map)
        y_shp = _onnx_value_shape(node.output[0], vi_map, init_map)
        if w_shp and len(w_shp) == 4 and y_shp and len(y_shp) == 4:
            # y_shp = [N, C_out, H_out, W_out], w_shp = [C_out, C_in/g, kH, kW]
            return int(y_shp[0] * y_shp[1] * y_shp[2] * y_shp[3] * w_shp[1] * w_shp[2] * w_shp[3])
    elif op in ("Gemm", "MatMul") and len(node.input) >= 2 and node.output:
        x_shp = _onnx_value_shape(node.input[0], vi_map, init_map)
        y_shp = _onnx_value_shape(node.output[0], vi_map, init_map)
        if x_shp and len(x_shp) >= 2 and y_shp and len(y_shp) >= 2:
            m_rows = 1
            for d in x_shp[:-1]:
                m_rows *= int(d)
            return int(m_rows * int(x_shp[-1]) * int(y_shp[-1]))
    elif op == "MatMulNBits" and node.input:
        x_shp = _onnx_value_shape(node.input[0], vi_map, init_map)
        k_dim = _get_int_attr(node, "K", 0)
        n_dim = _get_int_attr(node, "N", 0)
        if x_shp and len(x_shp) >= 2 and k_dim > 0 and n_dim > 0:
            m_rows = 1
            for d in x_shp[:-1]:
                m_rows *= int(d)
            return int(m_rows * k_dim * n_dim)
    return 0


def _trace_const_init_and_qdq(
    tensor_name: str,
    nodes: list[onnx.NodeProto],
    init_map: dict[str, onnx.TensorProto],
) -> tuple[str | None, onnx.NodeProto | None]:
    """Return `(init_name, dq_node_or_None)` for a direct or DequantizeLinear-wrapped initializer."""
    if tensor_name in init_map:
        return tensor_name, None
    for nd in nodes:
        if nd.op_type == "DequantizeLinear" and nd.output and nd.output[0] == tensor_name:
            if nd.input and nd.input[0] in init_map:
                return str(nd.input[0]), nd
    return None, None


def _slice_initializer_proto(
    tp: onnx.TensorProto,
    axis: int,
    c0: int,
    c1: int,
) -> onnx.TensorProto:
    arr = np.asarray(numpy_helper.to_array(tp))
    ax = axis if axis >= 0 else (arr.ndim + axis)
    sl = [slice(None)] * arr.ndim
    sl[ax] = slice(int(c0), int(c1))
    sliced = np.ascontiguousarray(arr[tuple(sl)])
    return numpy_helper.from_array(sliced, name=tp.name)


def _try_build_tensor_shard_submodels(
    sub_model: onnx.ModelProto,
    prof: ResolvedParallelProfile,
    hw_config: HardwareConfig,
) -> tuple[list[onnx.ModelProto], list[ShardOutputBinding]] | None:
    """Split a single-layer wide Conv/Gemm/MatMul sub-model into `<= max_shards` output slices."""
    if not prof.tensor_shard_enabled or prof.tensor_shard_max_shards < 2:
        return None
    try:
        sub_model = onnx.shape_inference.infer_shapes(sub_model)
    except Exception:
        pass
    g = sub_model.graph
    if len(g.output) != 1:
        return None

    init_map = {t.name: t for t in g.initializer}
    vi_map = _clone_value_info_map(sub_model)
    nodes = list(g.node)

    compute_indices = [
        idx for idx, nd in enumerate(nodes)
        if str(nd.op_type) not in ("QuantizeLinear", "DequantizeLinear", "Relu", "Clip", "Sigmoid", "Identity")
    ]
    if len(compute_indices) != 1:
        return None
    c_idx = compute_indices[0]
    comp = nodes[c_idx]
    op = str(comp.op_type)
    if op not in prof.tensor_shard_allowed_ops:
        return None

    # Ensure only optional fused Relu/Clip + output Q/DQ (+ Identity rename) follow the compute node.
    for post_nd in nodes[c_idx + 1 :]:
        if str(post_nd.op_type) not in ("Relu", "Clip", "QuantizeLinear", "DequantizeLinear", "Identity"):
            return None

    w_init_name, w_dq = _trace_const_init_and_qdq(comp.input[1], nodes, init_map) if len(comp.input) >= 2 else (None, None)
    if w_init_name is None:
        return None
    w_dims = list(init_map[w_init_name].dims)

    b_init_name: str | None = None
    b_dq: onnx.NodeProto | None = None
    if op in ("Conv", "Gemm") and len(comp.input) >= 3 and comp.input[2]:
        b_init_name, b_dq = _trace_const_init_and_qdq(comp.input[2], nodes, init_map)
        if b_init_name is None:
            return None

    if op == "Conv":
        if _get_int_attr(comp, "group", 1) != 1 or len(w_dims) != 4:
            return None
        w_axis = 0
        out_axis = 1
        c_out = int(w_dims[0])
    elif op == "Gemm":
        if _get_int_attr(comp, "transA", 0) != 0 or len(w_dims) != 2:
            return None
        trans_b = _get_int_attr(comp, "transB", 0) != 0
        w_axis = 0 if trans_b else 1
        out_axis = -1
        c_out = int(w_dims[0] if trans_b else w_dims[1])
    elif op == "MatMul":
        if len(w_dims) != 2:
            return None
        w_axis = 1
        out_axis = -1
        c_out = int(w_dims[1])
    else:
        return None

    macs = _estimate_node_macs(comp, vi_map, init_map)
    if c_out < prof.tensor_shard_min_out_channels or macs < prof.tensor_shard_min_macs:
        return None

    slices = compute_balanced_channel_slices(c_out, prof.tensor_shard_max_shards, int(hw_config.tile_n))
    if len(slices) < 2:
        return None

    out_vi = g.output[0]
    if not out_vi.type.HasField("tensor_type") or not out_vi.type.tensor_type.shape.dim:
        return None
    out_ndim = len(out_vi.type.tensor_type.shape.dim)
    res_out_axis = out_axis if out_axis >= 0 else (out_ndim + out_axis)
    if res_out_axis < 0 or res_out_axis >= out_ndim:
        return None
    if int(out_vi.type.tensor_type.shape.dim[res_out_axis].dim_value) != c_out:
        return None

    # Collect per-channel quant initializers (1D length == c_out) attached to w_dq / b_dq / post Q/DQ.
    per_ch_1d_inits: set[str] = set()
    for qnd in [w_dq, b_dq] + [nd for nd in nodes[c_idx + 1 :] if nd.op_type in ("QuantizeLinear", "DequantizeLinear")]:
        if qnd is None:
            continue
        for q_inp in qnd.input[1:]:
            if q_inp in init_map:
                qd = list(init_map[q_inp].dims)
                if len(qd) == 1 and int(qd[0]) == c_out:
                    per_ch_1d_inits.add(q_inp)

    shard_models: list[onnx.ModelProto] = []
    shard_bindings: list[ShardOutputBinding] = []
    for s_idx, (c0, c1) in enumerate(slices):
        sm = deepcopy(sub_model)
        sm.graph.name = f"{g.name}_shard_{s_idx}"
        new_inits: list[onnx.TensorProto] = []
        for init in sm.graph.initializer:
            if init.name == w_init_name:
                new_inits.append(_slice_initializer_proto(init, w_axis, c0, c1))
            elif b_init_name is not None and init.name == b_init_name:
                b_dims = list(init.dims)
                if len(b_dims) >= 1 and int(b_dims[-1]) == c_out:
                    new_inits.append(_slice_initializer_proto(init, -1, c0, c1))
                else:
                    new_inits.append(init)
            elif init.name in per_ch_1d_inits:
                new_inits.append(_slice_initializer_proto(init, 0, c0, c1))
            else:
                new_inits.append(init)
        sm.graph.ClearField("initializer")
        sm.graph.initializer.extend(new_inits)
        sm.graph.output[0].type.tensor_type.shape.dim[res_out_axis].dim_value = int(c1 - c0)
        sm.graph.ClearField("value_info")
        try:
            sm = onnx.shape_inference.infer_shapes(sm)
        except Exception:
            pass
        shard_models.append(sm)
        shard_bindings.append(
            ShardOutputBinding(
                node_out_idx=0,
                map_mode=OUT_MAP_SLICE_AXIS,
                axis=out_axis,
                slice_offset=int(c0),
                slice_extent=int(c1 - c0),
            )
        )
    return shard_models, shard_bindings


def _try_build_row_strip_submodels(
    sub_model: onnx.ModelProto,
    prof: ResolvedParallelProfile,
) -> tuple[onnx.ModelProto, onnx.ModelProto] | None:
    """Build `(M=1, M=strip_rows)` sibling sub-models for row-independent 2D/3D encoder clusters."""
    if not prof.row_strip_enabled or not prof.row_strip_batch_across_cores:
        return None
    strip_m = int(prof.row_strip_rows)
    if strip_m < 2:
        return None
    g = sub_model.graph
    if not g.input or not g.output:
        return None

    # Allow strictly row-independent linear + pointwise/norm ops (no spatial/cross-row ops).
    for nd in g.node:
        if str(nd.op_type) in ("Conv", "MaxPool", "AveragePool", "GlobalAveragePool", "Resize", "Softmax", "Transpose", "Reshape", "Flatten"):
            return None

    first_dims = [int(d.dim_value) for d in g.input[0].type.tensor_type.shape.dim]
    if len(first_dims) not in (2, 3) or any(d <= 0 for d in first_dims):
        return None
    lead_rows = first_dims[0] if len(first_dims) == 2 else (first_dims[0] * first_dims[1])
    if lead_rows < 2 * strip_m:
        return None
    for vi in list(g.input) + list(g.output):
        dims = [int(d.dim_value) for d in vi.type.tensor_type.shape.dim]
        if len(dims) != len(first_dims) or dims[:-1] != first_dims[:-1] or dims[-1] <= 0:
            return None

    def _clone_for_rows(rows: int, tag: str) -> onnx.ModelProto:
        m_c = deepcopy(sub_model)
        m_c.graph.name = f"{g.name}_{tag}"
        for vi in list(m_c.graph.input) + list(m_c.graph.output):
            d_list = vi.type.tensor_type.shape.dim
            if len(d_list) == 2:
                d_list[0].dim_value = int(rows)
            else:
                d_list[0].dim_value = 1
                d_list[1].dim_value = int(rows)
        m_c.graph.ClearField("value_info")
        try:
            m_c = onnx.shape_inference.infer_shapes(m_c)
        except Exception:
            pass
        return m_c

    return _clone_for_rows(1, "m1"), _clone_for_rows(strip_m, f"m{strip_m}")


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
    onnx_model: str | Path | onnx.ModelProto,
    hw_config: HardwareConfig = HardwareConfig(),
    fallback_policy: str = "disabled",
    min_nodes: int = 1,
    device_uri: str | None = None,
    *,
    diagnostics_out: list[dict[str, Any]] | None = None,
    parallel_profile: str | None = None,
    num_cores: int | None = None,
    hw_dir: Path | str | None = None,
    policy_path: Path | str | None = None,
    output_format: str = "custom_op",
    ep_embed_mode: int = 1,
    ep_sidecar_dir: Path | str | None = None,
    ep_sidecar_subdir: str = "epctx",
    ep_onnx_model_filename: str = "",
    ep_sdk_version: str | None = None,
    ep_notes: str = "",
    ep_hw_config_id: int = 0,
    ep_max_size: int | None = None,
) -> onnx.ModelProto:
    """Partition an ONNX model into `com.litenpu::LiteNPUSubgraph` (default) or `com.microsoft::EPContext` nodes.

    Every node is classified through `compiler.capabilities.onnx_node_partition_decision` (with
    graph-local CORE_BASE fusion facts).  Policies:
      - `disabled`: only pure-HW clusters (plus boundary/layout ops) are offloaded; clusters with
        CPU-fallback layers or compile errors are recursively split so supported regions remain
        delegated rather than silently leaving the whole graph on CPU;
      - `auto_cpu`/`force_cpu`: compiler-supported nodes may be delegated with CPU fallback layers.
    When `output_format="epcontext"`, delegated subgraphs are serialized via the single canonical
    `adapters/onnxruntime/ep_context.py` serializer using standard `com.microsoft::EPContext`
    attributes only (never `ep_cache_context_content`).
    Deterministic per-node diagnostics are appended to `diagnostics_out` when provided and always
    embedded in the returned model as JSON metadata prop `litenpu.partition.diagnostics`.
    """
    pol_norm = capabilities.normalize_fallback_policy(fallback_policy)
    out_fmt = _ep_context.normalize_output_format(output_format)
    embed_mode_norm = _ep_context.validate_embed_mode(ep_embed_mode)
    if out_fmt == "epcontext" and embed_mode_norm == 0 and ep_sidecar_dir is None:
        raise _ep_context.EpContextError(
            _ep_context.epc.EPC_ERR_INVALID_PATH,
            "output_format='epcontext' with ep_embed_mode=0 requires ep_sidecar_dir.",
        )

    orig = onnx.load(str(onnx_model)) if isinstance(onnx_model, (str, Path)) else deepcopy(onnx_model)
    try:
        model = onnx.shape_inference.infer_shapes(orig)
    except Exception:
        model = orig

    graph = model.graph
    num_nodes = len(graph.node)
    if num_nodes == 0:
        return model

    par_profile = resolve_parallel_profile(
        parallel_profile,
        model=model,
        hw_config=hw_config,
        num_cores=num_cores,
        hw_dir=hw_dir,
        policy_path=policy_path,
    )
    eff_cores = par_profile.num_cores
    subgraph_par_diags: list[dict[str, Any]] = []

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
    static_foldable_nodes = _compute_static_foldable_nodes(
        graph, init_map, vi_map, graph_outputs
    )
    eligible = [
        (not const_dq_flags[idx])
        and (idx not in static_foldable_nodes)
        and decisions[idx].eligible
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

    clusters = _find_convex_clusters(
        graph, eligible, static_foldable_nodes=static_foldable_nodes
    )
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
            static_foldable_nodes=static_foldable_nodes,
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

    def _compile_checked_submodel(sm: onnx.ModelProto) -> Any | None:
        try:
            comp = compile_onnx_to_package(sm, hw_config=hw_config, include_io_bindings=True)
        except Exception:
            return None
        if pol_norm == "disabled":
            cpu_layers = [
                i for i, d in enumerate(comp.lowered.layer_descs)
                if not (d.flags & int(LayerFlags.HW_ACCELERATED))
                and int(d.op_type) not in _BOUNDARY_PASS_OPS
            ]
            if cpu_layers:
                return None
        return comp

    def _try_split_dag_branches(
        cluster: list[int],
        sub_ins: list[str],
        sub_outs: list[str],
    ) -> tuple[list[Any], list[list[int]], list[list[ShardOutputBinding]]] | None:
        if not par_profile.dag_branch_enabled or len(sub_outs) < 2:
            return None
        sub_in_set = set(sub_ins)
        cluster_set = set(cluster)
        # Identify pure entry Q/DQ boundary nodes fed directly by sub_ins (may be cloned per branch).
        entry_qdq: set[int] = set()
        changed = True
        while changed:
            changed = False
            for idx in cluster:
                if idx in entry_qdq:
                    continue
                nd = graph.node[idx]
                if str(nd.op_type) in ("QuantizeLinear", "DequantizeLinear") and nd.input:
                    src = nd.input[0]
                    src_prod = producer_of.get(src)
                    if src in sub_in_set or (src_prod is not None and src_prod in entry_qdq):
                        entry_qdq.add(idx)
                        changed = True

        body = [idx for idx in cluster if idx not in entry_qdq]
        if len(body) < 2:
            return None
        body_set = set(body)
        adj: dict[int, set[int]] = {idx: set() for idx in body}
        for idx in body:
            for inp in _node_all_inputs(graph.node[idx]):
                p = producer_of.get(inp)
                if p is not None and p in body_set and p != idx:
                    adj[idx].add(p)
                    adj[p].add(idx)

        visited: set[int] = set()
        comps: list[list[int]] = []
        for idx in body:
            if idx in visited:
                continue
            stack = [idx]
            visited.add(idx)
            comp_nodes: list[int] = []
            while stack:
                u = stack.pop()
                comp_nodes.append(u)
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        stack.append(v)
            comp_nodes.sort()
            comps.append(comp_nodes)

        if len(comps) < 2:
            return None

        comp_macs = [
            sum(_estimate_node_macs(graph.node[i], vi_map, init_map) for i in c_nodes)
            for c_nodes in comps
        ]
        order = sorted(range(len(comps)), key=lambda k: comp_macs[k], reverse=True)
        n_buckets = min(len(comps), par_profile.dag_branch_max_branches)
        buckets: list[list[int]] = [[] for _ in range(n_buckets)]
        bucket_macs: list[int] = [0] * n_buckets
        for ci in order:
            bi = min(range(n_buckets), key=lambda k: bucket_macs[k])
            buckets[bi].extend(comps[ci])
            bucket_macs[bi] += comp_macs[ci]

        heavy_buckets = sum(1 for m in bucket_macs if m >= par_profile.dag_branch_min_macs)
        if heavy_buckets < 2:
            return None

        in_idx_map = {name: i for i, name in enumerate(sub_ins)}
        out_idx_map = {name: i for i, name in enumerate(sub_outs)}
        compiled_shards: list[Any] = []
        shard_in_indices: list[list[int]] = []
        shard_out_bindings: list[list[ShardOutputBinding]] = []
        covered_outs: set[str] = set()

        for b_i, b_body in enumerate(buckets):
            # Pull in any entry Q/DQ nodes needed by this bucket's inputs.
            b_nodes_set = set(b_body)
            pull_changed = True
            while pull_changed:
                pull_changed = False
                for idx in list(b_nodes_set):
                    for inp in _node_all_inputs(graph.node[idx]):
                        p = producer_of.get(inp)
                        if p is not None and p in entry_qdq and p not in b_nodes_set:
                            b_nodes_set.add(p)
                            pull_changed = True
            b_indices = sorted(b_nodes_set)
            other_branch_nodes = cluster_set - b_nodes_set
            cloned_qdq_outs = {
                out
                for idx in (b_nodes_set & entry_qdq)
                for out in graph.node[idx].output
                if out
            }
            if cloned_qdq_outs:
                branch_consumers_of = dict(consumers_of)
                for qout in cloned_qdq_outs:
                    branch_consumers_of[qout] = [
                        c for c in consumers_of.get(qout, ()) if c not in other_branch_nodes
                    ]
            else:
                branch_consumers_of = consumers_of
            ext_b = _build_subgraph_model(
                base_model=model,
                node_indices=b_indices,
                vi_map=vi_map,
                init_map=init_map,
                producer_of=producer_of,
                consumers_of=branch_consumers_of,
                graph_outputs=graph_outputs,
                subgraph_name=f"litenpu_subgraph_{sub_count}_branch_{b_i}",
                static_foldable_nodes=static_foldable_nodes,
            )
            if ext_b is None:
                return None
            sm_b, b_ins, b_outs = ext_b
            if any(nm not in in_idx_map for nm in b_ins) or any(nm not in out_idx_map for nm in b_outs):
                return None
            if any(nm in covered_outs for nm in b_outs):
                return None
            comp_b = _compile_checked_submodel(sm_b)
            if comp_b is None:
                return None
            covered_outs.update(b_outs)
            compiled_shards.append(comp_b)
            shard_in_indices.append([in_idx_map[nm] for nm in b_ins])
            shard_out_bindings.append([ShardOutputBinding(out_idx_map[nm], OUT_MAP_WHOLE) for nm in b_outs])

        if covered_outs != set(sub_outs):
            return None
        return compiled_shards, shard_in_indices, shard_out_bindings

    def _emit_subgraph(cluster: list[int], extracted: Any) -> None:
        nonlocal sub_count
        sub_model, sub_ins, sub_outs, compiled = extracted
        node_attrs: dict[str, object] = {
            "fallback_policy": pol_norm,
            "batch_split_enable": 1 if par_profile.batch_split_enabled else 0,
            "batch_split_max_chunk": int(par_profile.batch_split_max_chunk),
            "strip_batch_enable": 1 if (par_profile.row_strip_enabled and par_profile.row_strip_batch_across_cores) else 0,
        }
        if device_uri is not None and str(device_uri).strip():
            node_attrs["device_uri"] = str(device_uri).strip()

        emitted_mode = PARALLEL_MODE_NONE
        emitted_shards = 1

        # 1. Try DAG_BRANCH parallel split across cores for independent multi-output branches.
        dag_res = _try_split_dag_branches(cluster, sub_ins, sub_outs)
        if dag_res is not None:
            comp_shards, s_in_idx, s_out_bind = dag_res
            emitted_mode = PARALLEL_MODE_DAG_BRANCH
            emitted_shards = len(comp_shards)
            node_attrs.update(
                encode_sharded_subgraph_attrs(
                    PARALLEL_MODE_DAG_BRANCH,
                    s_in_idx,
                    s_out_bind,
                    batch_split_enable=par_profile.batch_split_enabled,
                    batch_split_max_chunk=par_profile.batch_split_max_chunk,
                    strip_batch_enable=par_profile.row_strip_enabled and par_profile.row_strip_batch_across_cores,
                )
            )
            req_feats = 0
            total_steps = 0
            max_arena = 0
            for s_i, sc in enumerate(comp_shards):
                node_attrs[f"shard_{s_i}_pkg_tensor"] = helper.make_tensor(
                    name=f"shard_{s_i}_pkg_tensor",
                    data_type=onnx.TensorProto.UINT8,
                    dims=[len(sc.pkg_bytes)],
                    vals=sc.pkg_bytes,
                    raw=True,
                )
                req_feats |= int(sc.required_features)
                total_steps += int(sc.header.num_steps)
                max_arena = max(max_arena, int(sc.header.arena_bytes))
            node_attrs["required_features"] = req_feats
            node_attrs["num_layers"] = total_steps
            node_attrs["arena_bytes"] = max_arena
        else:
            # 2. Try ROW_STRIP ({M=1, M=strip_m} batched across cores) before TENSOR_SHARD
            # when a 2D/3D encoder cluster has >= 2*strip_m rows (zero-copy, 1x VRAM).
            rs_pair = _try_build_row_strip_submodels(sub_model, par_profile)
            rs_compiled: tuple[Any, Any] | None = None
            if rs_pair is not None:
                c_m1 = _compile_checked_submodel(rs_pair[0])
                c_ms = _compile_checked_submodel(rs_pair[1])
                if c_m1 is not None and c_ms is not None:
                    rs_compiled = (c_m1, c_ms)
            if rs_compiled is not None:
                c_m1, c_ms = rs_compiled
                node_attrs["litenpu_pkg_blob"] = c_m1.pkg_bytes
                node_attrs["litenpu_pkg_tensor"] = helper.make_tensor(
                    name="litenpu_pkg_tensor",
                    data_type=onnx.TensorProto.UINT8,
                    dims=[len(c_m1.pkg_bytes)],
                    vals=c_m1.pkg_bytes,
                    raw=True,
                )
                node_attrs["litenpu_pkg_prefill_tensor"] = helper.make_tensor(
                    name="litenpu_pkg_prefill_tensor",
                    data_type=onnx.TensorProto.UINT8,
                    dims=[len(c_ms.pkg_bytes)],
                    vals=c_ms.pkg_bytes,
                    raw=True,
                )
                node_attrs["required_features"] = int(c_m1.required_features)
                node_attrs["num_layers"] = int(c_m1.header.num_steps)
                node_attrs["arena_bytes"] = int(c_ms.header.arena_bytes)
                emitted_mode = PARALLEL_MODE_ROW_STRIP
            else:
                # 3. Try TENSOR_SHARD output-channel split for single-layer wide Conv/Gemm/MatMul.
                ts_plan = _try_build_tensor_shard_submodels(sub_model, par_profile, hw_config)
                ts_compiled: list[Any] | None = None
                if ts_plan is not None:
                    ts_models, ts_bindings = ts_plan
                    cand_c = [_compile_checked_submodel(sm_s) for sm_s in ts_models]
                    if all(c is not None for c in cand_c):
                        ts_compiled = cand_c
                if ts_compiled is not None and ts_plan is not None:
                    _, ts_bindings = ts_plan
                    emitted_mode = PARALLEL_MODE_TENSOR_SHARD
                    emitted_shards = len(ts_compiled)
                    all_in_idx = list(range(len(sub_ins)))
                    node_attrs.update(
                        encode_sharded_subgraph_attrs(
                            PARALLEL_MODE_TENSOR_SHARD,
                            [all_in_idx for _ in ts_compiled],
                            [[b] for b in ts_bindings],
                            batch_split_enable=par_profile.batch_split_enabled,
                            batch_split_max_chunk=par_profile.batch_split_max_chunk,
                            strip_batch_enable=par_profile.row_strip_enabled and par_profile.row_strip_batch_across_cores,
                        )
                    )
                    req_feats = 0
                    total_steps = 0
                    max_arena = 0
                    for s_i, sc in enumerate(ts_compiled):
                        node_attrs[f"shard_{s_i}_pkg_tensor"] = helper.make_tensor(
                            name=f"shard_{s_i}_pkg_tensor",
                            data_type=onnx.TensorProto.UINT8,
                            dims=[len(sc.pkg_bytes)],
                            vals=sc.pkg_bytes,
                            raw=True,
                        )
                        req_feats |= int(sc.required_features)
                        total_steps += int(sc.header.num_steps)
                        max_arena = max(max_arena, int(sc.header.arena_bytes))
                    node_attrs["required_features"] = req_feats
                    node_attrs["num_layers"] = total_steps
                    node_attrs["arena_bytes"] = max_arena
                else:
                    pkg_tensor_attr = helper.make_tensor(
                        name="litenpu_pkg_tensor",
                        data_type=onnx.TensorProto.UINT8,
                        dims=[len(compiled.pkg_bytes)],
                        vals=compiled.pkg_bytes,
                        raw=True,
                    )
                    node_attrs["litenpu_pkg_blob"] = compiled.pkg_bytes
                    node_attrs["litenpu_pkg_tensor"] = pkg_tensor_attr
                    node_attrs["required_features"] = int(compiled.required_features)
                    node_attrs["num_layers"] = int(compiled.header.num_steps)
                    node_attrs["arena_bytes"] = int(compiled.header.arena_bytes)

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
        subgraph_par_diags.append({
            "subgraph": int(sub_count),
            "parallel_mode": emitted_mode,
            "num_shards": int(emitted_shards),
        })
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
                for subcluster in _find_convex_clusters(
                    graph, sub_mask, static_foldable_nodes=static_foldable_nodes
                ):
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

    if sub_count == 0:
        diag_nodes = [node_diags[i] for i in range(num_nodes)]
        summary = {
            "policy": pol_norm,
            "parallel_profile": par_profile.name,
            "target_cores": int(eff_cores),
            "custom_subgraphs": int(sub_count),
            "subgraphs": subgraph_par_diags,
            "delegated_nodes": int(sum(1 for d in diag_nodes if d["action"] == "delegated")),
            "cpu_nodes": int(sum(1 for d in diag_nodes if d["action"] == "cpu")),
            "metadata_nodes": int(sum(1 for d in diag_nodes if d["action"] == "metadata")),
            "nodes": diag_nodes,
        }
        if diagnostics_out is not None:
            diagnostics_out.extend(deepcopy(diag_nodes))
        _attach_partition_diagnostics(model, summary)
        return model

    new_entries: list[tuple[int | None, onnx.NodeProto]] = []
    for idx, node in enumerate(graph.node):
        if idx in replaced_indices:
            if idx in replacements:
                new_entries.append((None, replacements[idx]))
        else:
            new_entries.append((idx, deepcopy(node)))

    # Drop dead constant DequantizeLinear and static-foldable metadata nodes whose outputs
    # were only consumed inside extracted clusters (fixed-point handles Shape -> Gather -> Concat chains).
    pruned_meta_indices: set[int] = set()
    prune_changed = True
    while prune_changed:
        prune_changed = False
        live_consumers: set[str] = set(graph_outputs)
        for orig_idx, node in new_entries:
            live_consumers.update(_node_all_inputs(node))
        kept_entries: list[tuple[int | None, onnx.NodeProto]] = []
        for orig_idx, node in new_entries:
            is_prunable = (
                orig_idx is not None
                and (const_dq_flags[orig_idx] or orig_idx in static_foldable_nodes)
            )
            if is_prunable and not any(out in live_consumers for out in node.output if out):
                pruned_meta_indices.add(orig_idx)
                prune_changed = True
                continue
            kept_entries.append((orig_idx, node))
        new_entries = kept_entries

    for orig_idx in pruned_meta_indices:
        if not const_dq_flags[orig_idx]:
            node_diags[orig_idx]["action"] = "metadata"
            node_diags[orig_idx]["reason_code"] = "const_fold_metadata"
            node_diags[orig_idx]["constraint"] = ""
            node_diags[orig_idx]["detail"] = ""

    diag_nodes = [node_diags[i] for i in range(num_nodes)]
    summary = {
        "policy": pol_norm,
        "parallel_profile": par_profile.name,
        "target_cores": int(eff_cores),
        "custom_subgraphs": int(sub_count),
        "subgraphs": subgraph_par_diags,
        "delegated_nodes": int(sum(1 for d in diag_nodes if d["action"] == "delegated")),
        "cpu_nodes": int(sum(1 for d in diag_nodes if d["action"] == "cpu")),
        "metadata_nodes": int(sum(1 for d in diag_nodes if d["action"] == "metadata")),
        "nodes": diag_nodes,
    }
    if diagnostics_out is not None:
        diagnostics_out.extend(deepcopy(diag_nodes))

    new_nodes = _toposort_onnx_nodes([nd for _idx, nd in new_entries])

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
    if out_fmt == "epcontext":
        out_model = _ep_context.convert_litenpu_model_to_ep_context(
            out_model,
            hw_config=hw_config,
            embed_mode=embed_mode_norm,
            sidecar_dir=ep_sidecar_dir,
            sidecar_subdir=ep_sidecar_subdir,
            onnx_model_filename=ep_onnx_model_filename,
            ep_sdk_version=ep_sdk_version,
            notes=ep_notes,
            hw_config_id=ep_hw_config_id,
            max_size=ep_max_size,
        )
        summary["output_format"] = "epcontext"
        summary["ep_embed_mode"] = int(embed_mode_norm)
    _attach_partition_diagnostics(out_model, summary)
    return out_model
