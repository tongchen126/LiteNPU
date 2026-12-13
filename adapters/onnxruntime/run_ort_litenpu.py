#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Partition a quantized ONNX model and execute via real ONNX Runtime + `liblitenpu_ort.so`."""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

_SCRIPT_DIR = Path(__file__).resolve().parent
_LITENPU_ROOT = _SCRIPT_DIR.parents[1]
_LITEX_PARENT = _LITENPU_ROOT.parent

if str(_LITEX_PARENT) not in sys.path:
    sys.path.insert(0, str(_LITEX_PARENT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu",
        str(_LITENPU_ROOT / "__init__.py"),
        submodule_search_locations=[str(_LITENPU_ROOT)],
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["litenpu"] = _mod
        _spec.loader.exec_module(_mod)

from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
    partition_onnx_for_litenpu,
)
from litenpu.bench.fixtures.mnist.train_export import build_and_export_mnist_demo
from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    get_build_dir,
    load_hw_config_from_dir,
    unpack_package_io_bindings,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
from litenpu.compiler.packer import parse_package
from litenpu.test.harness import OnnxQDQGraphBuilder


def _resolve_hw_config(csr_csv: Path | None) -> HardwareConfig:
    if csr_csv is not None:
        return load_hw_config_from_dir(csr_csv)
    for cand in (
        get_build_dir("pcie_prod_cnn_125m", "csr.csv"),
        get_build_dir("demo_pcie_linux", "csr.csv"),
    ):
        if cand.is_file():
            return load_hw_config_from_dir(cand)
    return HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=65536)


def _resolve_plugin_path(plugin_arg: Path | None) -> Path:
    if plugin_arg is not None:
        if not plugin_arg.is_file():
            raise FileNotFoundError(f"ORT plugin not found: {plugin_arg}")
        return plugin_arg
    candidates = (
        get_build_dir("stage3b_drv_x86", "liblitenpu_ort.so"),
        get_build_dir("ort_adapter", "liblitenpu_ort.so"),
        get_build_dir("driver", "liblitenpu_ort.so"),
        get_build_dir("demo_pcie_linux", "liblitenpu_ort.so"),
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "liblitenpu_ort.so not found; pass --plugin or build with `make -C driver ort_plugin`."
    )


def _build_mixed_cnn_prelu_ort_compat() -> tuple[onnx.ModelProto, np.ndarray]:
    """Build mixed QDQ CNN (Conv+Relu+Flatten+Gemm -> PRelu) compatible with ORT 1.21+."""
    rng = np.random.default_rng(2026)
    b = OnnxQDQGraphBuilder("mixed_cnn_prelu", act_dtype=DType.INT8)
    x_dq = b.qdq("X", "in", 0.03, -4)
    c0 = b.conv2d(rng, x_dq, "conv0", 16, 16, kh=3, kw=3, pad=1, act="relu")
    b.nodes.append(helper.make_node("Flatten", [c0], ["flat"], axis=1, name="flat"))
    g0 = b.linear(rng, "flat", "fc0", 16 * 4 * 4, 16, act="relu", use_gemm_transb=True)
    sl = b.const("prelu_slope", rng.uniform(0.1, 0.3, size=(16,)).astype(np.float32))
    b.nodes.append(helper.make_node("PRelu", [g0, sl], ["prelu_r"], name="cpu_prelu"))
    y = b.qdq("prelu_r", "out", 0.035, -2)
    m = b.finalize("X", (1, 16, 4, 4), y, (1, 16))
    for op in m.opset_import:
        if op.domain in ("", "ai.onnx") and op.version > 21:
            op.version = 21
    m.ir_version = min(int(m.ir_version), 10)
    x_fp = rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32)
    return m, x_fp


def _ensure_mnist_fixture(work_dir: Path, num_samples: int) -> tuple[Path, Path]:
    mnist_dir = work_dir / "_cached_mnist_cnn"
    qdq_onnx = mnist_dir / "mnist_cnn_int8_qdq.onnx"
    golden_npz = mnist_dir / "mnist_cnn_golden.npz"
    need = not (qdq_onnx.is_file() and golden_npz.is_file())
    if not need:
        with np.load(golden_npz) as gz:
            if int(gz["inputs_fp32"].shape[0]) < num_samples:
                need = True
    if need:
        rep = build_and_export_mnist_demo(
            output_dir=str(mnist_dir),
            arch="cnn",
            n_train=600,
            n_test=max(100, num_samples * 2),
            epochs=4,
            calib_samples=64,
            activation_symmetric=False,
            per_channel=True,
            golden_samples=max(32, num_samples),
            seed=42,
        )
        qdq_onnx = Path(rep["int8_qdq_onnx_path"])
        golden_npz = Path(rep["golden_npz_path"])
    return qdq_onnx, golden_npz


def _extract_pkg_bytes(node: onnx.NodeProto) -> bytes:
    for attr in node.attribute:
        if attr.name == "litenpu_pkg_tensor" and attr.type == onnx.AttributeProto.TENSOR:
            t = attr.t
            if t.raw_data:
                return bytes(t.raw_data)
            return bytes(t.int32_data)
    for attr in node.attribute:
        if attr.name == "litenpu_pkg_blob" and attr.type == onnx.AttributeProto.STRING:
            return bytes(attr.s)
    raise ValueError(f"Missing package attribute on node {node.name}")


def _emulate_subgraph_fp32(
    pkg_bytes: bytes,
    in_arrays: list[np.ndarray],
    hw_cfg: HardwareConfig,
) -> list[np.ndarray]:
    hdr, _, _, _ = parse_package(pkg_bytes)
    bindings = unpack_package_io_bindings(pkg_bytes, hdr)
    in_bindings = [b for b in bindings if b.direction == 0]
    out_bindings = [b for b in bindings if b.direction == 1]

    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    if in_bindings:
        q_in_map: dict[str, np.ndarray] = {}
        for bd, arr in zip(in_bindings, in_arrays):
            dt = DType(int(bd.dtype))
            nchw = int(bd.layout) == 1
            ncl_3d = int(bd.layout) == 2
            q_arr = quantize_input_nchw_to_nhwc(
                arr,
                float(bd.scale),
                int(bd.zp),
                dt,
                nchw=nchw,
                ncl_3d=ncl_3d,
            )
            q_in_map[bd.name] = q_arr
        emu_outs = emu.run_multi(q_in_map)
        out_fp32: list[np.ndarray] = []
        for bd in out_bindings:
            q_out = np.asarray(emu_outs[bd.name])
            if int(bd.layout) == 1 and q_out.ndim == 4:
                q_out = q_out.transpose(0, 3, 1, 2)
            elif int(bd.layout) == 2 and q_out.ndim == 3:
                q_out = q_out.transpose(0, 2, 1)
            fp = ((q_out.astype(np.int32) - int(bd.zp)) * np.float32(bd.scale)).astype(np.float32)
            ndim = max(1, min(4, int(bd.ndim)))
            shape = (int(bd.shape0), int(bd.shape1), int(bd.shape2), int(bd.shape3))[:ndim]
            out_fp32.append(np.ascontiguousarray(fp.reshape(shape)))
        return out_fp32

    q_in = quantize_input_nchw_to_nhwc(
        in_arrays[0],
        1.0,
        int(hdr.input_zp),
        DType(int(hdr.input_dtype)),
        nchw=False,
    )
    q_out = np.asarray(emu.run(q_in))
    return [((q_out.astype(np.int32) - int(hdr.output_zp)) * np.float32(1.0)).astype(np.float32)]


def _emulate_partitioned_model_reference(
    part_model: onnx.ModelProto,
    feeds: dict[str, np.ndarray],
    hw_cfg: HardwareConfig,
) -> list[np.ndarray]:
    """Compute exact 0-ULP reference by emulating `LiteNPUSubgraph` nodes + ORT CPU EP for remaining nodes."""
    custom_nodes = [
        n
        for n in part_model.graph.node
        if n.domain == LITENPU_CUSTOM_OP_DOMAIN and n.op_type == LITENPU_CUSTOM_OP_NAME
    ]
    if len(part_model.graph.node) == 1 and len(custom_nodes) == 1:
        cn = custom_nodes[0]
        pkg_bytes = _extract_pkg_bytes(cn)
        return _emulate_subgraph_fp32(pkg_bytes, [feeds[name] for name in cn.input], hw_cfg)

    # Mixed graph: support single or sequential LiteNPUSubgraph + CPU EP nodes by executing
    # prefix up to LiteNPUSubgraph, emulating LiteNPUSubgraph, and evaluating CPU tail in ORT.
    vi_map = {
        vi.name: deepcopy(vi)
        for vi in (
            list(part_model.graph.input)
            + list(part_model.graph.value_info)
            + list(part_model.graph.output)
        )
        if vi.name
    }
    init_map = {init.name: init for init in part_model.graph.initializer}
    env_tensors: dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in feeds.items()}

    def _run_cpu_chunk(nodes_chunk: list[onnx.NodeProto], out_names: list[str]) -> None:
        if not nodes_chunk:
            return
        produced = {o for nd in nodes_chunk for o in nd.output if o}
        in_names: list[str] = []
        used_inits: list[onnx.TensorProto] = []
        seen_i: set[str] = set()
        seen_init: set[str] = set()
        for nd in nodes_chunk:
            for inp in nd.input:
                if not inp or inp in produced:
                    continue
                if inp in init_map:
                    if inp not in seen_init:
                        seen_init.add(inp)
                        used_inits.append(deepcopy(init_map[inp]))
                elif inp not in seen_i:
                    seen_i.add(inp)
                    in_names.append(inp)
        g = helper.make_graph(
            [deepcopy(nd) for nd in nodes_chunk],
            "cpu_chunk",
            [deepcopy(vi_map[n]) for n in in_names],
            [deepcopy(vi_map[n]) for n in out_names],
            initializer=used_inits,
        )
        opsets = [deepcopy(o) for o in part_model.opset_import if o.domain != LITENPU_CUSTOM_OP_DOMAIN]
        m = helper.make_model(g, opset_imports=opsets)
        m.ir_version = part_model.ir_version
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        outs = sess.run(out_names, {n: env_tensors[n] for n in in_names})
        for name, val in zip(out_names, outs):
            env_tensors[name] = np.asarray(val)

    pending_cpu: list[onnx.NodeProto] = []
    for node in part_model.graph.node:
        if node.domain == LITENPU_CUSTOM_OP_DOMAIN and node.op_type == LITENPU_CUSTOM_OP_NAME:
            if pending_cpu:
                chunk_outs = list(node.input)
                _run_cpu_chunk(pending_cpu, chunk_outs)
                pending_cpu = []
            pkg_bytes = _extract_pkg_bytes(node)
            sub_outs = _emulate_subgraph_fp32(pkg_bytes, [env_tensors[n] for n in node.input], hw_cfg)
            for oname, arr in zip(node.output, sub_outs):
                env_tensors[oname] = arr
        else:
            pending_cpu.append(node)

    if pending_cpu:
        final_outs = [o.name for o in part_model.graph.output]
        _run_cpu_chunk(pending_cpu, final_outs)

    return [env_tensors[o.name] for o in part_model.graph.output]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Partition an ONNX QDQ model and execute it via ONNX Runtime + liblitenpu_ort.so."
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--mixed", action="store_true", help="Run built-in mixed Conv+Relu+Flatten+Gemm + CPU PRelu model.")
    src.add_argument("--default-mnist", action="store_true", help="Run built-in MNIST INT8 QDQ CNN.")
    src.add_argument("--model", type=Path, default=None, help="Path to user ONNX QDQ model.")
    p.add_argument("--uri", default="npu://", help="LiteNPU device URI (default: npu://).")
    p.add_argument(
        "--fallback-policy",
        choices=("disabled", "auto_cpu", "force_cpu"),
        default=None,
        help="Override fallback policy (default: disabled for --mixed/--model, auto_cpu for --default-mnist).",
    )
    p.add_argument("--plugin", type=Path, default=None, help="Path to liblitenpu_ort.so.")
    p.add_argument("--csr-csv", type=Path, default=None, help="Path to SoC csr.csv or build dir.")
    p.add_argument("--samples", type=int, default=8, help="Number of samples for --default-mnist (default: 8).")
    p.add_argument("--embed-uri", action="store_true", help="Embed device_uri attribute directly on LiteNPUSubgraph.")
    p.add_argument("--save-partitioned", type=Path, default=None, help="Save partitioned ONNX model to path.")
    p.add_argument("--save-io-dir", type=Path, default=None, help="Save raw FP32 input/ref binaries for C++ ort_runner.")
    p.add_argument("--work-dir", type=Path, default=get_build_dir("ort_litenpu_run"), help="Scratch directory.")
    return p


def main(argv: list[str] | None = None) -> int:
    import os

    args = build_arg_parser().parse_args(argv)
    hw_cfg = _resolve_hw_config(args.csr_csv)
    plugin_path = _resolve_plugin_path(args.plugin)

    if args.model is not None:
        base_model = onnx.load(str(args.model))
        policy = args.fallback_policy or "disabled"
        mode = "model"
    elif args.default_mnist:
        mnist_onnx, golden_npz = _ensure_mnist_fixture(args.work_dir, args.samples)
        base_model = onnx.load(str(mnist_onnx))
        policy = args.fallback_policy or "auto_cpu"
        mode = "mnist"
    else:
        base_model, x_mixed = _build_mixed_cnn_prelu_ort_compat()
        policy = args.fallback_policy or "disabled"
        mode = "mixed"

    part_model = partition_onnx_for_litenpu(
        base_model,
        hw_config=hw_cfg,
        fallback_policy=policy,
        device_uri=args.uri if args.embed_uri else None,
    )
    custom_nodes = [
        n
        for n in part_model.graph.node
        if n.domain == LITENPU_CUSTOM_OP_DOMAIN and n.op_type == LITENPU_CUSTOM_OP_NAME
    ]
    if not custom_nodes:
        print(f"Error: no {LITENPU_CUSTOM_OP_NAME} nodes partitioned (fallback_policy={policy}).", file=sys.stderr)
        return 1

    if args.save_partitioned is not None:
        args.save_partitioned.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(part_model, str(args.save_partitioned))

    os.environ["LITENPU_DEVICE_URI"] = args.uri
    sess_opts = ort.SessionOptions()
    sess_opts.register_custom_ops_library(str(plugin_path))
    sess = ort.InferenceSession(
        part_model.SerializeToString(),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    if mode == "mnist":
        with np.load(golden_npz) as gz:
            xs = gz["inputs_fp32"][: args.samples]
            ys_lbl = gz["labels_i64"][: args.samples]
            ref_logits = gz["logits_qdq"][: args.samples]
        in_name = part_model.graph.input[0].name
        out_name = part_model.graph.output[0].name
        max_diff = 0.0
        correct = 0
        agree_qdq = 0
        for idx in range(xs.shape[0]):
            x_one = np.ascontiguousarray(xs[idx : idx + 1], dtype=np.float32)
            got = np.asarray(sess.run([out_name], {in_name: x_one})[0], dtype=np.float32)
            ref = _emulate_partitioned_model_reference(part_model, {in_name: x_one}, hw_cfg)[0]
            diff = float(np.max(np.abs(got - ref)))
            max_diff = max(max_diff, diff)
            pred = int(np.argmax(got, axis=1)[0])
            if pred == int(ys_lbl[idx]):
                correct += 1
            if pred == int(np.argmax(ref_logits[idx])):
                agree_qdq += 1
            if idx == 0 and args.save_io_dir is not None:
                args.save_io_dir.mkdir(parents=True, exist_ok=True)
                (args.save_io_dir / "in_0.bin").write_bytes(x_one.tobytes())
                (args.save_io_dir / "ref_0.bin").write_bytes(np.ascontiguousarray(ref, dtype=np.float32).tobytes())
        print(
            f"[run_ort_litenpu] mode=mnist uri={args.uri} samples={xs.shape[0]} "
            f"acc={correct}/{xs.shape[0]} qdq_agree={agree_qdq}/{xs.shape[0]} "
            f"max_abs_diff={max_diff:.9g}"
        )
        return 0 if max_diff == 0.0 else 2

    if mode == "mixed":
        feeds = {"X": np.ascontiguousarray(x_mixed, dtype=np.float32)}
    else:
        rng = np.random.default_rng(123)
        feeds = {}
        for vi in part_model.graph.input:
            dims = [max(1, int(d.dim_value)) for d in vi.type.tensor_type.shape.dim]
            et = vi.type.tensor_type.elem_type
            if et == TensorProto.INT8:
                feeds[vi.name] = rng.integers(-64, 64, size=dims, dtype=np.int8)
            elif et == TensorProto.UINT8:
                feeds[vi.name] = rng.integers(0, 128, size=dims, dtype=np.uint8)
            else:
                feeds[vi.name] = rng.uniform(-1.0, 1.0, size=dims).astype(np.float32)

    out_names = [o.name for o in part_model.graph.output]
    got_list = sess.run(out_names, feeds)
    ref_list = _emulate_partitioned_model_reference(part_model, feeds, hw_cfg)

    max_diff = 0.0
    for got, ref in zip(got_list, ref_list):
        diff = float(np.max(np.abs(np.asarray(got, dtype=np.float32) - np.asarray(ref, dtype=np.float32))))
        max_diff = max(max_diff, diff)

    if args.save_io_dir is not None:
        args.save_io_dir.mkdir(parents=True, exist_ok=True)
        for i, vi in enumerate(part_model.graph.input):
            (args.save_io_dir / f"in_{i}.bin").write_bytes(np.ascontiguousarray(feeds[vi.name]).tobytes())
        for i, ref in enumerate(ref_list):
            (args.save_io_dir / f"ref_{i}.bin").write_bytes(np.ascontiguousarray(ref).tobytes())

    cpu_nodes = [n.op_type for n in part_model.graph.node if n.domain != LITENPU_CUSTOM_OP_DOMAIN]
    print(
        f"[run_ort_litenpu] mode={mode} uri={args.uri} custom_ops={len(custom_nodes)} "
        f"cpu_ops={cpu_nodes} max_abs_diff={max_diff:.9g}"
    )
    return 0 if max_diff == 0.0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
