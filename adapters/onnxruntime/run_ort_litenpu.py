#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Partition a quantized ONNX model and execute via real ONNX Runtime (`custom_op` or `plugin_ep`)."""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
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

from litenpu.adapters.onnxruntime import ep_context as _ep_context
from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
    _node_all_inputs,
    partition_onnx_for_litenpu,
)
from litenpu.adapters.parallel_policy import (
    OUT_MAP_TUPLE_LEN,
    OUT_MAP_WHOLE,
    list_parallel_profile_choices,
)
from litenpu.common import (
    DType,
    HWFeature,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
from litenpu.model_builders import OnnxQDQGraphBuilder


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


EXECUTION_PROVIDERS: tuple[str, ...] = ("custom_op", "plugin_ep")
DEFAULT_EXECUTION_PROVIDER: str = "custom_op"
LITENPU_EP_NAME: str = _ep_context.epc.EPC_SOURCE_CANONICAL

_ORT_TYPE_STR_TO_NP: dict[str, type[np.generic]] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(int16)": np.int16,
    "tensor(uint16)": np.uint16,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_,
}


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
        get_build_dir("stage3b_mock", "liblitenpu_ort.so"),
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "liblitenpu_ort.so not found; pass --plugin or build with `make -C driver ort_plugin`."
    )


def resolve_ep_plugin_path(
    ep_plugin_arg: Path | str | None = None,
    *,
    plugin_path: Path | str | None = None,
    search_dirs: Sequence[Path | str] = (),
) -> Path:
    """Resolve `liblitenpu_ort_ep.so` explicitly, as a sibling of `--plugin`, or under build dirs."""
    if ep_plugin_arg is not None:
        p = Path(ep_plugin_arg)
        if not p.is_file():
            raise FileNotFoundError(f"ORT Plugin EP library not found: {p}")
        return p

    candidates: list[Path] = []
    if plugin_path is not None:
        pp = Path(plugin_path)
        if pp.name == "liblitenpu_ort_ep.so":
            candidates.append(pp)
        candidates.append(pp.parent / "liblitenpu_ort_ep.so")
    for raw_dir in search_dirs:
        if raw_dir is not None:
            candidates.append(Path(raw_dir) / "liblitenpu_ort_ep.so")
    candidates.extend(
        (
            get_build_dir("stage3b_drv_x86", "liblitenpu_ort_ep.so"),
            get_build_dir("driver", "liblitenpu_ort_ep.so"),
            get_build_dir("ort_adapter", "liblitenpu_ort_ep.so"),
            get_build_dir("demo_pcie_linux", "liblitenpu_ort_ep.so"),
            get_build_dir("stage3b_mock", "liblitenpu_ort_ep.so"),
        )
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "liblitenpu_ort_ep.so not found; pass --ep-plugin or build with `make -C driver ort_plugin_ep`."
    )


def ensure_plugin_ep_registered(
    ep_plugin_path: Path | str,
    *,
    provider_name: str = LITENPU_EP_NAME,
) -> Any:
    """Idempotently register `liblitenpu_ort_ep.so` in ORT >= 1.23 and return its `OrtEpDevice`."""
    if not hasattr(ort, "get_ep_devices") or not hasattr(ort, "register_execution_provider_library"):
        raise RuntimeError(
            f"ONNX Runtime {getattr(ort, '__version__', 'unknown')} does not expose Plugin EP APIs "
            "(get_ep_devices / register_execution_provider_library); ORT >= 1.23.0 is required."
        )
    existing = [d for d in ort.get_ep_devices() if d.ep_name == provider_name]
    if existing:
        return existing[0]

    ep_path = Path(ep_plugin_path)
    if not ep_path.is_file():
        raise FileNotFoundError(f"ORT Plugin EP library not found: {ep_path}")
    ort.register_execution_provider_library(provider_name, str(ep_path.resolve()))
    existing = [d for d in ort.get_ep_devices() if d.ep_name == provider_name]
    if not existing:
        raise RuntimeError(
            f"Registered Plugin EP library '{ep_path.name}' as '{provider_name}', "
            "but ort.get_ep_devices() returned no matching OrtEpDevice."
        )
    return existing[0]


def build_plugin_ep_provider_options(
    *,
    device_uri: str | None = None,
    engine_mask: int | str | None = None,
    fallback_policy: str | None = None,
    base_dir: Path | str | None = None,
) -> dict[str, str]:
    """Build canonical provider-option dictionary accepted by `litenpu_ort_ep.c`."""
    opts: dict[str, str] = {}
    if device_uri is not None and str(device_uri).strip():
        opts["device_uri"] = str(device_uri).strip()
    if engine_mask is not None:
        if isinstance(engine_mask, bool):
            raise ValueError("engine_mask must be an int or string, not bool.")
        if isinstance(engine_mask, int):
            opts["engine_mask"] = hex(engine_mask)
        elif str(engine_mask).strip():
            opts["engine_mask"] = str(engine_mask).strip()
    if fallback_policy is not None and str(fallback_policy).strip():
        opts["fallback_policy"] = str(fallback_policy).strip()
    if base_dir is not None and str(base_dir).strip():
        opts["base_dir"] = str(Path(base_dir).resolve())
    return opts


def create_litenpu_ort_session(
    model_or_bytes: Path | str | bytes,
    *,
    execution_provider: str = DEFAULT_EXECUTION_PROVIDER,
    plugin_path: Path | str | None = None,
    ep_plugin_path: Path | str | None = None,
    ep_dev: Any = None,
    device_uri: str | None = None,
    engine_mask: int | str | None = None,
    fallback_policy: str | None = None,
    base_dir: Path | str | None = None,
    sess_options: ort.SessionOptions | None = None,
    graph_optimization_level: Any = None,
    provider_name: str = LITENPU_EP_NAME,
    search_dirs: Sequence[Path | str] = (),
) -> ort.InferenceSession:
    """Create an `ort.InferenceSession` configured for LiteNPU `custom_op` or `plugin_ep`."""
    if execution_provider not in EXECUTION_PROVIDERS:
        raise ValueError(
            f"Unsupported execution_provider={execution_provider!r}; expected one of {EXECUTION_PROVIDERS}."
        )

    so = sess_options if sess_options is not None else ort.SessionOptions()
    if graph_optimization_level is not None:
        so.graph_optimization_level = graph_optimization_level
    elif sess_options is None:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    src: str | bytes = str(model_or_bytes) if isinstance(model_or_bytes, Path) else model_or_bytes

    if execution_provider == "custom_op":
        plug = _resolve_plugin_path(Path(plugin_path) if plugin_path is not None else None)
        so.register_custom_ops_library(str(plug))
        prev_uri = os.environ.get("LITENPU_DEVICE_URI")
        if device_uri is not None:
            os.environ["LITENPU_DEVICE_URI"] = str(device_uri)
        try:
            return ort.InferenceSession(src, sess_options=so, providers=["CPUExecutionProvider"])
        finally:
            if device_uri is not None:
                if prev_uri is None:
                    os.environ.pop("LITENPU_DEVICE_URI", None)
                else:
                    os.environ["LITENPU_DEVICE_URI"] = prev_uri

    # Plugin EP mode (`LiteNPUExecutionProvider`)
    resolved_dev = ep_dev
    if resolved_dev is None:
        ep_so = resolve_ep_plugin_path(
            ep_plugin_path,
            plugin_path=plugin_path,
            search_dirs=search_dirs,
        )
        resolved_dev = ensure_plugin_ep_registered(ep_so, provider_name=provider_name)

    eff_base_dir: Path | str | None = base_dir
    if eff_base_dir is None and isinstance(model_or_bytes, (Path, str)):
        eff_base_dir = Path(model_or_bytes).resolve().parent

    eff_uri = device_uri if device_uri is not None else os.environ.get("LITENPU_DEVICE_URI")
    provider_opts = build_plugin_ep_provider_options(
        device_uri=eff_uri,
        engine_mask=engine_mask,
        fallback_policy=fallback_policy,
        base_dir=eff_base_dir,
    )
    so.add_provider_for_devices([resolved_dev], provider_opts)
    return ort.InferenceSession(src, sess_options=so)


def run_session_with_device_iobinding(
    sess: ort.InferenceSession,
    ep_dev: Any,
    out_names: Sequence[str],
    feeds: Mapping[str, np.ndarray],
    *,
    expected_out_shapes: Mapping[str, Sequence[int]] | None = None,
) -> list[np.ndarray]:
    """Execute a Plugin EP session using canonical ORT >= 1.23 Device `IoBinding`."""
    mi = ep_dev.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
    iob = sess.io_binding()

    kept_in_refs: list[tuple[Any, Any]] = []
    for name, raw_arr in feeds.items():
        arr = np.ascontiguousarray(raw_arr)
        ov_cpu = ort.OrtValue.ortvalue_from_numpy(arr)
        ov_in = ort.OrtValue.ortvalue_from_shape_and_type(
            list(arr.shape), arr.dtype, memory_info=mi
        )
        ort.copy_tensors([ov_cpu], [ov_in])
        iob.bind_ortvalue_input(name, ov_in)
        kept_in_refs.append((ov_cpu, ov_in))

    out_meta_map = {o.name: o for o in sess.get_outputs()}
    bound_outputs: list[tuple[str, Any | None]] = []
    has_cpu_fallback_out = False
    for out_name in out_names:
        om = out_meta_map[out_name]
        out_dtype = _ORT_TYPE_STR_TO_NP.get(str(om.type), np.float32)
        concrete_shape: list[int] | None = None
        if expected_out_shapes is not None and out_name in expected_out_shapes:
            concrete_shape = [int(d) for d in expected_out_shapes[out_name]]
        else:
            raw_dims = list(getattr(om, "shape", None) or ())
            if raw_dims and all(
                isinstance(d, (int, np.integer)) and not isinstance(d, bool) and int(d) > 0
                for d in raw_dims
            ):
                concrete_shape = [int(d) for d in raw_dims]
        if concrete_shape is not None:
            ov_out = ort.OrtValue.ortvalue_from_shape_and_type(
                concrete_shape, out_dtype, memory_info=mi
            )
            iob.bind_ortvalue_output(out_name, ov_out)
            bound_outputs.append((out_name, ov_out))
        else:
            iob.bind_output(out_name, device_type="cpu")
            bound_outputs.append((out_name, None))
            has_cpu_fallback_out = True

    sess.run_with_iobinding(iob)

    cpu_copies = list(iob.copy_outputs_to_cpu()) if has_cpu_fallback_out else []
    results: list[np.ndarray] = []
    for idx, (_out_name, ov_out) in enumerate(bound_outputs):
        if ov_out is not None:
            results.append(np.asarray(ov_out.numpy()))
        else:
            results.append(np.asarray(cpu_copies[idx]))
    # Keep input OrtValues alive until after run_with_iobinding + readback complete.
    del kept_in_refs
    return results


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
        from litenpu.bench.fixtures.mnist import build_and_export_mnist_demo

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


def _extract_attr_bytes(node: onnx.NodeProto, tensor_name: str, blob_name: str | None = None) -> bytes | None:
    for attr in node.attribute:
        if attr.name == tensor_name and attr.type == onnx.AttributeProto.TENSOR:
            t = attr.t
            if t.raw_data:
                return bytes(t.raw_data)
            return bytes(t.int32_data)
    if blob_name:
        for attr in node.attribute:
            if attr.name == blob_name and attr.type == onnx.AttributeProto.STRING:
                return bytes(attr.s)
    return None


def _extract_attr_int(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.INT:
            return int(attr.i)
    return int(default)


def _extract_attr_ints(node: onnx.NodeProto, name: str) -> list[int]:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.INTS:
            return [int(v) for v in attr.ints]
    return []


def _extract_pkg_bytes(node: onnx.NodeProto) -> bytes:
    raw = _extract_attr_bytes(node, "litenpu_pkg_tensor", "litenpu_pkg_blob")
    if raw is None:
        raise ValueError(f"Missing package attribute on node {node.name}")
    return raw


_LITENPU_TO_NP_DTYPE: dict[DType, type[np.generic]] = {
    DType.INT8:  np.int8,
    DType.UINT8: np.uint8,
    DType.INT16: np.int16,
    DType.INT32: np.int32,
    DType.FP32:  np.float32,
}

_ONNX_TO_NP_DTYPE: dict[int, type[np.generic]] = {
    int(TensorProto.INT8):   np.int8,
    int(TensorProto.UINT8):  np.uint8,
    int(TensorProto.INT16):  np.int16,
    int(TensorProto.UINT16): np.uint16,
    int(TensorProto.INT32):  np.int32,
    int(TensorProto.INT64):  np.int64,
    int(TensorProto.FLOAT):  np.float32,
    int(TensorProto.DOUBLE): np.float64,
    int(TensorProto.BOOL):   np.bool_,
}

_NP_TO_ONNX_DTYPE: dict[np.dtype, int] = {
    np.dtype(v): k for k, v in _ONNX_TO_NP_DTYPE.items()
}


def _max_abs_diff_checked(got: np.ndarray, ref: np.ndarray) -> float:
    g = np.asarray(got)
    r = np.asarray(ref)
    if g.shape != r.shape:
        raise ValueError(f"Output shape mismatch: got={g.shape}, ref={r.shape}")
    if np.issubdtype(g.dtype, np.floating) and np.isnan(g).any():
        raise ValueError("NaN detected in actual output")
    if np.issubdtype(r.dtype, np.floating) and np.isnan(r).any():
        raise ValueError("NaN detected in reference output")
    if g.size == 0:
        return 0.0
    diff = np.abs(g.astype(np.float64) - r.astype(np.float64))
    if np.isnan(diff).any():
        raise ValueError("NaN detected in output diff")
    return float(np.max(diff))


def _emulate_subgraph_fp32(
    pkg_bytes: bytes,
    in_arrays: list[np.ndarray],
    hw_cfg: HardwareConfig,
    output_dtypes: list[int] | None = None,
) -> list[np.ndarray]:
    # `GoldenTileEmulator` validates the v6-only package and exposes its LCP2 IO records.
    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    hdr = emu.header
    bindings = list(emu.io_bindings)
    in_bindings = [b for b in bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
    out_bindings = [b for b in bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]

    def _convert_output(arr_q: np.ndarray, zp: int, scale: float, exp_dt: int) -> np.ndarray:
        if exp_dt in (
            int(TensorProto.INT8),
            int(TensorProto.UINT8),
            int(TensorProto.INT16),
            int(TensorProto.UINT16),
            int(TensorProto.INT32),
        ):
            return np.ascontiguousarray(arr_q.astype(_ONNX_TO_NP_DTYPE[exp_dt]))
        fp = ((arr_q.astype(np.int32) - np.int32(zp)).astype(np.float32) * np.float32(scale)).astype(np.float32)
        return np.ascontiguousarray(fp)

    if in_bindings:
        q_in_map: dict[str, np.ndarray] = {}
        for bd, arr in zip(in_bindings, in_arrays):
            dt = DType(int(bd.dtype))
            nchw = int(bd.layout) == 1
            ncl_3d = int(bd.layout) == 2
            arr_np = np.asarray(arr)
            target_np = _LITENPU_TO_NP_DTYPE.get(dt)
            if target_np is not None and np.issubdtype(arr_np.dtype, np.integer) and arr_np.dtype == target_np:
                # Input is already quantized to the package dtype; only transpose layout if needed.
                if nchw and arr_np.ndim == 4:
                    q_arr = np.ascontiguousarray(arr_np.transpose(0, 2, 3, 1))
                elif ncl_3d and arr_np.ndim == 3:
                    q_arr = np.ascontiguousarray(arr_np.transpose(0, 2, 1))
                else:
                    q_arr = np.ascontiguousarray(arr_np)
            else:
                q_arr = quantize_input_nchw_to_nhwc(
                    arr_np,
                    float(bd.scale),
                    int(bd.zp),
                    dt,
                    nchw=nchw,
                    ncl_3d=ncl_3d,
                )
            q_in_map[bd.name] = q_arr
        emu_outs = emu.run_multi(q_in_map)
        out_arrays: list[np.ndarray] = []
        for idx, bd in enumerate(out_bindings):
            q_out = np.asarray(emu_outs[bd.name])
            ndim = max(1, min(4, int(bd.ndim)))
            shape = (int(bd.shape0), int(bd.shape1), int(bd.shape2), int(bd.shape3))[:ndim]
            layout = int(bd.layout)
            # `run_multi()` returns 3D NHWC `(H, W, C)` tensors; reshape to logical batch before transposing.
            if layout == 1 and ndim == 4:
                n, c, h, w = shape
                q_logical = np.ascontiguousarray(q_out.reshape(n, h, w, c).transpose(0, 3, 1, 2))
            elif layout == 2 and ndim == 3:
                n, c, l = shape
                q_logical = np.ascontiguousarray(q_out.reshape(n, l, c).transpose(0, 2, 1))
            else:
                q_logical = np.ascontiguousarray(q_out.reshape(shape))
            exp_dt = (
                int(output_dtypes[idx])
                if (output_dtypes is not None and idx < len(output_dtypes))
                else int(TensorProto.FLOAT)
            )
            out_arrays.append(_convert_output(q_logical, int(bd.zp), float(bd.scale), exp_dt))
        return out_arrays

    in0 = np.asarray(in_arrays[0])
    in_dt = DType(int(hdr.input_dtype))
    target_in_np = _LITENPU_TO_NP_DTYPE.get(in_dt)
    if target_in_np is not None and np.issubdtype(in0.dtype, np.integer) and in0.dtype == target_in_np:
        q_in = np.ascontiguousarray(in0)
    else:
        q_in = quantize_input_nchw_to_nhwc(
            in0,
            1.0,
            int(hdr.input_zp),
            in_dt,
            nchw=False,
        )
    q_out = np.asarray(emu.run(q_in))
    exp_dt = int(output_dtypes[0]) if (output_dtypes is not None and len(output_dtypes) > 0) else int(TensorProto.FLOAT)
    return [_convert_output(q_out, int(hdr.output_zp), 1.0, exp_dt)]


def _emulate_subgraph_node_fp32(
    node: onnx.NodeProto,
    in_arrays: list[np.ndarray],
    hw_cfg: HardwareConfig,
    output_dtypes: list[int] | None = None,
) -> list[np.ndarray]:
    num_shards = _extract_attr_int(node, "num_shards", 0)
    if num_shards >= 2:
        in_offsets = _extract_attr_ints(node, "shard_in_offsets")
        in_indices = _extract_attr_ints(node, "shard_in_indices")
        out_offsets = _extract_attr_ints(node, "shard_out_offsets")
        out_map = _extract_attr_ints(node, "shard_out_map")
        n_node_outs = len(node.output)
        out_slots: list[np.ndarray | None] = [None] * n_node_outs
        sliced_parts: dict[int, list[tuple[int, int, int, np.ndarray]]] = {}
        for s_idx in range(num_shards):
            s_bytes = _extract_attr_bytes(node, f"shard_{s_idx}_pkg_tensor")
            if s_bytes is None:
                raise ValueError(f"Missing shard_{s_idx}_pkg_tensor on node {node.name}")
            i0, i1 = in_offsets[s_idx], in_offsets[s_idx + 1]
            s_ins = [in_arrays[idx] for idx in in_indices[i0:i1]]
            o0, o1 = out_offsets[s_idx], out_offsets[s_idx + 1]
            s_out_dtypes = [
                output_dtypes[out_map[k * OUT_MAP_TUPLE_LEN]]
                if (output_dtypes is not None and out_map[k * OUT_MAP_TUPLE_LEN] < len(output_dtypes))
                else int(TensorProto.FLOAT)
                for k in range(o0, o1)
            ]
            s_outs = _emulate_subgraph_fp32(s_bytes, s_ins, hw_cfg, output_dtypes=s_out_dtypes)
            for local_j, k in enumerate(range(o0, o1)):
                base_k = k * OUT_MAP_TUPLE_LEN
                node_out_idx = out_map[base_k]
                map_mode = out_map[base_k + 1]
                axis = out_map[base_k + 2]
                sl_off = out_map[base_k + 3]
                sl_ext = out_map[base_k + 4]
                if map_mode == OUT_MAP_WHOLE:
                    out_slots[node_out_idx] = s_outs[local_j]
                else:
                    sliced_parts.setdefault(node_out_idx, []).append((sl_off, sl_ext, axis, s_outs[local_j]))
        for node_out_idx, parts in sliced_parts.items():
            parts.sort(key=lambda t: t[0])
            axis = parts[0][2]
            out_slots[node_out_idx] = np.ascontiguousarray(np.concatenate([p[3] for p in parts], axis=axis))
        return [arr for arr in out_slots if arr is not None]

    pkg_bytes = _extract_pkg_bytes(node)
    return _emulate_single_pkg_with_row_strip(pkg_bytes, in_arrays, hw_cfg, output_dtypes=output_dtypes)


def _emulate_single_pkg_with_row_strip(
    pkg_bytes: bytes,
    in_arrays: list[np.ndarray],
    hw_cfg: HardwareConfig,
    output_dtypes: list[int] | None = None,
) -> list[np.ndarray]:
    # Handle ROW_STRIP 2D/3D dynamic rows across single or multiple row-aligned inputs
    # (package compiled with M=1, runtime inputs have matching M>1 leading rows).
    emu_probe = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    in_bds = [b for b in emu_probe.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
    if in_bds and len(in_arrays) == len(in_bds):
        arrs_np = [np.asarray(a) for a in in_arrays]
        bd_shapes: list[tuple[int, ...]] = []
        row_strip_ok = True
        in_rows = -1
        lead_shape: tuple[int, ...] = ()
        for bd, arr in zip(in_bds, arrs_np):
            bd_ndim = max(1, min(4, int(bd.ndim)))
            bd_shape = (int(bd.shape0), int(bd.shape1), int(bd.shape2), int(bd.shape3))[:bd_ndim]
            if bd_ndim not in (2, 3) or arr.ndim != bd_ndim or arr.shape[-1] != bd_shape[-1]:
                row_strip_ok = False
                break
            pkg_r = bd_shape[0] if bd_ndim == 2 else (bd_shape[0] * bd_shape[1])
            arr_r = arr.shape[0] if arr.ndim == 2 else (arr.shape[0] * arr.shape[1])
            if pkg_r != 1 or arr_r <= 1:
                row_strip_ok = False
                break
            if in_rows < 0:
                in_rows = arr_r
                lead_shape = tuple(arr.shape[:-1])
            elif arr_r != in_rows or tuple(arr.shape[:-1]) != lead_shape:
                row_strip_ok = False
                break
            bd_shapes.append(bd_shape)
        if row_strip_ok and in_rows > 1:
            flats = [arr.reshape(in_rows, arr.shape[-1]) for arr in arrs_np]
            per_row = [
                _emulate_subgraph_fp32(
                    pkg_bytes,
                    [fl[r : r + 1].reshape(sh) for fl, sh in zip(flats, bd_shapes)],
                    hw_cfg,
                    output_dtypes=output_dtypes,
                )
                for r in range(in_rows)
            ]
            n_outs = len(per_row[0])
            merged: list[np.ndarray] = []
            for j in range(n_outs):
                cat = np.concatenate([pr[j].reshape(1, -1) for pr in per_row], axis=0)
                out_shape = lead_shape + (cat.shape[-1],)
                merged.append(np.ascontiguousarray(cat.reshape(out_shape)))
            return merged
    return _emulate_subgraph_fp32(pkg_bytes, in_arrays, hw_cfg, output_dtypes=output_dtypes)


def _emulate_ep_context_node_fp32(
    node: onnx.NodeProto,
    in_arrays: list[np.ndarray],
    hw_cfg: HardwareConfig,
    output_dtypes: list[int] | None = None,
    *,
    model_dir: Path | None = None,
) -> list[np.ndarray]:
    parsed = _ep_context.load_ep_context_from_node(
        node,
        expected_hw_config=hw_cfg,
        model_dir=model_dir,
        verify_external_sidecars=(model_dir is not None),
    )
    vt = parsed.variant_table
    blobs_by_idx = {b.blob_index: b.pkg_bytes for b in parsed.blobs}

    def _variant_pkg(v: Any) -> bytes:
        if v.pkg_bytes is not None:
            return bytes(v.pkg_bytes)
        if v.blob_index in blobs_by_idx:
            return bytes(blobs_by_idx[v.blob_index])
        if model_dir is not None and v.sidecar_path:
            return (Path(model_dir).resolve() / v.sidecar_path).read_bytes()
        raise ValueError(f"Unable to resolve v6 package bytes for EPContext node {node.name!r}")

    if vt.num_shards >= 2:
        n_node_outs = len(node.output)
        out_slots: list[np.ndarray | None] = [None] * n_node_outs
        sliced_parts: dict[int, list[tuple[int, int, int, np.ndarray]]] = {}
        by_shard: dict[int, list[Any]] = {}
        for v in vt.variants:
            by_shard.setdefault(int(v.shard_index), []).append(v)
        for s_idx in range(int(vt.num_shards)):
            s_vars = by_shard.get(s_idx, [])
            if not s_vars:
                raise ValueError(f"Missing variant for shard {s_idx} on EPContext node {node.name!r}")
            s_bytes = _variant_pkg(s_vars[0])
            i0, i1 = int(vt.shard_in_offsets[s_idx]), int(vt.shard_in_offsets[s_idx + 1])
            s_ins = [in_arrays[int(idx)] for idx in vt.shard_in_indices[i0:i1]]
            o0, o1 = int(vt.shard_out_offsets[s_idx]), int(vt.shard_out_offsets[s_idx + 1])
            s_out_dtypes = [
                output_dtypes[int(vt.out_map[k].out_idx)]
                if (output_dtypes is not None and int(vt.out_map[k].out_idx) < len(output_dtypes))
                else int(TensorProto.FLOAT)
                for k in range(o0, o1)
            ]
            s_outs = _emulate_single_pkg_with_row_strip(s_bytes, s_ins, hw_cfg, output_dtypes=s_out_dtypes)
            for local_j, k in enumerate(range(o0, o1)):
                om = vt.out_map[k]
                if int(om.mode) == OUT_MAP_WHOLE:
                    out_slots[int(om.out_idx)] = s_outs[local_j]
                else:
                    sliced_parts.setdefault(int(om.out_idx), []).append(
                        (int(om.slice_offset), int(om.slice_length), int(om.axis), s_outs[local_j])
                    )
        for node_out_idx, parts in sliced_parts.items():
            parts.sort(key=lambda t: t[0])
            axis = parts[0][2]
            out_slots[node_out_idx] = np.ascontiguousarray(np.concatenate([p[3] for p in parts], axis=axis))
        return [arr for arr in out_slots if arr is not None]

    chosen = vt.variants[0]
    if len(vt.variants) > 1 and in_arrays:
        in0 = np.asarray(in_arrays[0])
        if in0.ndim in (2, 3):
            in_rows = int(in0.shape[0]) if in0.ndim == 2 else int(in0.shape[0] * in0.shape[1])
            exact = [v for v in vt.variants if int(v.m_val) == in_rows]
            if exact:
                chosen = exact[0]
            else:
                dec = [v for v in vt.variants if int(v.m_val) == 1]
                if dec:
                    chosen = dec[0]
    return _emulate_single_pkg_with_row_strip(_variant_pkg(chosen), in_arrays, hw_cfg, output_dtypes=output_dtypes)


def _is_litenpu_emulatable_node(node: onnx.NodeProto) -> bool:
    return (
        (node.domain == LITENPU_CUSTOM_OP_DOMAIN and node.op_type == LITENPU_CUSTOM_OP_NAME)
        or _ep_context.is_litenpu_ep_context_node(node)
    )


def _emulate_litenpu_node_fp32(
    node: onnx.NodeProto,
    in_arrays: list[np.ndarray],
    hw_cfg: HardwareConfig,
    output_dtypes: list[int] | None = None,
    *,
    model_dir: Path | None = None,
) -> list[np.ndarray]:
    if _ep_context.is_litenpu_ep_context_node(node):
        return _emulate_ep_context_node_fp32(
            node, in_arrays, hw_cfg, output_dtypes=output_dtypes, model_dir=model_dir
        )
    return _emulate_subgraph_node_fp32(node, in_arrays, hw_cfg, output_dtypes=output_dtypes)


def emulate_partitioned_model_reference(
    part_model: onnx.ModelProto,
    feeds: dict[str, np.ndarray],
    hw_cfg: HardwareConfig,
    *,
    model_dir: Path | None = None,
) -> list[np.ndarray]:
    """Compute exact 0-ULP reference by emulating LiteNPU CustomOp/EPContext nodes + ORT CPU EP for remaining nodes."""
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

    def _vi_elem_type(name: str) -> int:
        vi = vi_map.get(name)
        if (
            vi is not None
            and vi.HasField("type")
            and vi.type.HasField("tensor_type")
            and vi.type.tensor_type.elem_type != TensorProto.UNDEFINED
        ):
            return int(vi.type.tensor_type.elem_type)
        return int(TensorProto.FLOAT)

    def _ensure_vi(name: str, arr: np.ndarray) -> None:
        if name not in vi_map:
            et = _NP_TO_ONNX_DTYPE.get(np.dtype(arr.dtype), int(TensorProto.FLOAT))
            vi_map[name] = helper.make_tensor_value_info(name, et, list(arr.shape))

    def _collect_graph_outputs() -> list[np.ndarray]:
        outs_: list[np.ndarray] = []
        for o in part_model.graph.output:
            if o.name in env_tensors:
                outs_.append(env_tensors[o.name])
            elif o.name in init_map:
                # Constant graph output (initializer returned directly) is never produced by a node.
                outs_.append(np.asarray(numpy_helper.to_array(init_map[o.name])))
            else:
                raise KeyError(f"Graph output {o.name!r} is not produced by any node, input, or initializer.")
        return outs_

    litenpu_nodes = [n for n in part_model.graph.node if _is_litenpu_emulatable_node(n)]
    if len(part_model.graph.node) == 1 and len(litenpu_nodes) == 1:
        cn = litenpu_nodes[0]
        cn_inputs = [
            env_tensors[name] if name in env_tensors else numpy_helper.to_array(init_map[name])
            for name in cn.input
        ]
        out_dtypes = [_vi_elem_type(o) for o in cn.output]
        outs = _emulate_litenpu_node_fp32(
            cn, cn_inputs, hw_cfg, output_dtypes=out_dtypes, model_dir=model_dir
        )
        for oname, arr in zip(cn.output, outs):
            env_tensors[oname] = arr
        return _collect_graph_outputs()

    graph_outputs = [o.name for o in part_model.graph.output if o.name]
    graph_output_set = set(graph_outputs)

    def _run_cpu_chunk(nodes_chunk: list[onnx.NodeProto], out_names: list[str]) -> None:
        if not nodes_chunk or not out_names:
            return
        produced = {o for nd in nodes_chunk for o in nd.output if o}
        in_names: list[str] = []
        used_inits: list[onnx.TensorProto] = []
        seen_i: set[str] = set()
        seen_init: set[str] = set()
        for nd in nodes_chunk:
            # Include outer-scope names captured by `If`/`Loop`/`Scan` subgraph attributes.
            for inp in _node_all_inputs(nd):
                if inp in produced:
                    continue
                if inp in init_map:
                    if inp not in seen_init:
                        seen_init.add(inp)
                        used_inits.append(deepcopy(init_map[inp]))
                elif inp not in seen_i:
                    seen_i.add(inp)
                    in_names.append(inp)

        in_vis: list[onnx.ValueInfoProto] = []
        for n in in_names:
            _ensure_vi(n, env_tensors[n])
            in_vis.append(deepcopy(vi_map[n]))

        out_vis: list[onnx.ValueInfoProto] = []
        need_infer = False
        for n in out_names:
            if n in vi_map and vi_map[n].HasField("type") and vi_map[n].type.HasField("tensor_type"):
                out_vis.append(deepcopy(vi_map[n]))
            else:
                out_vis.append(onnx.ValueInfoProto(name=n))
                need_infer = True

        g = helper.make_graph(
            [deepcopy(nd) for nd in nodes_chunk],
            "cpu_chunk",
            in_vis,
            out_vis,
            initializer=used_inits,
        )
        opsets = [deepcopy(o) for o in part_model.opset_import if o.domain != LITENPU_CUSTOM_OP_DOMAIN]
        m = helper.make_model(g, opset_imports=opsets)
        m.ir_version = part_model.ir_version
        if need_infer:
            m = onnx.shape_inference.infer_shapes(m)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        outs = sess.run(out_names, {n: env_tensors[n] for n in in_names})
        for name, val in zip(out_names, outs):
            arr = np.asarray(val)
            env_tensors[name] = arr
            _ensure_vi(name, arr)

    def _chunk_needed_outputs(nodes_chunk: list[onnx.NodeProto], remaining_nodes: list[onnx.NodeProto]) -> list[str]:
        needed = set(graph_output_set)
        for nd in remaining_nodes:
            needed.update(_node_all_inputs(nd))
        chunk_outs: list[str] = []
        seen_o: set[str] = set()
        for nd in nodes_chunk:
            for out in nd.output:
                if out and out in needed and out not in seen_o:
                    seen_o.add(out)
                    chunk_outs.append(out)
        return chunk_outs

    nodes = list(part_model.graph.node)
    pending_cpu: list[onnx.NodeProto] = []
    for idx, node in enumerate(nodes):
        if _is_litenpu_emulatable_node(node):
            if pending_cpu:
                chunk_outs = _chunk_needed_outputs(pending_cpu, nodes[idx:])
                _run_cpu_chunk(pending_cpu, chunk_outs)
                pending_cpu = []
            in_arrs = [
                env_tensors[n] if n in env_tensors else numpy_helper.to_array(init_map[n])
                for n in node.input
            ]
            out_dtypes = [_vi_elem_type(o) for o in node.output]
            sub_outs = _emulate_litenpu_node_fp32(
                node, in_arrs, hw_cfg, output_dtypes=out_dtypes, model_dir=model_dir
            )
            for oname, arr in zip(node.output, sub_outs):
                env_tensors[oname] = arr
                _ensure_vi(oname, arr)
        else:
            pending_cpu.append(node)

    if pending_cpu:
        chunk_outs = _chunk_needed_outputs(pending_cpu, [])
        _run_cpu_chunk(pending_cpu, chunk_outs)

    return _collect_graph_outputs()


# Legacy private alias retained for existing tests importing `_emulate_partitioned_model_reference`.
_emulate_partitioned_model_reference = emulate_partitioned_model_reference


class _ExplicitOutputFormatAction(argparse.Action):
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, "_output_format_explicit", True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Partition an ONNX QDQ model and execute it via ONNX Runtime (`custom_op` or `plugin_ep`)."
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--mixed", action="store_true", help="Run built-in mixed Conv+Relu+Flatten+Gemm + CPU PRelu model.")
    src.add_argument("--default-mnist", action="store_true", help="Run built-in MNIST INT8 QDQ CNN.")
    src.add_argument("--model", type=Path, default=None, help="Path to user ONNX QDQ model.")
    p.add_argument(
        "--uri",
        default=None,
        help="LiteNPU device URI (default: auto-probe hardware or LITENPU_DEVICE_URI).",
    )
    p.add_argument(
        "--fallback-policy",
        choices=("disabled", "auto_cpu", "force_cpu"),
        default=None,
        help="Override fallback policy (default: disabled for --mixed/--model, auto_cpu for --default-mnist).",
    )
    p.add_argument(
        "--execution-provider",
        choices=EXECUTION_PROVIDERS,
        default=DEFAULT_EXECUTION_PROVIDER,
        help="Execution backend: custom_op (default, liblitenpu_ort.so) or plugin_ep (LiteNPUExecutionProvider, liblitenpu_ort_ep.so).",
    )
    p.add_argument("--plugin", type=Path, default=None, help="Path to liblitenpu_ort.so.")
    p.add_argument(
        "--ep-plugin",
        type=Path,
        default=None,
        help="Path to liblitenpu_ort_ep.so (when --execution-provider=plugin_ep; auto-resolves sibling/build dir if omitted).",
    )
    p.add_argument(
        "--engine-mask",
        type=str,
        default=None,
        help="Optional engine bitmask forwarded to LiteNPUExecutionProvider (e.g. 0x1, 0x3).",
    )
    p.add_argument(
        "--device-iobinding",
        action="store_true",
        default=False,
        help="With --execution-provider=plugin_ep, execute via ORT >= 1.23 Device IoBinding (DEVICE_ONLY BOs).",
    )
    p.add_argument("--csr-csv", type=Path, default=None, help="Path to SoC csr.csv or build dir.")
    p.add_argument("--samples", type=int, default=8, help="Number of samples for --default-mnist (default: 8).")
    p.add_argument("--embed-uri", action="store_true", help="Embed device_uri attribute directly on LiteNPUSubgraph.")
    p.add_argument("--save-partitioned", type=Path, default=None, help="Save partitioned ONNX model to path.")
    p.add_argument("--save-io-dir", type=Path, default=None, help="Save raw FP32 input/ref binaries for C++ ort_runner.")
    p.add_argument(
        "--parallel-profile",
        choices=list_parallel_profile_choices(),
        default=None,
        help="Multi-core parallel policy profile from spec/parallel_policy.json (default: policy default_profile).",
    )
    p.add_argument(
        "--num-cores",
        type=int,
        default=None,
        help="Override target core count for parallel partitioning (default: read from --csr-csv).",
    )
    p.add_argument(
        "--output-format",
        choices=_ep_context.OUTPUT_FORMATS,
        default=_ep_context.DEFAULT_OUTPUT_FORMAT,
        action=_ExplicitOutputFormatAction,
        help="Partitioned subgraph output format: custom_op (default) or epcontext (standard com.microsoft::EPContext).",
    )
    p.add_argument(
        "--ep-embed-mode",
        type=int,
        choices=(0, 1),
        default=1,
        help="EPContext payload mode when --output-format=epcontext: 1=embedded raw bytes (default), 0=relative sidecar.",
    )
    p.add_argument("--work-dir", type=Path, default=get_build_dir("ort_litenpu_run"), help="Scratch directory.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    hw_cfg = _resolve_hw_config(args.csr_csv)
    execution_provider = str(args.execution_provider)
    output_format = _ep_context.normalize_output_format(args.output_format)
    output_format_explicit = bool(getattr(args, "_output_format_explicit", False))
    ep_embed_mode = _ep_context.validate_embed_mode(args.ep_embed_mode)

    if execution_provider == "custom_op" and args.device_iobinding:
        parser.error("--device-iobinding requires --execution-provider plugin_ep.")
    if execution_provider == "plugin_ep":
        if output_format_explicit and output_format == "custom_op":
            parser.error(
                "--execution-provider plugin_ep cannot be combined with --output-format custom_op; "
                "omit --output-format or pass --output-format epcontext."
            )
        output_format = "epcontext"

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

    if execution_provider == "custom_op" and output_format == "epcontext":
        ep_sidecar_dir: Path | None = None
        if ep_embed_mode == 0:
            ep_sidecar_dir = (
                args.save_partitioned.parent
                if args.save_partitioned is not None
                else args.work_dir
            )
            ep_sidecar_dir.mkdir(parents=True, exist_ok=True)
        part_model = partition_onnx_for_litenpu(
            base_model,
            hw_config=hw_cfg,
            fallback_policy=policy,
            parallel_profile=args.parallel_profile,
            num_cores=args.num_cores,
            hw_dir=args.csr_csv,
            output_format="epcontext",
            ep_embed_mode=ep_embed_mode,
            ep_sidecar_dir=ep_sidecar_dir,
        )
        ep_nodes = [n for n in part_model.graph.node if _ep_context.is_litenpu_ep_context_node(n)]
        if not ep_nodes:
            print(f"Error: no EPContext nodes partitioned (fallback_policy={policy}).", file=sys.stderr)
            return 1
        for ep_nd in ep_nodes:
            _ep_context.load_ep_context_from_node(
                ep_nd,
                expected_hw_config=hw_cfg,
                model_dir=ep_sidecar_dir,
                verify_external_sidecars=(ep_embed_mode == 0),
            )
        if args.save_partitioned is not None:
            args.save_partitioned.parent.mkdir(parents=True, exist_ok=True)
            onnx.save(part_model, str(args.save_partitioned))
        cpu_nodes = [n.op_type for n in part_model.graph.node if not _ep_context.is_litenpu_ep_context_node(n)]
        print(
            f"[run_ort_litenpu] mode={mode} output_format=epcontext embed_mode={ep_embed_mode} "
            f"ep_context_nodes={len(ep_nodes)} cpu_ops={cpu_nodes}"
        )
        return 0

    ep_dev: Any = None
    ep_sidecar_dir = None
    if execution_provider == "plugin_ep":
        existing_ep_nodes = [n for n in base_model.graph.node if _ep_context.is_litenpu_ep_context_node(n)]
        if existing_ep_nodes:
            part_model = base_model
            ep_nodes = existing_ep_nodes
            ep_sidecar_dir = args.model.resolve().parent if args.model is not None else args.work_dir
        else:
            if ep_embed_mode == 0:
                ep_sidecar_dir = (
                    args.save_partitioned.parent
                    if args.save_partitioned is not None
                    else args.work_dir
                )
                ep_sidecar_dir.mkdir(parents=True, exist_ok=True)
            part_model = partition_onnx_for_litenpu(
                base_model,
                hw_config=hw_cfg,
                fallback_policy=policy,
                parallel_profile=args.parallel_profile,
                num_cores=args.num_cores,
                hw_dir=args.csr_csv,
                output_format="epcontext",
                ep_embed_mode=ep_embed_mode,
                ep_sidecar_dir=ep_sidecar_dir,
            )
            ep_nodes = [n for n in part_model.graph.node if _ep_context.is_litenpu_ep_context_node(n)]
        if not ep_nodes:
            print(f"Error: no EPContext nodes partitioned (fallback_policy={policy}).", file=sys.stderr)
            return 1
        for ep_nd in ep_nodes:
            _ep_context.load_ep_context_from_node(
                ep_nd,
                expected_hw_config=hw_cfg,
                model_dir=ep_sidecar_dir,
                verify_external_sidecars=(ep_sidecar_dir is not None),
            )
        if args.save_partitioned is not None:
            args.save_partitioned.parent.mkdir(parents=True, exist_ok=True)
            onnx.save(part_model, str(args.save_partitioned))

        ep_plugin_path = resolve_ep_plugin_path(args.ep_plugin, plugin_path=args.plugin)
        ep_dev = ensure_plugin_ep_registered(ep_plugin_path)
        uri_label = args.uri or os.environ.get("LITENPU_DEVICE_URI") or "auto"
        model_src: Path | bytes = (
            args.save_partitioned if args.save_partitioned is not None else part_model.SerializeToString()
        )
        sess = create_litenpu_ort_session(
            model_src,
            execution_provider="plugin_ep",
            ep_plugin_path=ep_plugin_path,
            ep_dev=ep_dev,
            device_uri=args.uri,
            engine_mask=args.engine_mask,
            fallback_policy=policy,
            base_dir=ep_sidecar_dir,
            graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        )
        active_nodes = ep_nodes
    else:
        plugin_path = _resolve_plugin_path(args.plugin)
        part_model = partition_onnx_for_litenpu(
            base_model,
            hw_config=hw_cfg,
            fallback_policy=policy,
            device_uri=args.uri if args.embed_uri else None,
            parallel_profile=args.parallel_profile,
            num_cores=args.num_cores,
            hw_dir=args.csr_csv,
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

        if args.uri is not None:
            os.environ["LITENPU_DEVICE_URI"] = args.uri
        uri_label = args.uri or os.environ.get("LITENPU_DEVICE_URI") or "auto"
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess_opts.register_custom_ops_library(str(plugin_path))
        sess = ort.InferenceSession(
            part_model.SerializeToString(),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        active_nodes = custom_nodes

    def _run_sess(out_names_: Sequence[str], feeds_: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        if execution_provider == "plugin_ep" and args.device_iobinding:
            return run_session_with_device_iobinding(sess, ep_dev, out_names_, feeds_)
        return [np.asarray(v) for v in sess.run(list(out_names_), dict(feeds_))]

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
            got = np.asarray(_run_sess([out_name], {in_name: x_one})[0], dtype=np.float32)
            ref = emulate_partitioned_model_reference(
                part_model, {in_name: x_one}, hw_cfg, model_dir=ep_sidecar_dir
            )[0]
            try:
                diff = _max_abs_diff_checked(got, ref)
            except ValueError as exc:
                print(f"[run_ort_litenpu] FAIL sample={idx}: {exc}", file=sys.stderr)
                return 2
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
        if execution_provider == "plugin_ep":
            print(
                f"[run_ort_litenpu] mode=mnist execution_provider=plugin_ep "
                f"iobinding={'device' if args.device_iobinding else 'cpu'} uri={uri_label} "
                f"samples={xs.shape[0]} acc={correct}/{xs.shape[0]} qdq_agree={agree_qdq}/{xs.shape[0]} "
                f"max_abs_diff={max_diff:.9g}"
            )
        else:
            print(
                f"[run_ort_litenpu] mode=mnist uri={uri_label} samples={xs.shape[0]} "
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
            elif et == TensorProto.INT16:
                feeds[vi.name] = rng.integers(-64, 64, size=dims, dtype=np.int16)
            elif et == TensorProto.UINT16:
                feeds[vi.name] = rng.integers(0, 128, size=dims, dtype=np.uint16)
            elif et == TensorProto.INT32:
                feeds[vi.name] = rng.integers(0, 16, size=dims, dtype=np.int32)
            elif et == TensorProto.INT64:
                feeds[vi.name] = rng.integers(0, 16, size=dims, dtype=np.int64)
            elif et == TensorProto.BOOL:
                feeds[vi.name] = rng.integers(0, 2, size=dims, dtype=np.bool_)
            else:
                feeds[vi.name] = rng.uniform(-1.0, 1.0, size=dims).astype(np.float32)

    out_names = [o.name for o in part_model.graph.output]
    got_list = _run_sess(out_names, feeds)
    ref_list = emulate_partitioned_model_reference(part_model, feeds, hw_cfg, model_dir=ep_sidecar_dir)

    max_diff = 0.0
    for out_idx, (got, ref) in enumerate(zip(got_list, ref_list)):
        try:
            diff = _max_abs_diff_checked(got, ref)
        except ValueError as exc:
            print(f"[run_ort_litenpu] FAIL output[{out_idx}]: {exc}", file=sys.stderr)
            return 2
        max_diff = max(max_diff, diff)

    if args.save_io_dir is not None:
        args.save_io_dir.mkdir(parents=True, exist_ok=True)
        for i, vi in enumerate(part_model.graph.input):
            (args.save_io_dir / f"in_{i}.bin").write_bytes(np.ascontiguousarray(feeds[vi.name]).tobytes())
        for i, ref in enumerate(ref_list):
            (args.save_io_dir / f"ref_{i}.bin").write_bytes(np.ascontiguousarray(ref).tobytes())

    if execution_provider == "plugin_ep":
        cpu_nodes = [n.op_type for n in part_model.graph.node if not _ep_context.is_litenpu_ep_context_node(n)]
        print(
            f"[run_ort_litenpu] mode={mode} execution_provider=plugin_ep "
            f"iobinding={'device' if args.device_iobinding else 'cpu'} uri={uri_label} "
            f"ep_context_nodes={len(active_nodes)} cpu_ops={cpu_nodes} max_abs_diff={max_diff:.9g}"
        )
    else:
        cpu_nodes = [n.op_type for n in part_model.graph.node if n.domain != LITENPU_CUSTOM_OP_DOMAIN]
        print(
            f"[run_ort_litenpu] mode={mode} uri={uri_label} custom_ops={len(active_nodes)} "
            f"cpu_ops={cpu_nodes} max_abs_diff={max_diff:.9g}"
        )
    return 0 if max_diff == 0.0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
