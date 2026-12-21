#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared ONNX QDQ/QAT/W4A8 operator & network builders for `LiteNPU` demos, adapters, and tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from litenpu import mnist_demo as _mnist_demo
from litenpu.common import (
    DType,
    HWFeature,
    OpType,
    pack_int4_nibbles,
)

build_and_export_mnist_demo = _mnist_demo.build_and_export_mnist_demo


# Model Specification & Calibration Reader ---------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    """Self-describing parameterized test workload specification."""
    name:                  str
    family:                str
    scale:                 str
    alignment:             str
    quant_mode:            str
    primary_features:      HWFeature
    input_shape:           tuple[int, ...]
    build_fn:              Callable[[Path], onnx.ModelProto | str]
    min_compile_features:  HWFeature = HWFeature.CORE_BASE
    fallback_features:     tuple[HWFeature, ...] = ()
    incompatible_features: tuple[HWFeature, ...] = ()
    expected_hw_ops:       tuple[OpType, ...] = ()
    max_k_chunk_override:  int = 0
    description:           str = ""


class _ListCalibrationReader(CalibrationDataReader):
    """Deterministic `CalibrationDataReader` feeding a list of float32 tensors to `quantize_static`."""

    def __init__(self, input_name: str, samples: list[np.ndarray]):
        self._items = [{input_name: s} for s in samples]
        self._idx   = 0

    def get_next(self):
        if self._idx >= len(self._items):
            return None
        item = self._items[self._idx]
        self._idx += 1
        return item


def quantize_fp32_onnx_static(
    fp32_path: Path | str,
    qdq_path: Path | str,
    input_name: str,
    calib_samples: list[np.ndarray],
    act_qtype: QuantType = QuantType.QInt8,
    weight_qtype: QuantType = QuantType.QInt8,
    per_channel: bool = True,
    activation_symmetric: bool = False,
) -> Path:
    """Run `quant_pre_process(skip_symbolic_shape=True)` + `quantize_static` into `qdq_path`."""
    fp32_p = Path(fp32_path)
    qdq_p  = Path(qdq_path)
    prep_p = qdq_p.with_name(f"{qdq_p.stem}_prep.onnx")
    quant_pre_process(str(fp32_p), str(prep_p), skip_symbolic_shape=True)
    quantize_static(
        model_input         = str(prep_p),
        model_output        = str(qdq_p),
        calibration_data_reader = _ListCalibrationReader(input_name, calib_samples),
        quant_format        = QuantFormat.QDQ,
        activation_type     = act_qtype,
        weight_type         = weight_qtype,
        per_channel         = per_channel,
        extra_options       = {
            "ActivationSymmetric": activation_symmetric,
            "WeightSymmetric":     (weight_qtype == QuantType.QInt8),
        },
    )
    return qdq_p


# Reusable Explicit QDQ / W4A8 ONNX Graph Builder --------------------------------------------------

class OnnxQDQGraphBuilder:
    """Fluent ONNX Opset 21/23 QDQ & W4A8 graph builder avoiding boilerplate across test suites."""

    def __init__(self, graph_name: str, act_dtype: DType = DType.INT8):
        self.graph_name = graph_name
        self.act_dtype  = act_dtype
        self.inits: list[onnx.TensorProto] = []
        self.nodes: list[onnx.NodeProto]   = []
        self._uses_ms_domain = False
        self._uid = 0

    def _next_id(self, prefix: str) -> str:
        self._uid += 1
        return f"{prefix}_{self._uid}"

    @property
    def _np_act_dt(self):
        return np.uint8 if self.act_dtype == DType.UINT8 else np.int8

    @property
    def _default_zp(self) -> int:
        return 128 if self.act_dtype == DType.UINT8 else 0

    def const(self, name: str, val) -> str:
        uid_name = self._next_id(name)
        self.inits.append(numpy_helper.from_array(np.asarray(val), uid_name))
        return uid_name

    def const_dq(
        self,
        prefix: str,
        val_fp32: np.ndarray,
        scale: float,
        zp: int | None = None,
        dtype: DType | None = None,
    ) -> str:
        """Create a statically quantized `DequantizeLinear` constant tensor (e.g. ViT `cls_tok` / `pos_emb`)."""
        dt         = dtype or self.act_dtype
        np_dt      = np.uint8 if dt == DType.UINT8 else np.int8
        qmin, qmax = dt.qmin_qmax
        zp_val     = (128 if dt == DType.UINT8 else 0) if zp is None else int(zp)
        tag        = self._next_id(prefix)
        q_arr      = np.clip(np.rint(np.asarray(val_fp32, dtype=np.float32) / float(scale)) + zp_val, qmin, qmax).astype(np_dt)
        q_n        = self.const(f"{tag}_cq", q_arr)
        s_n        = self.const(f"{tag}_cs", np.float32(scale))
        z_n        = self.const(f"{tag}_cz", np.asarray(zp_val, dtype=np_dt))
        dq_n       = f"{tag}_cdq"
        self.nodes.append(helper.make_node("DequantizeLinear", [q_n, s_n, z_n], [dq_n], name=f"{tag}_cdql"))
        return dq_n

    def qdq(
        self,
        src: str,
        prefix: str,
        scale: float,
        zp: int | None = None,
        dtype: DType | None = None,
    ) -> str:
        dt     = dtype or self.act_dtype
        np_dt  = np.uint8 if dt == DType.UINT8 else np.int8
        zp_val = (128 if dt == DType.UINT8 else 0) if zp is None else int(zp)
        tag    = self._next_id(prefix)
        s_n    = self.const(f"{tag}_s", np.float32(scale))
        z_n    = self.const(f"{tag}_z", np.asarray(zp_val, dtype=np_dt))
        q_n    = f"{tag}_q"
        dq_n   = f"{tag}_dq"
        self.nodes.append(helper.make_node("QuantizeLinear",   [src, s_n, z_n], [q_n],  name=f"{tag}_ql"))
        self.nodes.append(helper.make_node("DequantizeLinear", [q_n, s_n, z_n], [dq_n], name=f"{tag}_dql"))
        return dq_n

    def weight_2d(
        self,
        rng: np.random.Generator,
        prefix: str,
        k_cols: int,
        n_cols: int,
        w_bits: int = 8,
        is_uint: bool = False,
        group_size: int = 0,
        asym_zp: bool = False,
        transposed_nk: bool = False,
    ) -> tuple[str, np.ndarray]:
        """Create a `DequantizeLinear` 2D weight (`[K, N]` or `[N, K]` for `Gemm(transB=1)`)."""
        tag     = self._next_id(prefix)
        w_kn_fp = (rng.standard_normal((k_cols, n_cols)) * 0.16).astype(np.float32)

        if w_bits == 8:
            if is_uint:
                lo   = np.minimum(-0.05, w_kn_fp.min(axis=0))
                hi   = np.maximum(0.05, w_kn_fp.max(axis=0))
                sc_n = np.maximum((hi - lo) / 255.0, 1e-4).astype(np.float32)
                zp_n = (np.clip(np.rint(-lo / sc_n), 0, 255).astype(np.uint8)
                        if asym_zp else np.full((n_cols,), 128, dtype=np.uint8))
                w_q  = np.clip(np.rint(w_kn_fp / sc_n[None, :]) + zp_n[None, :], 0, 255).astype(np.uint8)
            else:
                sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 110.0, 1e-4).astype(np.float32)
                zp_n = (rng.integers(-9, 10, size=(n_cols,), dtype=np.int8)
                        if asym_zp else np.zeros((n_cols,), dtype=np.int8))
                w_q  = np.clip(np.rint(w_kn_fp / sc_n[None, :]) + zp_n[None, :], -127, 127).astype(np.int8)

            arr_q = np.ascontiguousarray(w_q.T if transposed_nk else w_q)
            ax    = 0 if transposed_nk else 1
            wq_n  = self.const(f"{tag}_wq", arr_q)
            ws_n  = self.const(f"{tag}_ws", sc_n)
            wz_n  = self.const(f"{tag}_wz", zp_n)
            wdq   = f"{tag}_wdq"
            self.nodes.append(helper.make_node("DequantizeLinear", [wq_n, ws_n, wz_n], [wdq], axis=ax, name=f"{tag}_dq"))
            return wdq, sc_n

        # 4-bit `INT4` / `UINT4` Opset 21 `DequantizeLinear`.
        if transposed_nk:
            raise ValueError("Use MatMul ([K, N]) for Opset 21 W4 weights.")
        tp_dt = TensorProto.UINT4 if is_uint else TensorProto.INT4
        if group_size > 0:
            n_grps = (k_cols + group_size - 1) // group_size
            sc_gn  = np.zeros((n_grps, n_cols), dtype=np.float32)
            zp_gn  = np.zeros((n_grps, n_cols), dtype=(np.uint8 if is_uint else np.int8))
            w_q    = np.zeros((k_cols, n_cols), dtype=(np.uint8 if is_uint else np.int8))
            for g in range(n_grps):
                k0, k1 = g * group_size, min(k_cols, (g + 1) * group_size)
                blk    = w_kn_fp[k0:k1, :]
                if is_uint:
                    if asym_zp:
                        lo = np.minimum(-1e-3, blk.min(axis=0))
                        hi = np.maximum(1e-3, blk.max(axis=0))
                        sc = np.maximum((hi - lo) / 15.0, 1e-4).astype(np.float32)
                        zp = np.clip(np.rint(-lo / sc), 0, 15).astype(np.uint8)
                    else:
                        sc = np.maximum(np.max(np.abs(blk), axis=0) / 7.0, 1e-4).astype(np.float32)
                        zp = np.full((n_cols,), 8, dtype=np.uint8)
                    q_blk = np.clip(np.rint(blk / sc[None, :]) + zp[None, :], 0, 15).astype(np.uint8)
                else:
                    if asym_zp:
                        lo = np.minimum(-1e-3, blk.min(axis=0))
                        hi = np.maximum(1e-3, blk.max(axis=0))
                        sc = np.maximum((hi - lo) / 15.0, 1e-4).astype(np.float32)
                        zp = np.clip(np.rint(-lo / sc) - 8, -8, 7).astype(np.int8)
                    else:
                        sc = np.maximum(np.max(np.abs(blk), axis=0) / 7.0, 1e-4).astype(np.float32)
                        zp = np.zeros((n_cols,), dtype=np.int8)
                    q_blk = np.clip(np.rint(blk / sc[None, :]) + zp[None, :], -8, 7).astype(np.int8)
                sc_gn[g]    = sc
                zp_gn[g]    = zp
                w_q[k0:k1]  = q_blk

            wq_n, ws_n, wz_n = f"{tag}_wq", self.const(f"{tag}_ws", sc_gn), f"{tag}_wz"
            self.inits.extend([
                helper.make_tensor(wq_n, tp_dt, [k_cols, n_cols], w_q.flatten().tolist()),
                helper.make_tensor(wz_n, tp_dt, [n_grps, n_cols], zp_gn.flatten().tolist()),
            ])
            wdq = f"{tag}_wdq"
            self.nodes.append(
                helper.make_node("DequantizeLinear", [wq_n, ws_n, wz_n], [wdq], axis=0, block_size=group_size, name=f"{tag}_dq")
            )
            return wdq, sc_gn.mean(axis=0)

        if is_uint:
            if asym_zp:
                lo   = np.minimum(-1e-3, w_kn_fp.min(axis=0))
                hi   = np.maximum(1e-3, w_kn_fp.max(axis=0))
                sc_n = np.maximum((hi - lo) / 15.0, 1e-4).astype(np.float32)
                zp_n = np.clip(np.rint(-lo / sc_n), 0, 15).astype(np.uint8)
            else:
                sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 7.0, 1e-4).astype(np.float32)
                zp_n = np.full((n_cols,), 8, dtype=np.uint8)
            w_q = np.clip(np.rint(w_kn_fp / sc_n[None, :]) + zp_n[None, :], 0, 15).astype(np.uint8)
        else:
            if asym_zp:
                lo   = np.minimum(-1e-3, w_kn_fp.min(axis=0))
                hi   = np.maximum(1e-3, w_kn_fp.max(axis=0))
                sc_n = np.maximum((hi - lo) / 15.0, 1e-4).astype(np.float32)
                zp_n = np.clip(np.rint(-lo / sc_n) - 8, -8, 7).astype(np.int8)
            else:
                sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 7.0, 1e-4).astype(np.float32)
                zp_n = np.zeros((n_cols,), dtype=np.int8)
            w_q = np.clip(np.rint(w_kn_fp / sc_n[None, :]) + zp_n[None, :], -8, 7).astype(np.int8)

        wq_n, ws_n, wz_n = f"{tag}_wq", self.const(f"{tag}_ws", sc_n), f"{tag}_wz"
        self.inits.extend([
            helper.make_tensor(wq_n, tp_dt, [k_cols, n_cols], w_q.flatten().tolist()),
            helper.make_tensor(wz_n, tp_dt, [n_cols], zp_n.flatten().tolist()),
        ])
        wdq = f"{tag}_wdq"
        self.nodes.append(helper.make_node("DequantizeLinear", [wq_n, ws_n, wz_n], [wdq], axis=1, name=f"{tag}_dq"))
        return wdq, sc_n

    def weight_conv_4d(
        self,
        rng: np.random.Generator,
        prefix: str,
        out_c: int,
        in_c_per_group: int,
        kh: int,
        kw: int,
        w_bits: int = 8,
        is_uint: bool = False,
        group_size: int = 0,
        asym_zp: bool = False,
        quant_axis: int = 0,
    ) -> tuple[str, np.ndarray]:
        """Create a `DequantizeLinear` 4D `[O, I/g, KH, KW]` (or `[I, O/g, KH, KW]` Deconv) weight."""
        tag = self._next_id(prefix)
        w_fp = (rng.standard_normal((out_c, in_c_per_group, kh, kw)) * 0.14).astype(np.float32)

        if w_bits == 8:
            ch_len = in_c_per_group if quant_axis == 1 else out_c
            red_ax = (0, 2, 3) if quant_axis == 1 else (1, 2, 3)
            bcast  = (None, slice(None), None, None) if quant_axis == 1 else (slice(None), None, None, None)
            if is_uint:
                lo = np.minimum(-0.04, w_fp.min(axis=red_ax))
                hi = np.maximum(0.04, w_fp.max(axis=red_ax))
                sc = np.maximum((hi - lo) / 255.0, 1e-4).astype(np.float32)
                zp = (np.clip(np.rint(-lo / sc), 0, 255).astype(np.uint8)
                      if asym_zp else np.full((ch_len,), 128, dtype=np.uint8))
                wq = np.clip(np.rint(w_fp / sc[bcast]) + zp[bcast], 0, 255).astype(np.uint8)
            else:
                sc = np.maximum(np.max(np.abs(w_fp), axis=red_ax) / 100.0, 1e-4).astype(np.float32)
                zp = (rng.integers(-8, 9, size=(ch_len,), dtype=np.int8)
                      if asym_zp else np.zeros((ch_len,), dtype=np.int8))
                wq = np.clip(np.rint(w_fp / sc[bcast]) + zp[bcast], -127, 127).astype(np.int8)

            wq_n = self.const(f"{tag}_wq", wq)
            ws_n = self.const(f"{tag}_ws", sc)
            wz_n = self.const(f"{tag}_wz", zp)
            wdq  = f"{tag}_wdq"
            self.nodes.append(
                helper.make_node("DequantizeLinear", [wq_n, ws_n, wz_n], [wdq], axis=quant_axis, name=f"{tag}_dq")
            )
            return wdq, sc

        tp_dt = TensorProto.UINT4 if is_uint else TensorProto.INT4
        if group_size > 0:
            n_blk = in_c_per_group // group_size
            sc_4d = np.zeros((out_c, n_blk, kh, kw), dtype=np.float32)
            zp_4d = np.zeros((out_c, n_blk, kh, kw), dtype=(np.uint8 if is_uint else np.int8))
            wq    = np.zeros((out_c, in_c_per_group, kh, kw), dtype=(np.uint8 if is_uint else np.int8))
            for b in range(n_blk):
                c0, c1 = b * group_size, (b + 1) * group_size
                sub    = w_fp[:, c0:c1, :, :]
                if is_uint:
                    lo = np.minimum(-1e-3, sub.min(axis=1))
                    hi = np.maximum(1e-3, sub.max(axis=1))
                    sc = np.maximum((hi - lo) / 15.0, 1e-4).astype(np.float32)
                    zp = np.clip(np.rint(-lo / sc), 0, 15).astype(np.uint8)
                    qs = np.clip(np.rint(sub / sc[:, None, :, :]) + zp[:, None, :, :], 0, 15).astype(np.uint8)
                else:
                    sc = np.maximum(np.max(np.abs(sub), axis=1) / 7.0, 1e-4).astype(np.float32)
                    zp = np.zeros((out_c, kh, kw), dtype=np.int8)
                    qs = np.clip(np.rint(sub / sc[:, None, :, :]), -8, 7).astype(np.int8)
                sc_4d[:, b, :, :]  = sc
                zp_4d[:, b, :, :]  = zp
                wq[:, c0:c1, :, :] = qs

            wq_n, ws_n, wz_n = f"{tag}_wq", self.const(f"{tag}_ws", sc_4d), f"{tag}_wz"
            self.inits.extend([
                helper.make_tensor(wq_n, tp_dt, [out_c, in_c_per_group, kh, kw], wq.flatten().tolist()),
                helper.make_tensor(wz_n, tp_dt, [out_c, n_blk, kh, kw], zp_4d.flatten().tolist()),
            ])
            wdq = f"{tag}_wdq"
            self.nodes.append(
                helper.make_node("DequantizeLinear", [wq_n, ws_n, wz_n], [wdq], axis=1, block_size=group_size, name=f"{tag}_dq")
            )
            return wdq, sc_4d.mean(axis=(1, 2, 3))

        flat_oc = w_fp.reshape(out_c, -1)
        if is_uint:
            lo   = np.minimum(-1e-3, flat_oc.min(axis=1))
            hi   = np.maximum(1e-3, flat_oc.max(axis=1))
            sc_1 = np.maximum((hi - lo) / 15.0, 1e-4).astype(np.float32)
            zp_1 = np.clip(np.rint(-lo / sc_1), 0, 15).astype(np.uint8)
            wq   = np.clip(np.rint(w_fp / sc_1[:, None, None, None]) + zp_1[:, None, None, None], 0, 15).astype(np.uint8)
        else:
            sc_1 = np.maximum(np.max(np.abs(flat_oc), axis=1) / 7.0, 1e-4).astype(np.float32)
            zp_1 = np.zeros((out_c,), dtype=np.int8)
            wq   = np.clip(np.rint(w_fp / sc_1[:, None, None, None]), -8, 7).astype(np.int8)

        wq_n, ws_n, wz_n = f"{tag}_wq", self.const(f"{tag}_ws", sc_1), f"{tag}_wz"
        self.inits.extend([
            helper.make_tensor(wq_n, tp_dt, [out_c, in_c_per_group, kh, kw], wq.flatten().tolist()),
            helper.make_tensor(wz_n, tp_dt, [out_c], zp_1.flatten().tolist()),
        ])
        wdq = f"{tag}_wdq"
        self.nodes.append(
            helper.make_node("DequantizeLinear", [wq_n, ws_n, wz_n], [wdq], axis=quant_axis, name=f"{tag}_dq")
        )
        return wdq, sc_1

    def bias_dq(self, rng: np.random.Generator, prefix: str, channels: int, in_scale: float, w_scale: np.ndarray) -> str:
        tag   = self._next_id(prefix)
        b_i32 = rng.integers(-60, 61, size=(channels,), dtype=np.int32)
        bs    = (np.float64(in_scale) * np.asarray(w_scale, dtype=np.float64)).astype(np.float32)
        bq_n  = self.const(f"{tag}_bq", b_i32)
        bs_n  = self.const(f"{tag}_bs", bs)
        bz_n  = self.const(f"{tag}_bz", np.zeros((channels,), dtype=np.int32))
        bdq   = f"{tag}_bdq"
        kw    = {"axis": 0} if bs.ndim == 1 else {}
        self.nodes.append(helper.make_node("DequantizeLinear", [bq_n, bs_n, bz_n], [bdq], name=f"{tag}_bdql", **kw))
        return bdq

    def conv2d(
        self,
        rng: np.random.Generator,
        src: str,
        prefix: str,
        in_c: int,
        out_c: int,
        kh: int = 3,
        kw: int = 3,
        stride: int = 1,
        pad: int = 1,
        dilation: int = 1,
        groups: int = 1,
        in_scale: float = 0.03,
        out_scale: float = 0.035,
        out_zp: int | None = None,
        act: str | None = "relu",
        w_bits: int = 8,
        is_uint_w: bool = False,
        group_size: int = 0,
        asym_w_zp: bool = False,
    ) -> str:
        tag = self._next_id(prefix)
        wdq, w_sc = self.weight_conv_4d(
            rng, f"{tag}_w", out_c, in_c // groups, kh, kw,
            w_bits=w_bits, is_uint=is_uint_w, group_size=group_size, asym_zp=asym_w_zp,
        )
        bdq = self.bias_dq(rng, f"{tag}_b", out_c, in_scale, w_sc)
        raw = f"{tag}_raw"
        self.nodes.append(
            helper.make_node(
                "Conv", [src, wdq, bdq], [raw],
                kernel_shape=[kh, kw], strides=[stride, stride],
                pads=[pad, pad, pad, pad], dilations=[dilation, dilation],
                group=groups, name=tag,
            )
        )
        return self.apply_act_qdq(raw, tag, out_scale, out_zp, act)

    def linear(
        self,
        rng: np.random.Generator,
        src: str,
        prefix: str,
        k_cols: int,
        n_cols: int,
        in_scale: float = 0.035,
        out_scale: float = 0.045,
        out_zp: int | None = None,
        act: str | None = None,
        w_bits: int = 8,
        is_uint_w: bool = False,
        group_size: int = 0,
        asym_w_zp: bool = False,
        use_gemm_transb: bool = False,
    ) -> str:
        tag = self._next_id(prefix)
        if use_gemm_transb and w_bits == 8:
            wdq, w_sc = self.weight_2d(
                rng, f"{tag}_w", k_cols, n_cols,
                w_bits=8, is_uint=is_uint_w, asym_zp=asym_w_zp, transposed_nk=True,
            )
            bdq = self.bias_dq(rng, f"{tag}_b", n_cols, in_scale, w_sc)
            raw = f"{tag}_raw"
            self.nodes.append(helper.make_node("Gemm", [src, wdq, bdq], [raw], transB=1, name=tag))
        else:
            wdq, _ = self.weight_2d(
                rng, f"{tag}_w", k_cols, n_cols,
                w_bits=w_bits, is_uint=is_uint_w, group_size=group_size, asym_zp=asym_w_zp,
            )
            mm_out = f"{tag}_mm"
            b_n    = self.const(f"{tag}_bfp", (rng.standard_normal((n_cols,)) * 0.04).astype(np.float32))
            raw    = f"{tag}_raw"
            self.nodes.append(helper.make_node("MatMul", [src, wdq], [mm_out], name=f"{tag}_mm"))
            self.nodes.append(helper.make_node("Add", [mm_out, b_n], [raw], name=f"{tag}_add"))
        return self.apply_act_qdq(raw, tag, out_scale, out_zp, act)

    def matmul_nbits(
        self,
        rng: np.random.Generator,
        src: str,
        prefix: str,
        k_cols: int,
        n_cols: int,
        block_size: int = 16,
        with_explicit_zp: bool = True,
        out_scale: float = 0.055,
        out_zp: int | None = None,
        act: str | None = None,
    ) -> str:
        """Append a `com.microsoft::MatMulNBits` (`bits=4`) projection."""
        self._uses_ms_domain = True
        tag      = self._next_id(prefix)
        n_blocks = (k_cols + block_size - 1) // block_size
        w_pad_k  = n_blocks * block_size
        w_u4     = np.full((n_cols, w_pad_k), 8, dtype=np.uint8)
        w_u4[:, :k_cols] = rng.integers(1, 15, size=(n_cols, k_cols), dtype=np.uint8)
        scales   = rng.uniform(0.01, 0.04, size=(n_cols, n_blocks)).astype(np.float32)

        mm_inputs: list[str]
        if with_explicit_zp:
            zp_u4 = rng.integers(4, 12, size=(n_cols, n_blocks), dtype=np.uint8)
            if k_cols < w_pad_k:
                w_u4[:, k_cols:] = zp_u4[:, -1:]
            b_pack = pack_int4_nibbles(w_u4.reshape(n_cols, n_blocks, block_size), is_uint4=True)
            z_pack = pack_int4_nibbles(zp_u4, is_uint4=True)
            mm_inputs = [
                src,
                self.const(f"{tag}_B", b_pack),
                self.const(f"{tag}_sc", scales),
                self.const(f"{tag}_zp", z_pack),
            ]
        else:
            b_pack = pack_int4_nibbles(w_u4.reshape(n_cols, n_blocks, block_size), is_uint4=True)
            mm_inputs = [
                src,
                self.const(f"{tag}_B", b_pack),
                self.const(f"{tag}_sc", scales),
                "",
            ]

        mm_inputs.append("")  # g_idx
        mm_inputs.append(self.const(f"{tag}_bias", rng.uniform(-0.15, 0.15, size=(n_cols,)).astype(np.float32)))
        raw = f"{tag}_raw"
        self.nodes.append(
            helper.make_node(
                "MatMulNBits", mm_inputs, [raw],
                domain="com.microsoft", K=k_cols, N=n_cols, bits=4, block_size=block_size, name=tag,
            )
        )
        return self.apply_act_qdq(raw, tag, out_scale, out_zp, act)

    def apply_act_qdq(
        self,
        raw: str,
        prefix: str,
        out_scale: float,
        out_zp: int | None = None,
        act: str | None = None,
    ) -> str:
        act_key = (act or "").strip().lower()
        if not act_key or act_key == "none":
            return self.qdq(raw, prefix, out_scale, out_zp)
        if act_key == "relu":
            r_out = f"{prefix}_relu"
            self.nodes.append(helper.make_node("Relu", [raw], [r_out], name=r_out))
            zp_r = 0 if self.act_dtype == DType.UINT8 else (-128 if out_zp is None else out_zp)
            return self.qdq(r_out, prefix, out_scale, zp_r)
        if act_key == "silu":
            mid_dq = self.qdq(raw, f"{prefix}_pre", out_scale, out_zp)
            sig_r  = f"{prefix}_sig_raw"
            self.nodes.append(helper.make_node("Sigmoid", [mid_dq], [sig_r], name=sig_r))
            sig_zp = 0 if self.act_dtype == DType.UINT8 else -128
            sig_dq = self.qdq(sig_r, f"{prefix}_sig", 1.0 / 256.0, sig_zp)
            mul_r  = f"{prefix}_silu_raw"
            self.nodes.append(helper.make_node("Mul", [mid_dq, sig_dq], [mul_r], name=mul_r))
            return self.qdq(mul_r, f"{prefix}_silu", out_scale, out_zp)
        if act_key == "hardswish":
            mid_dq = self.qdq(raw, f"{prefix}_pre", out_scale, out_zp)
            hs_r   = f"{prefix}_hs_raw"
            self.nodes.append(helper.make_node("HardSwish", [mid_dq], [hs_r], name=hs_r))
            return self.qdq(hs_r, f"{prefix}_hs", out_scale, out_zp)
        if act_key in ("gelu", "tanh", "sigmoid"):
            op_map = {"gelu": "Gelu", "tanh": "Tanh", "sigmoid": "Sigmoid"}
            mid_dq = self.qdq(raw, f"{prefix}_pre", out_scale, out_zp)
            u_r    = f"{prefix}_{act_key}_raw"
            self.nodes.append(helper.make_node(op_map[act_key], [mid_dq], [u_r], name=u_r))
            u_sc   = (1.0 / 256.0) if act_key == "sigmoid" else ((1.0 / 128.0) if act_key == "tanh" else out_scale)
            u_zp   = (0 if self.act_dtype == DType.UINT8 else -128) if act_key == "sigmoid" else out_zp
            return self.qdq(u_r, f"{prefix}_{act_key}", u_sc, u_zp)
        raise ValueError(f"Unsupported activation {act!r}.")

    def layernorm(self, rng: np.random.Generator, src: str, prefix: str, dim: int, out_scale: float = 0.035) -> str:
        tag = self._next_id(prefix)
        g_n = self.const(f"{tag}_g", rng.uniform(0.8, 1.2, size=(dim,)).astype(np.float32))
        b_n = self.const(f"{tag}_b", rng.uniform(-0.1, 0.1, size=(dim,)).astype(np.float32))
        raw = f"{tag}_raw"
        self.nodes.append(helper.make_node("LayerNormalization", [src, g_n, b_n], [raw], axis=-1, epsilon=1e-5, name=tag))
        return self.qdq(raw, tag, out_scale)

    def rmsnorm(self, rng: np.random.Generator, src: str, prefix: str, dim: int, out_scale: float = 0.035) -> str:
        tag = self._next_id(prefix)
        g_n = self.const(f"{tag}_g", rng.uniform(0.85, 1.2, size=(dim,)).astype(np.float32))
        raw = f"{tag}_raw"
        self.nodes.append(helper.make_node("RMSNormalization", [src, g_n], [raw], axis=-1, epsilon=1e-5, name=tag))
        return self.qdq(raw, tag, out_scale)

    def mhsa_block(
        self,
        rng: np.random.Generator,
        src: str,
        prefix: str,
        seq_len: int,
        d_model: int,
        num_heads: int,
        w_bits: int = 8,
        use_matmul_nbits: bool = False,
        group_size: int = 16,
        causal: bool = False,
        causal_base: int = 1,
    ) -> str:
        """Append a quantized Multi-Head Self-Attention (`Q/K/V -> SWAP_MID -> BMM -> [CausalMask] -> Softmax -> BMM -> OutProj`)."""
        tag      = self._next_id(prefix)
        head_dim = d_model // num_heads

        def _proj(in_t: str, p_name: str) -> str:
            if use_matmul_nbits:
                return self.matmul_nbits(rng, in_t, p_name, d_model, d_model, block_size=group_size, out_scale=0.04)
            return self.linear(rng, in_t, p_name, d_model, d_model, out_scale=0.04, w_bits=w_bits, group_size=group_size if w_bits == 4 else 0)

        q_dq = _proj(src, f"{tag}_q")
        k_dq = _proj(src, f"{tag}_k")
        v_dq = _proj(src, f"{tag}_v")

        sh_4d = self.const(f"{tag}_sh4d", np.array([1, seq_len, num_heads, head_dim], dtype=np.int64))
        sh_3d = self.const(f"{tag}_sh3d", np.array([1, seq_len, d_model], dtype=np.int64))

        for sub, t_in in (("q", q_dq), ("k", k_dq), ("v", v_dq)):
            self.nodes.extend([
                helper.make_node("Reshape",   [t_in, sh_4d], [f"{tag}_{sub}4"], name=f"{tag}_{sub}_rsh"),
                helper.make_node("Transpose", [f"{tag}_{sub}4"], [f"{tag}_{sub}h"], perm=[0, 2, 1, 3], name=f"{tag}_{sub}_tr"),
            ])

        self.nodes.extend([
            helper.make_node("Transpose", [f"{tag}_kh"], [f"{tag}_kht"], perm=[0, 1, 3, 2], name=f"{tag}_kt"),
            helper.make_node("MatMul",    [f"{tag}_qh", f"{tag}_kht"], [f"{tag}_qk_raw"], name=f"{tag}_qk"),
        ])
        sc_inv = self.const(f"{tag}_inv_sqrt", np.float32(1.0 / np.sqrt(float(head_dim))))
        self.nodes.append(helper.make_node("Mul", [f"{tag}_qk_raw", sc_inv], [f"{tag}_qk_sc"], name=f"{tag}_qk_mul"))
        qk_dq = self.qdq(f"{tag}_qk_sc", f"{tag}_qk", 0.06)

        sm_in = qk_dq
        if causal:
            c_b    = max(1, int(causal_base))
            mask_m = np.zeros((1, 1, seq_len, seq_len), dtype=np.float32)
            for r in range(seq_len):
                rv = min(seq_len, c_b + r)
                if rv < seq_len:
                    mask_m[:, :, r, rv:] = -1.0e9
            m_name = self.const(f"{tag}_cmask", mask_m)
            sm_in  = f"{tag}_qk_masked"
            self.nodes.append(helper.make_node("Add", [qk_dq, m_name], [sm_in], name=f"{tag}_cmask_add"))

        self.nodes.append(helper.make_node("Softmax", [sm_in], [f"{tag}_sm_raw"], axis=-1, name=f"{tag}_sm"))
        sm_zp = 0 if self.act_dtype == DType.UINT8 else -128
        sm_dq = self.qdq(f"{tag}_sm_raw", f"{tag}_sm", 1.0 / 256.0, sm_zp)

        self.nodes.append(helper.make_node("MatMul", [sm_dq, f"{tag}_vh"], [f"{tag}_ctx_raw"], name=f"{tag}_av"))
        ctx_dq = self.qdq(f"{tag}_ctx_raw", f"{tag}_ctx", 0.04)

        self.nodes.extend([
            helper.make_node("Transpose", [ctx_dq], [f"{tag}_ctx_sw"], perm=[0, 2, 1, 3], name=f"{tag}_ctx_tr"),
            helper.make_node("Reshape",   [f"{tag}_ctx_sw", sh_3d], [f"{tag}_ctx_3d"], name=f"{tag}_ctx_rsh"),
        ])
        return _proj(f"{tag}_ctx_3d", f"{tag}_out")

    def embedding_gather(
        self,
        rng: np.random.Generator,
        idx_input: str,
        prefix: str,
        vocab_size: int,
        emb_dim: int,
        scale: float = 0.035,
        zp: int | None = None,
    ) -> str:
        """Append a quantized `DequantizeLinear(W_emb) -> Gather(axis=0, idx_input) -> QDQ` embedding lookup."""
        tag    = self._next_id(prefix)
        tbl_fp = (rng.standard_normal((vocab_size, emb_dim)) * 0.25).astype(np.float32)
        tbl_dq = self.const_dq(f"{tag}_tbl", tbl_fp, scale, zp, self.act_dtype)
        raw    = f"{tag}_raw"
        self.nodes.append(helper.make_node("Gather", [tbl_dq, idx_input], [raw], axis=0, name=tag))
        return self.qdq(raw, tag, scale, zp, self.act_dtype)

    def finalize_with_elem_types(
        self,
        input_name: str,
        input_shape: tuple[int, ...],
        input_elem_type: int,
        output_src: str,
        output_shape: tuple[int, ...],
        output_name: str = "Y",
        output_elem_type: int = TensorProto.FLOAT,
    ) -> onnx.ModelProto:
        self.nodes.append(helper.make_node("Identity", [output_src], [output_name], name=f"{self.graph_name}_out_id"))
        opsets = [helper.make_opsetid("", 23)]
        if self._uses_ms_domain:
            opsets.append(helper.make_opsetid("com.microsoft", 1))
        graph = helper.make_graph(
            self.nodes,
            self.graph_name,
            [helper.make_tensor_value_info(input_name, input_elem_type, list(input_shape))],
            [helper.make_tensor_value_info(output_name, output_elem_type, list(output_shape))],
            self.inits,
        )
        model = helper.make_model(graph, opset_imports=opsets)
        model.ir_version = 10
        return model

    def finalize(self, input_name: str, input_shape: tuple[int, ...], output_src: str, output_shape: tuple[int, ...], output_name: str = "Y") -> onnx.ModelProto:
        self.nodes.append(helper.make_node("Identity", [output_src], [output_name], name=f"{self.graph_name}_out_id"))
        opsets = [helper.make_opsetid("", 23)]
        if self._uses_ms_domain:
            opsets.append(helper.make_opsetid("com.microsoft", 1))
        graph = helper.make_graph(
            self.nodes,
            self.graph_name,
            [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, list(input_shape))],
            [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, list(output_shape))],
            self.inits,
        )
        model = helper.make_model(graph, opset_imports=opsets)
        model.ir_version = 10
        return model


# Public Parameterized Builders ---------------------------------------------------------------------

def build_parametric_gemm_onnx(
    *,
    m_rows: int = 16,
    k_cols: int = 16,
    n_cols: int = 16,
    hidden_dim: int = 0,
    act_dtype: DType = DType.INT8,
    w_bits: int = 8,
    is_uint_w: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    use_matmul_nbits: bool = False,
    act: str | None = "relu",
    seed: int = 1001,
) -> onnx.ModelProto:
    """Build a 1- or 2-layer parameterized GEMM/MatMul ONNX model across aligned or odd dimensions."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder(f"param_gemm_m{m_rows}_k{k_cols}_n{n_cols}", act_dtype=act_dtype)
    in_shp  = (1, k_cols) if m_rows == 1 and w_bits == 8 and not use_matmul_nbits else (1, m_rows, k_cols)
    out_shp = (1, n_cols) if len(in_shp) == 2 else (1, m_rows, n_cols)

    x_dq = b.qdq("X", "in", 0.03, 124 if act_dtype == DType.UINT8 else -6)
    cur  = x_dq
    cur_k = k_cols
    if hidden_dim > 0:
        if use_matmul_nbits:
            cur = b.matmul_nbits(rng, cur, "fc0", cur_k, hidden_dim, block_size=max(16, group_size or 16), act=act)
        else:
            cur = b.linear(
                rng, cur, "fc0", cur_k, hidden_dim, act=act,
                w_bits=w_bits, is_uint_w=is_uint_w, group_size=group_size, asym_w_zp=asym_w_zp,
                use_gemm_transb=(len(in_shp) == 2 and w_bits == 8),
            )
        cur_k = hidden_dim

    if use_matmul_nbits:
        out = b.matmul_nbits(rng, cur, "fc_out", cur_k, n_cols, block_size=max(16, group_size or 16), act=None)
    else:
        out = b.linear(
            rng, cur, "fc_out", cur_k, n_cols, act=None,
            w_bits=w_bits, is_uint_w=is_uint_w, group_size=group_size, asym_w_zp=asym_w_zp,
            use_gemm_transb=(len(in_shp) == 2 and w_bits == 8),
        )
    return b.finalize("X", in_shp, out, out_shp)


def build_parametric_pointwise_dma_onnx(
    *,
    in_c: int = 3,
    in_h: int = 4,
    in_w: int = 4,
    mid_c: int = 12,
    out_classes: int = 6,
    act_dtype: DType = DType.INT8,
    seed: int = 1101,
) -> onnx.ModelProto:
    """Build a multi-branch CNN/Pointwise/DMA2D graph (`STRIDED_OUT/IN`, `FUSED_LUT`, SE `BROADCAST_IN2`, `Resize`, `Slice`, `Concat`, `Pad`, `Softmax`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("param_pointwise_dma", act_dtype=act_dtype)
    x0  = b.qdq("X", "in", 0.025, 122 if act_dtype == DType.UINT8 else -5)

    # Conv0 (in_c -> mid_c, e.g. 12 < 16 -> STRIDED_OUT) + SiLU FUSED_LUT -> 1x1 Conv (mid_c -> 16, STRIDED_IN)
    c0  = b.conv2d(rng, x0, "c0", in_c, mid_c, kh=3, kw=3, pad=1, act="silu")
    c1  = b.conv2d(rng, c0, "c1", mid_c, 16, kh=1, kw=1, pad=0, act=None)
    cg  = b.conv2d(rng, c1, "cg", 16, 16, kh=3, kw=3, pad=1, groups=2, act="hardswish")

    # SE-Block (`GAP -> 1x1(16->8) -> Relu -> 1x1(8->16) -> Sigmoid -> Broadcast Mul + Residual Add`)
    b.nodes.append(helper.make_node("GlobalAveragePool", [cg], ["se_gap_r"], name="se_gap"))
    se_gap = b.qdq("se_gap_r", "se_gap", 0.03)
    se1    = b.conv2d(rng, se_gap, "se1", 16, 8, kh=1, kw=1, pad=0, act="relu")
    se2    = b.conv2d(rng, se1, "se2", 8, 16, kh=1, kw=1, pad=0, act="sigmoid")
    b.nodes.append(helper.make_node("Mul", [cg, se2], ["se_mul_r"], name="se_mul"))
    se_mul = b.qdq("se_mul_r", "se_mul", 0.03)
    b.nodes.append(helper.make_node("Add", [c1, se_mul], ["res_r"], name="se_res"))
    res_dq = b.qdq("res_r", "se_res", 0.035)

    # ResizeNearest 2x2 -> Slice [0:8]/[8:16] -> Tanh -> Concat -> Pad -> Dilated Conv -> GAP -> Gemm -> Softmax
    roi_n = b.const("roi", np.array([], dtype=np.float32))
    sc_n  = b.const("scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    b.nodes.append(helper.make_node("Resize", [res_dq, roi_n, sc_n], ["rsz"], mode="nearest", name="rsz2x"))

    b.nodes.extend([
        helper.make_node("Slice", ["rsz", b.const("s0", [0]), b.const("e0", [8]),  b.const("ax0", [1])], ["sl0"], name="sl0"),
        helper.make_node("Slice", ["rsz", b.const("s1", [8]), b.const("e1", [16]), b.const("ax1", [1])], ["sl1"], name="sl1"),
        helper.make_node("Tanh", ["sl0"], ["sl0_th_r"], name="sl0_th"),
    ])
    sl0_dq = b.qdq("sl0_th_r", "sl0_th", 1.0 / 128.0)
    b.nodes.append(helper.make_node("Concat", [sl0_dq, "sl1"], ["cat_r"], axis=1, name="cat"))
    cat_dq = b.qdq("cat_r", "cat", 0.035)

    b.nodes.append(helper.make_node("Pad", [cat_dq, b.const("pads", [0, 0, 1, 1, 0, 0, 1, 1])], ["pad_o"], mode="constant", name="pad2d"))
    cdil = b.conv2d(rng, "pad_o", "cdil", 16, 16, kh=3, kw=3, pad=1, dilation=2, act="relu")
    b.nodes.append(helper.make_node("GlobalAveragePool", [cdil], ["gap_r"], name="head_gap"))
    gap_dq = b.qdq("gap_r", "head_gap", 0.035)
    b.nodes.append(helper.make_node("Flatten", [gap_dq], ["flat"], axis=1, name="head_flat"))
    logits = b.linear(rng, "flat", "head_fc", 16, out_classes, use_gemm_transb=True)
    b.nodes.append(helper.make_node("Softmax", [logits], ["prob_r"], axis=1, name="head_sm"))
    prob_zp = 0 if act_dtype == DType.UINT8 else -128
    prob_dq = b.qdq("prob_r", "prob", 1.0 / 256.0, prob_zp)
    return b.finalize("X", (1, in_c, in_h, in_w), prob_dq, (1, out_classes))


def build_parametric_spatial2d_onnx(
    *,
    in_c: int = 3,
    in_h: int = 16,
    in_w: int = 16,
    dw_c: int = 32,
    dil_c: int = 24,
    out_classes: int = 8,
    act_dtype: DType = DType.INT8,
    seed: int = 1201,
) -> onnx.ModelProto:
    """Build a `SPATIAL2D` model exercising `C=3` stem `SPATIAL_IM2COL`, asym `DWConv`, dilated Conv (`C=24`), `MaxPool`, `AvgPool(count_include_pad=0/1)` & `GAP`."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("param_spatial2d", act_dtype=act_dtype)
    x0  = b.qdq("X", "in", 0.02, 120 if act_dtype == DType.UINT8 else -5)

    stem = b.conv2d(rng, x0, "stem", in_c, 16, kh=3, kw=3, stride=2, pad=1, act="hardswish")
    exp  = b.conv2d(rng, stem, "exp", 16, dw_c, kh=1, kw=1, pad=0, act="relu")
    dw   = b.conv2d(rng, exp, "dw", dw_c, dw_c, kh=3, kw=3, pad=1, groups=dw_c, asym_w_zp=True, act="silu")
    prj  = b.conv2d(rng, dw, "prj", dw_c, 16, kh=1, kw=1, pad=0, act=None)
    b.nodes.append(helper.make_node("Add", [stem, prj], ["res_r"], name="ir_add"))
    res  = b.qdq("res_r", "ir_res", 0.032)

    dil  = b.conv2d(rng, res, "dil", 16, dil_c, kh=3, kw=3, pad=2, dilation=2, act=None)
    b.nodes.append(helper.make_node("MaxPool", [dil], ["mp_r"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], name="mp"))
    mp   = b.qdq("mp_r", "mp", 0.032)
    b.nodes.append(helper.make_node("AveragePool", [mp], ["ap0_r"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], count_include_pad=0, name="ap0"))
    ap0  = b.qdq("ap0_r", "ap0", 0.030)
    b.nodes.append(helper.make_node("AveragePool", [ap0], ["ap1_r"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], count_include_pad=1, name="ap1"))
    ap1  = b.qdq("ap1_r", "ap1", 0.030)
    b.nodes.append(helper.make_node("GlobalAveragePool", [ap1], ["gap_r"], name="gap"))
    gap  = b.qdq("gap_r", "gap", 0.028)
    b.nodes.append(helper.make_node("Flatten", [gap], ["flat"], axis=1, name="flat"))
    out  = b.linear(rng, "flat", "fc", dil_c, out_classes, use_gemm_transb=True)
    return b.finalize("X", (1, in_c, in_h, in_w), out, (1, out_classes))


def build_parametric_deconv_onnx(seed: int = 1251) -> onnx.ModelProto:
    """Build a `ConvTranspose2D` upsampling block (stride-2 sub-pixel interleave, `output_padding=[1,1]`, stride-1 flipped `SPATIAL_IM2COL`, and `group=2`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("param_deconv_upsample", act_dtype=DType.UINT8)
    x0  = b.qdq("X", "in", 0.025, 128, DType.UINT8)

    # 1. Stride-2 4x4 ConvTranspose (4x4x16 -> 8x8x16, UINT8 + asym w_zp + SiLU)
    wdq1, sc1 = b.weight_conv_4d(rng, "dc1_w", 16, 16, 4, 4, w_bits=8, is_uint=True, asym_zp=True, quant_axis=1)
    bdq1      = b.bias_dq(rng, "dc1_b", 16, 0.025, sc1)
    b.nodes.append(helper.make_node("ConvTranspose", [x0, wdq1, bdq1], ["dc1_r"], kernel_shape=[4, 4], strides=[2, 2], pads=[1, 1, 1, 1], name="dc1"))
    dc1 = b.apply_act_qdq("dc1_r", "dc1", 0.03, 124, "silu")

    # 2. Stride-2 3x3 ConvTranspose with `output_padding=[1, 1]` (8x8x16 -> 16x16x16, INT8 transition)
    wdq2, _ = b.weight_conv_4d(rng, "dc2_w", 16, 16, 3, 3, w_bits=8, is_uint=False, quant_axis=1)
    b.nodes.append(helper.make_node("ConvTranspose", [dc1, wdq2], ["dc2_r"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], output_padding=[1, 1], name="dc2"))
    dc2 = b.qdq("dc2_r", "dc2", 0.032, 0, DType.INT8)

    # 3. Stride-1 3x3 ConvTranspose (flipped `SPATIAL_IM2COL`) + 4. Grouped (`group=2`) ConvTranspose
    wdq3, _ = b.weight_conv_4d(rng, "dc3_w", 16, 16, 3, 3, w_bits=8, quant_axis=1)
    b.nodes.append(helper.make_node("ConvTranspose", [dc2, wdq3], ["dc3_r"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], name="dc3"))
    dc3 = b.qdq("dc3_r", "dc3", 0.032, 0, DType.INT8)

    wdq4, _ = b.weight_conv_4d(rng, "dc4_w", 16, 8, 3, 3, w_bits=8, quant_axis=1)
    b.nodes.append(helper.make_node("ConvTranspose", [dc3, wdq4], ["dc4_r"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], group=2, name="dc4"))
    out = b.qdq("dc4_r", "out", 0.035, 0, DType.INT8)
    return b.finalize("X", (1, 16, 4, 4), out, (1, 16, 16, 16))


def build_parametric_resnet_onnx(
    *,
    in_c: int = 3,
    in_h: int = 16,
    in_w: int = 16,
    stage_channels: tuple[int, ...] = (16, 24, 40),
    out_classes: int = 10,
    w4_body: bool = False,
    seed: int = 1301,
) -> onnx.ModelProto:
    """Build a multi-stage ResNet with non-16-aligned intermediate channels (`C=3 -> 16 -> 24 -> 40`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("param_resnet", act_dtype=DType.INT8)
    cur = b.qdq("X", "in", 0.025, -4)

    c_prev = stage_channels[0]
    cur    = b.conv2d(rng, cur, "stem", in_c, c_prev, kh=3, kw=3, stride=1, pad=1, act="relu")

    for s_idx, c_out in enumerate(stage_channels[1:], start=1):
        stride = 2 if s_idx == 1 else 1
        wb     = 4 if (w4_body and (c_prev % 16 == 0)) else 8
        gs     = 16 if wb == 4 else 0
        h1     = b.conv2d(rng, cur, f"s{s_idx}_c1", c_prev, c_out, kh=3, kw=3, stride=stride, pad=1, act="relu", w_bits=wb, group_size=gs)
        h2     = b.conv2d(rng, h1,  f"s{s_idx}_c2", c_out,  c_out, kh=3, kw=3, stride=1,      pad=1, act=None)
        skip   = (
            b.conv2d(rng, cur, f"s{s_idx}_proj", c_prev, c_out, kh=1, kw=1, stride=stride, pad=0, act=None)
            if (stride != 1 or c_prev != c_out) else cur
        )
        b.nodes.append(helper.make_node("Add", [skip, h2], [f"s{s_idx}_add_r"], name=f"s{s_idx}_add"))
        cur    = b.apply_act_qdq(f"s{s_idx}_add_r", f"s{s_idx}_out", 0.035, None, "relu")
        c_prev = c_out

    b.nodes.append(helper.make_node("GlobalAveragePool", [cur], ["gap_r"], name="gap"))
    gap = b.qdq("gap_r", "gap", 0.035)
    b.nodes.append(helper.make_node("Flatten", [gap], ["flat"], axis=1, name="flat"))
    out = b.linear(rng, "flat", "head", c_prev, out_classes, use_gemm_transb=True)
    return b.finalize("X", (1, in_c, in_h, in_w), out, (1, out_classes))


def build_parametric_unet_yolo_sppf_onnx(
    *,
    in_c: int = 16,
    in_h: int = 12,
    in_w: int = 12,
    w4_neck: bool = True,
    seed: int = 1401,
) -> onnx.ModelProto:
    """Build a YOLOv8-SPPF + U-Net upsample/concat neck (`MaxPool 3x3` cascade + 4-way `Concat` + `ResizeNearest` + `W4A8`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("param_unet_yolo_sppf", act_dtype=DType.INT8)
    x0  = b.qdq("X", "in", 0.03, 0)

    c1   = b.conv2d(rng, x0, "enc1", in_c, 16, kh=3, kw=3, stride=1, pad=1, act="silu")
    down = b.conv2d(rng, c1, "down", 16, 32, kh=3, kw=3, stride=2, pad=1, act="silu", w_bits=(4 if w4_neck else 8), group_size=(16 if w4_neck else 0))
    sp0  = b.conv2d(rng, down, "sp_cv1", 32, 16, kh=1, kw=1, pad=0, act="silu")

    # Cascaded SPPF 3x3 MaxPools (`sp0`, `mp1`, `mp2`) -> Concat(48ch) -> 1x1 fuse -> ResizeNearest 2x -> Concat skip -> Out Conv
    b.nodes.append(helper.make_node("MaxPool", [sp0], ["mp1_r"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], name="sp_mp1"))
    mp1 = b.qdq("mp1_r", "mp1", 0.035)
    b.nodes.append(helper.make_node("MaxPool", [mp1], ["mp2_r"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], name="sp_mp2"))
    mp2 = b.qdq("mp2_r", "mp2", 0.035)
    b.nodes.append(helper.make_node("Concat", [sp0, mp1, mp2], ["sp_cat_r"], axis=1, name="sp_cat"))
    sp_cat  = b.qdq("sp_cat_r", "sp_cat", 0.035)
    sp_fuse = b.conv2d(rng, sp_cat, "sp_cv2", 48, 16, kh=1, kw=1, pad=0, act="silu", w_bits=(4 if w4_neck else 8), group_size=(16 if w4_neck else 0))

    roi_n = b.const("roi", np.array([], dtype=np.float32))
    sc_n  = b.const("scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    b.nodes.append(helper.make_node("Resize", [sp_fuse, roi_n, sc_n], ["up"], mode="nearest", name="neck_up"))
    b.nodes.append(helper.make_node("Concat", ["up", c1], ["neck_cat_r"], axis=1, name="neck_cat"))
    neck_cat = b.qdq("neck_cat_r", "neck_cat", 0.035)
    out = b.conv2d(rng, neck_cat, "head", 32, 16, kh=3, kw=3, pad=1, act=None, w_bits=(4 if w4_neck else 8), is_uint_w=w4_neck, group_size=(16 if w4_neck else 0))
    return b.finalize("X", (1, in_c, in_h, in_w), out, (1, 16, in_h, in_w))


def build_parametric_transformer_onnx(
    *,
    seq_len: int = 29,
    d_model: int = 32,
    num_heads: int = 2,
    ffn_dim: int = 64,
    num_blocks: int = 1,
    arch: str = "bert",
    act_dtype: DType = DType.INT8,
    w_bits: int = 8,
    use_matmul_nbits: bool = False,
    group_size: int = 16,
    seed: int = 1501,
) -> onnx.ModelProto:
    """Build a BERT (`LayerNorm + GELU`) or LLaMA (`RMSNorm + SwiGLU`) sequence Transformer across arbitrary `seq_len`."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder(f"param_{arch}_s{seq_len}_d{d_model}", act_dtype=act_dtype)
    cur = b.qdq("X", "in", 0.035, 128 if act_dtype == DType.UINT8 else 0)

    for blk in range(num_blocks):
        n1   = b.rmsnorm(rng, cur, f"b{blk}_rms1", d_model) if arch == "llama" else b.layernorm(rng, cur, f"b{blk}_ln1", d_model)
        attn = b.mhsa_block(rng, n1, f"b{blk}_mhsa", seq_len, d_model, num_heads, w_bits=w_bits, use_matmul_nbits=use_matmul_nbits, group_size=group_size)
        b.nodes.append(helper.make_node("Add", [cur, attn], [f"b{blk}_r1_r"], name=f"b{blk}_res1"))
        r1   = b.qdq(f"b{blk}_r1_r", f"b{blk}_r1", 0.04)

        n2 = b.rmsnorm(rng, r1, f"b{blk}_rms2", d_model) if arch == "llama" else b.layernorm(rng, r1, f"b{blk}_ln2", d_model)
        if arch == "llama":
            gate = b.linear(rng, n2, f"b{blk}_gate", d_model, ffn_dim, act="silu", w_bits=w_bits, group_size=(group_size if w_bits == 4 else 0))
            up   = b.linear(rng, n2, f"b{blk}_up",   d_model, ffn_dim, act=None,   w_bits=w_bits, group_size=(group_size if w_bits == 4 else 0))
            b.nodes.append(helper.make_node("Mul", [gate, up], [f"b{blk}_swi_r"], name=f"b{blk}_swiglu"))
            hid  = b.qdq(f"b{blk}_swi_r", f"b{blk}_swi", 0.045)
        else:
            hid  = b.linear(rng, n2, f"b{blk}_fc1", d_model, ffn_dim, act="gelu", w_bits=w_bits, group_size=(group_size if w_bits == 4 else 0))

        down = (
            b.matmul_nbits(rng, hid, f"b{blk}_down", ffn_dim, d_model, block_size=group_size)
            if use_matmul_nbits else
            b.linear(rng, hid, f"b{blk}_down", ffn_dim, d_model, act=None, w_bits=w_bits, group_size=(group_size if w_bits == 4 else 0))
        )
        b.nodes.append(helper.make_node("Add", [r1, down], [f"b{blk}_r2_r"], name=f"b{blk}_res2"))
        cur = b.qdq(f"b{blk}_r2_r", f"b{blk}_r2", 0.045)

    return b.finalize("X", (1, seq_len, d_model), cur, (1, seq_len, d_model))


def build_parametric_vit_onnx(
    *,
    in_c: int = 3,
    img_h: int = 14,
    img_w: int = 14,
    patch: int = 2,
    d_model: int = 32,
    num_heads: int = 2,
    mlp_dim: int = 64,
    num_classes: int = 10,
    w4_attn: bool = False,
    act_dtype: DType = DType.INT8,
    seed: int = 1601,
) -> onnx.ModelProto:
    """Build a Vision Transformer (`PatchConv -> CLS Concat -> S=(H/p)*(W/p)+1 [e.g. S=50 or S=197] -> MHSA + MLP -> CLS Gather`)."""
    rng      = np.random.default_rng(seed)
    n_patch  = (img_h // patch) * (img_w // patch)
    seq_len  = n_patch + 1
    b        = OnnxQDQGraphBuilder(f"param_vit_s{seq_len}_d{d_model}", act_dtype=act_dtype)
    x0       = b.qdq("X", "in", 0.025, 128 if act_dtype == DType.UINT8 else 0)

    p_conv = b.conv2d(rng, x0, "patch", in_c, d_model, kh=patch, kw=patch, stride=patch, pad=0, act=None)
    b.nodes.extend([
        helper.make_node("Flatten",   [p_conv], ["p_flat"], axis=2, name="p_flat"),
        helper.make_node("Transpose", ["p_flat"], ["p_tr"], perm=[1, 0], name="p_tr"),
        helper.make_node("Unsqueeze", ["p_tr", b.const("us0", np.array([0], dtype=np.int64))], ["tok_p"], name="p_us"),
    ])

    cls_dq = b.const_dq("cls", (rng.standard_normal((1, 1, d_model)) * 0.1).astype(np.float32), 0.035)
    pos_dq = b.const_dq("pos", (rng.standard_normal((1, seq_len, d_model)) * 0.05).astype(np.float32), 0.035)
    b.nodes.append(helper.make_node("Concat", [cls_dq, "tok_p"], ["tok_cat_r"], axis=1, name="cls_cat"))
    tok_cat = b.qdq("tok_cat_r", "tok_cat", 0.035)
    b.nodes.append(helper.make_node("Add", [tok_cat, pos_dq], ["tok_pos_r"], name="pos_add"))
    cur = b.qdq("tok_pos_r", "tok_pos", 0.04)

    ln1  = b.layernorm(rng, cur, "ln1", d_model)
    attn = b.mhsa_block(rng, ln1, "mhsa", seq_len, d_model, num_heads, w_bits=(4 if w4_attn else 8), use_matmul_nbits=w4_attn, group_size=16)
    b.nodes.append(helper.make_node("Add", [cur, attn], ["v_r1_r"], name="v_res1"))
    r1   = b.qdq("v_r1_r", "v_r1", 0.04)

    ln2  = b.layernorm(rng, r1, "ln2", d_model)
    fc1  = b.linear(rng, ln2, "fc1", d_model, mlp_dim, act="gelu", w_bits=(4 if w4_attn else 8), group_size=(16 if w4_attn else 0))
    fc2  = b.linear(rng, fc1, "fc2", mlp_dim, d_model, act=None, w_bits=(4 if w4_attn else 8), is_uint_w=w4_attn, group_size=(32 if w4_attn else 0))
    b.nodes.append(helper.make_node("Add", [r1, fc2], ["v_r2_r"], name="v_res2"))
    enc  = b.qdq("v_r2_r", "v_r2", 0.045)

    b.nodes.append(helper.make_node("Gather", [enc, b.const("cls_idx", np.array(0, dtype=np.int64))], ["cls_vec"], axis=1, name="cls_gather"))
    out  = b.linear(rng, "cls_vec", "head", d_model, num_classes, use_gemm_transb=True)
    return b.finalize("X", (1, in_c, img_h, img_w), out, (1, num_classes))


def build_transformer_odd_ops_onnx(seed: int = 1651) -> onnx.ModelProto:
    """Build an odd-shape UINT8 Transformer operator graph (`[1, 50, 3, 23]` -> `SWAP_MID`, `LayerNorm`, `RMSNorm`, `BMM_DYN` `BROADCAST_IN2`, `Softmax`, `MAT2D`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("odd_tf_ops_s50", act_dtype=DType.UINT8)
    x0  = b.qdq("X", "in", 0.03, 124, DType.UINT8)

    b.nodes.append(helper.make_node("Transpose", [x0], ["x_sw"], perm=[0, 2, 1, 3], name="swap_mid"))
    ln  = b.layernorm(rng, "x_sw", "ln", 23, out_scale=0.032)
    rm  = b.rmsnorm(rng, "x_sw", "rm", 23, out_scale=0.032)

    b.nodes.extend([
        helper.make_node("Transpose", [rm], ["rm_t"], perm=[0, 1, 3, 2], name="rm_t"),
        helper.make_node("MatMul",    [ln, "rm_t"], ["sc_r"], name="bmm_qk"),
    ])
    sc  = b.qdq("sc_r", "sc", 0.06, 128, DType.UINT8)
    b.nodes.append(helper.make_node("Softmax", [sc], ["sm_r"], axis=-1, name="sm"))
    sm  = b.qdq("sm_r", "sm", 1.0 / 256.0, 0, DType.UINT8)

    b.nodes.append(helper.make_node("Slice", [ln, b.const("s0", [0]), b.const("e1", [1]), b.const("ax1", [1])], ["h0"], name="sl_bcast"))
    rhs = b.linear(rng, "h0", "proj29", 23, 29, out_scale=0.035, is_uint_w=True, asym_w_zp=True)
    b.nodes.append(helper.make_node("MatMul", [sm, rhs], ["bmm_v_r"], name="bmm_bcast"))
    bv  = b.apply_act_qdq("bmm_v_r", "bmm_v", 1.0 / 128.0, 128, "tanh")
    b.nodes.append(helper.make_node("Transpose", [bv], ["y_r"], perm=[0, 1, 3, 2], name="mat2d"))
    out = b.qdq("y_r", "out", 1.0 / 128.0, 128, DType.UINT8)
    return b.finalize("X", (1, 50, 3, 23), out, (1, 3, 29, 50))


def build_w4a8_comprehensive_onnx(*, m_rows: int = 29, seed: int = 1701) -> onnx.ModelProto:
    """Build a multi-scheme `W4A8` graph combining `INT4`/`UINT4` per-channel, Opset-21 `block_size=16/32`, decomposed W4, and `MatMulNBits`."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder(f"w4a8_all_schemes_m{m_rows}", act_dtype=DType.INT8)
    x0  = b.qdq("X", "in", 0.035, -3)

    # 1. INT4 per-channel (`48 -> 32`) + Relu
    h1  = b.linear(rng, x0, "pc_i4", 48, 32, w_bits=4, is_uint_w=False, group_size=0, act="relu")
    # 2. UINT4 asymmetric per-channel (`32 -> 32`)
    h2  = b.linear(rng, h1, "pc_u4", 32, 32, w_bits=4, is_uint_w=True, group_size=0, asym_w_zp=True, act=None)
    # 3. Opset-21 INT4 `block_size=16` (`32 -> 64`) + GELU FUSED_LUT
    h3  = b.linear(rng, h2, "grp_i4_16", 32, 64, w_bits=4, is_uint_w=False, group_size=16, act="gelu")
    # 4. Opset-21 UINT4 `block_size=32` (`64 -> 32`) + Residual Add
    h4  = b.linear(rng, h3, "grp_u4_32", 64, 32, w_bits=4, is_uint_w=True, group_size=32, asym_w_zp=True, act=None)
    b.nodes.append(helper.make_node("Add", [h2, h4], ["res_r"], name="w4_res"))
    res = b.qdq("res_r", "res", 0.045)

    # 5. Decomposed `(Cast(W_q) - Cast(zp)) * scale -> Reshape -> MatMul` (`32 -> 32`, `group_size=16`)
    w_q3 = rng.integers(-8, 8, size=(2, 16, 32), dtype=np.int8)
    zp3  = rng.integers(-3, 4, size=(2, 1, 32), dtype=np.int8)
    sc3  = rng.uniform(0.01, 0.04, size=(2, 1, 32)).astype(np.float32)
    b.nodes.extend([
        helper.make_node("Cast", [b.const("dw_q", w_q3)], ["dw_fp"], to=TensorProto.FLOAT, name="dw_cast"),
        helper.make_node("Cast", [b.const("dz_q", zp3)],  ["dz_fp"], to=TensorProto.FLOAT, name="dz_cast"),
        helper.make_node("Sub",  ["dw_fp", "dz_fp"],      ["dw_sub"], name="dw_sub"),
        helper.make_node("Mul",  ["dw_sub", b.const("ds", sc3)], ["dw_deq"], name="dw_mul"),
        helper.make_node("Reshape", ["dw_deq", b.const("dsh", np.array([32, 32], dtype=np.int64))], ["dw_kn"], name="dw_rsh"),
        helper.make_node("MatMul", [res, "dw_kn"], ["decomp_r"], name="decomp_mm"),
    ])
    dec = b.qdq("decomp_r", "decomp", 0.05)

    # 6. `com.microsoft::MatMulNBits` (`32 -> 24`, odd output channels!)
    out = b.matmul_nbits(rng, dec, "nbits_out", 32, 24, block_size=16, with_explicit_zp=True)
    return b.finalize("X", (1, m_rows, 48), out, (1, m_rows, 24))


def build_parametric_embedding_gather_onnx(
    *,
    vocab_size: int = 48,
    seq_len: int = 7,
    emb_dim: int = 384,
    out_dim: int = 24,
    act_dtype: DType = DType.INT8,
    index_elem_type: int = TensorProto.INT64,
    seed: int = 1751,
) -> onnx.ModelProto:
    """Build a Token Embedding `Gather(axis=0)` (`D > 256` wide row or odd `D`) + `GEMM` QDQ model."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder(f"param_emb_gather_v{vocab_size}_s{seq_len}_d{emb_dim}", act_dtype=act_dtype)
    emb = b.embedding_gather(rng, "input_ids", "tok_emb", vocab_size, emb_dim, scale=0.035)
    pos = b.const_dq("pos_emb", (rng.standard_normal((1, seq_len, emb_dim)) * 0.05).astype(np.float32), 0.035)
    b.nodes.append(helper.make_node("Add", [emb, pos], ["emb_pos_r"], name="pos_add"))
    cur = b.qdq("emb_pos_r", "emb_pos", 0.04)
    out = b.linear(rng, cur, "proj", emb_dim, out_dim, act="relu")
    return b.finalize_with_elem_types("input_ids", (1, seq_len), index_elem_type, out, (1, seq_len, out_dim))


def build_parametric_causal_decoder_onnx(
    *,
    vocab_size: int = 64,
    seq_len: int = 13,
    d_model: int = 32,
    num_heads: int = 2,
    ffn_dim: int = 64,
    num_blocks: int = 1,
    act_dtype: DType = DType.INT8,
    w_bits: int = 8,
    causal_base: int = 1,
    index_elem_type: int = TensorProto.INT32,
    seed: int = 1801,
) -> onnx.ModelProto:
    """Build an autoregressive Causal Decoder (`Gather(axis=0) -> N * [RMSNorm -> Causal MHSA -> SwiGLU FFN]`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder(f"param_causal_dec_s{seq_len}_d{d_model}", act_dtype=act_dtype)
    emb = b.embedding_gather(rng, "input_ids", "tok_emb", vocab_size, d_model, scale=0.035)
    pos = b.const_dq("pos_emb", (rng.standard_normal((1, seq_len, d_model)) * 0.05).astype(np.float32), 0.035)
    b.nodes.append(helper.make_node("Add", [emb, pos], ["h0_r"], name="pos_add"))
    cur = b.qdq("h0_r", "h0", 0.04)

    for blk in range(max(1, int(num_blocks))):
        p_tag = "" if int(num_blocks) == 1 else f"b{blk}_"
        n1    = b.rmsnorm(rng, cur, f"{p_tag}rms1", d_model)
        attn  = b.mhsa_block(
            rng, n1, f"{p_tag}cmhsa", seq_len, d_model, num_heads,
            w_bits=w_bits, group_size=16, causal=True, causal_base=causal_base,
        )
        b.nodes.append(helper.make_node("Add", [cur, attn], [f"{p_tag}r1_r"], name=f"{p_tag}res1"))
        r1 = b.qdq(f"{p_tag}r1_r", f"{p_tag}r1", 0.04)

        n2   = b.rmsnorm(rng, r1, f"{p_tag}rms2", d_model)
        gate = b.linear(rng, n2, f"{p_tag}gate", d_model, ffn_dim, act="silu", w_bits=w_bits, group_size=(16 if w_bits == 4 else 0))
        up   = b.linear(rng, n2, f"{p_tag}up",   d_model, ffn_dim, act=None,   w_bits=w_bits, group_size=(16 if w_bits == 4 else 0))
        b.nodes.append(helper.make_node("Mul", [gate, up], [f"{p_tag}swi_r"], name=f"{p_tag}swiglu"))
        hid  = b.qdq(f"{p_tag}swi_r", f"{p_tag}swi", 0.045)
        down = b.linear(rng, hid, f"{p_tag}down", ffn_dim, d_model, act=None, w_bits=w_bits, group_size=(16 if w_bits == 4 else 0))
        b.nodes.append(helper.make_node("Add", [r1, down], [f"{p_tag}r2_r"], name=f"{p_tag}res2"))
        cur  = b.qdq(f"{p_tag}r2_r", f"{p_tag}r2", 0.045)
    return b.finalize_with_elem_types("input_ids", (1, seq_len), index_elem_type, cur, (1, seq_len, d_model))


# Canonical Model Catalog & Query API --------------------------------------------------------------

def _build_or_reuse_mnist_cnn(work_dir: Path) -> str:
    mnist_dir = work_dir / "_cached_mnist_cnn"
    qdq_file  = mnist_dir / "mnist_cnn_int8_qdq.onnx"
    if qdq_file.is_file():
        return str(qdq_file)
    rep = _mnist_demo.build_and_export_mnist_demo(
        output_dir           = str(mnist_dir),
        arch                 = "cnn",
        n_train              = 600,
        n_test               = 100,
        epochs               = 4,
        calib_samples        = 64,
        activation_symmetric = False,
        per_channel          = True,
        golden_samples       = 8,
        seed                 = 42,
    )
    return rep["int8_qdq_onnx_path"]


def get_model_catalog() -> dict[str, ModelSpec]:
    """Return the canonical multi-scale, multi-feature verification model catalog."""
    specs = [
        # --- MICRO SCALE ---
        ModelSpec(
            name             = "micro_gemm_aligned",
            family           = "gemm",
            scale            = "micro",
            alignment        = "aligned",
            quant_mode       = "int8",
            primary_features = HWFeature.CORE_BASE,
            input_shape      = (1, 16, 16),
            build_fn         = lambda _: build_parametric_gemm_onnx(m_rows=16, k_cols=16, n_cols=16, seed=101),
            expected_hw_ops  = (OpType.GEMM,),
            description      = "Single-tile 16x16x16 INT8 GEMM on CORE_BASE.",
        ),
        ModelSpec(
            name             = "micro_gemm_odd_m1",
            family           = "gemm",
            scale            = "micro",
            alignment        = "odd",
            quant_mode       = "int8",
            primary_features = HWFeature.CORE_BASE,
            input_shape      = (1, 24),
            build_fn         = lambda _: build_parametric_gemm_onnx(m_rows=1, k_cols=24, n_cols=12, hidden_dim=24, seed=102),
            expected_hw_ops  = (OpType.GEMM,),
            description      = "Autoregressive decode boundary M=1, K=24, N=12 INT8 MLP.",
        ),
        ModelSpec(
            name             = "micro_gemm_odd_m7",
            family           = "gemm",
            scale            = "micro",
            alignment        = "odd",
            quant_mode       = "int8",
            primary_features = HWFeature.CORE_BASE,
            input_shape      = (1, 7, 40),
            build_fn         = lambda _: build_parametric_gemm_onnx(m_rows=7, k_cols=40, n_cols=24, seed=103),
            expected_hw_ops  = (OpType.GEMM,),
            description      = "Odd-token M=7, K=40, N=24 non-16-aligned INT8 MatMul.",
        ),
        ModelSpec(
            name                  = "micro_pointwise_dma_odd",
            family                = "pointwise",
            scale                 = "micro",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.CNN,
            fallback_features     = (HWFeature.CORE_BASE,),
            incompatible_features = (HWFeature.CORE_BASE,),
            input_shape           = (1, 3, 4, 4),
            build_fn              = lambda _: build_parametric_pointwise_dma_onnx(in_c=3, in_h=4, in_w=4, mid_c=12, out_classes=6, seed=104),
            expected_hw_ops       = (OpType.CONV2D, OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL, OpType.LUT_ACT, OpType.SLICE, OpType.RESIZE_NEAREST, OpType.PAD),
            description           = "Multi-branch Pointwise + DMA2D (`C=3->12` STRIDED_OUT/IN, SiLU/HardSwish/Tanh LUT, SE broadcast Mul, Slice/Concat/Pad/Resize).",
        ),
        ModelSpec(
            name                  = "micro_gather_emb_wide384",
            family                = "embedding_gather",
            scale                 = "micro",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.CNN,
            fallback_features     = (HWFeature.CORE_BASE,),
            incompatible_features = (HWFeature.CORE_BASE,),
            input_shape           = (1, 7),
            build_fn              = lambda _: build_parametric_embedding_gather_onnx(vocab_size=48, seq_len=7, emb_dim=384, out_dim=24, seed=105),
            expected_hw_ops       = (OpType.GATHER, OpType.ELEMWISE_ADD, OpType.GEMM),
            description           = "Wide D=384 (>256B, 0-BRAM) Token Embedding Gather(axis=0, S=7) + PosAdd + GEMM.",
        ),
        ModelSpec(
            name                  = "micro_causal_decoder_odd",
            family                = "llama_decoder",
            scale                 = "micro",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.SEQ_TF,
            fallback_features     = (HWFeature.CORE_BASE,),
            incompatible_features = (HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 13),
            build_fn              = lambda _: build_parametric_causal_decoder_onnx(vocab_size=64, seq_len=13, d_model=32, num_heads=2, ffn_dim=64, seed=106),
            expected_hw_ops       = (OpType.GATHER, OpType.RMSNORM, OpType.BATCHED_MATMUL, OpType.SOFTMAX, OpType.GEMM, OpType.ELEMWISE_MUL),
            description           = "Autoregressive S=13 Causal Decoder (`GATHER_ROWS` + `CAUSAL_ROW_INC` `ROW_SOFTMAX` + `RMSNorm` + `SwiGLU`).",
        ),
        ModelSpec(
            name                  = "micro_uint8_asym_odd_hw",
            family                = "pointwise",
            scale                 = "micro",
            alignment             = "odd",
            quant_mode            = "uint8",
            primary_features      = HWFeature.CNN,
            min_compile_features  = HWFeature.POINTWISE,
            incompatible_features = (HWFeature.CORE_BASE,),
            input_shape           = (1, 3, 11, 13),
            build_fn              = lambda _: build_parametric_spatial2d_onnx(in_c=3, in_h=11, in_w=13, dw_c=16, dil_c=24, out_classes=7, act_dtype=DType.UINT8, seed=105),
            expected_hw_ops       = (OpType.CONV2D, OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D),
            description           = "Odd-spatial [1, 3, 11, 13] UINT8 QAT CNN with asymmetric weights & C=24.",
        ),
        ModelSpec(
            name                  = "micro_spatial2d_ops",
            family                = "spatial2d",
            scale                 = "micro",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.CNN,
            min_compile_features  = HWFeature.POINTWISE,
            fallback_features     = (HWFeature.POINTWISE,),
            incompatible_features = (HWFeature.POINTWISE, HWFeature.CORE_BASE),
            input_shape           = (1, 3, 12, 12),
            build_fn              = lambda _: build_parametric_spatial2d_onnx(in_c=3, in_h=12, in_w=12, dw_c=32, dil_c=24, out_classes=8, seed=106),
            expected_hw_ops       = (OpType.CONV2D, OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D),
            description           = "On-the-fly SPATIAL_IM2COL C=3 stem, DWConv asym w_zp, dilated 3x3 C=24, MaxPool & AvgPool (exclude/include pad).",
        ),
        ModelSpec(
            name                  = "micro_deconv_upsample",
            family                = "spatial2d",
            scale                 = "micro",
            alignment             = "aligned",
            quant_mode            = "uint8",
            primary_features      = HWFeature.CNN,
            min_compile_features  = HWFeature.POINTWISE,
            incompatible_features = (HWFeature.CORE_BASE,),
            input_shape           = (1, 16, 4, 4),
            build_fn              = lambda _: build_parametric_deconv_onnx(seed=107),
            expected_hw_ops       = (OpType.CONV2D,),
            description           = "ConvTranspose2D stride-2 sub-pixel interleave + output_padding + stride-1 + group=2.",
        ),
        ModelSpec(
            name                  = "micro_seq_tf_odd_u8",
            family                = "bert_encoder",
            scale                 = "micro",
            alignment             = "odd",
            quant_mode            = "uint8",
            primary_features      = HWFeature.SEQ_TF,
            min_compile_features  = HWFeature.POINTWISE,
            fallback_features     = (HWFeature.CNN,),
            incompatible_features = (HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 50, 3, 23),
            max_k_chunk_override  = 16,
            build_fn              = lambda _: build_transformer_odd_ops_onnx(seed=108),
            expected_hw_ops       = (OpType.LAYERNORM, OpType.RMSNORM, OpType.BATCHED_MATMUL, OpType.TRANSPOSE_2D, OpType.SOFTMAX),
            description           = "UINT8 odd-shape [1, 50, 3, 23] SWAP_MID, LayerNorm, RMSNorm, BMM BROADCAST_IN2, Softmax & MAT2D.",
        ),
        ModelSpec(
            name                  = "micro_w4a8_m1_decode",
            family                = "w4a8_ops",
            scale                 = "micro",
            alignment             = "odd",
            quant_mode            = "matmul_nbits",
            primary_features      = HWFeature.FULL,
            fallback_features     = (HWFeature.CNN, HWFeature.CORE_BASE),
            incompatible_features = (HWFeature.CNN, HWFeature.VIT, HWFeature.CORE_BASE),
            input_shape           = (1, 1, 48),
            build_fn              = lambda _: build_w4a8_comprehensive_onnx(m_rows=1, seed=109),
            expected_hw_ops       = (OpType.GEMM,),
            description           = "M=1 LLM single-token decode across INT4/UINT4 per-channel, Opset-21 group-quant, decomposed W4 & MatMulNBits.",
        ),
        ModelSpec(
            name                  = "micro_w4a8_m29_prefill",
            family                = "w4a8_ops",
            scale                 = "micro",
            alignment             = "odd",
            quant_mode            = "w4a8_grp",
            primary_features      = HWFeature.CNN | HWFeature.LOWBIT,
            fallback_features     = (HWFeature.CNN,),
            incompatible_features = (HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 29, 48),
            build_fn              = lambda _: build_w4a8_comprehensive_onnx(m_rows=29, seed=110),
            expected_hw_ops       = (OpType.GEMM, OpType.ELEMWISE_ADD),
            description           = "M=29 prefill across INT4/UINT4 per-channel, group_size=16/32, decomposed W4 & MatMulNBits on CNN+LOWBIT.",
        ),

        # --- MEDIUM SCALE ---
        ModelSpec(
            name                  = "medium_resnet_c3_c24_c40",
            family                = "resnet",
            scale                 = "medium",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.CNN,
            fallback_features     = (HWFeature.CORE_BASE,),
            incompatible_features = (HWFeature.CORE_BASE,),
            input_shape           = (1, 3, 16, 16),
            build_fn              = lambda _: build_parametric_resnet_onnx(in_c=3, in_h=16, in_w=16, stage_channels=(16, 24, 40), out_classes=10, seed=201),
            expected_hw_ops       = (OpType.CONV2D, OpType.ELEMWISE_ADD, OpType.GLOBAL_AVGPOOL2D, OpType.GEMM),
            description           = "Multi-stage ResNet exercising C=3 stem and non-16-aligned C=24 & C=40 residual blocks.",
        ),
        ModelSpec(
            name                  = "medium_unet_yolov8_sppf",
            family                = "unet_yolo",
            scale                 = "medium",
            alignment             = "aligned",
            quant_mode            = "w4a8_grp",
            primary_features      = HWFeature.CNN | HWFeature.LOWBIT,
            fallback_features     = (HWFeature.CNN,),
            incompatible_features = (HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 16, 12, 12),
            build_fn              = lambda _: build_parametric_unet_yolo_sppf_onnx(in_c=16, in_h=12, in_w=12, w4_neck=True, seed=202),
            expected_hw_ops       = (OpType.CONV2D, OpType.MAXPOOL2D, OpType.CONCAT, OpType.RESIZE_NEAREST),
            description           = "YOLOv8-SPPF + U-Net neck with cascaded MaxPool 3x3, Concat, ResizeNearest & W4A8 Conv.",
        ),
        ModelSpec(
            name                  = "medium_bert_encoder_s29",
            family                = "bert_encoder",
            scale                 = "medium",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.SEQ_TF,
            fallback_features     = (HWFeature.CORE_BASE,),
            incompatible_features = (HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 29, 32),
            build_fn              = lambda _: build_parametric_transformer_onnx(seq_len=29, d_model=32, num_heads=2, ffn_dim=64, arch="bert", seed=203),
            expected_hw_ops       = (OpType.LAYERNORM, OpType.BATCHED_MATMUL, OpType.SOFTMAX, OpType.GEMM, OpType.ELEMWISE_ADD),
            description           = "S=29 BERT Encoder block (LayerNorm + MHSA + GELU FFN).",
        ),
        ModelSpec(
            name                  = "medium_llama_u8_swiglu_s29",
            family                = "llama_decoder",
            scale                 = "medium",
            alignment             = "odd",
            quant_mode            = "uint8",
            primary_features      = HWFeature.SEQ_TF,
            min_compile_features  = HWFeature.POINTWISE,
            incompatible_features = (HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 29, 32),
            build_fn              = lambda _: build_parametric_transformer_onnx(seq_len=29, d_model=32, num_heads=2, ffn_dim=64, arch="llama", act_dtype=DType.UINT8, seed=204),
            expected_hw_ops       = (OpType.RMSNORM, OpType.BATCHED_MATMUL, OpType.SOFTMAX, OpType.GEMM, OpType.ELEMWISE_MUL),
            description           = "S=29 UINT8 LLaMA block (RMSNorm + MHSA + SwiGLU FFN).",
        ),
        ModelSpec(
            name                  = "medium_gather_causal_u8_s21",
            family                = "llama_decoder",
            scale                 = "medium",
            alignment             = "odd",
            quant_mode            = "uint8",
            primary_features      = HWFeature.SEQ_TF,
            min_compile_features  = HWFeature.POINTWISE,
            fallback_features     = (HWFeature.CNN,),
            incompatible_features = (HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 21),
            build_fn              = lambda _: build_parametric_causal_decoder_onnx(
                vocab_size=96, seq_len=21, d_model=48, num_heads=3, ffn_dim=96,
                act_dtype=DType.UINT8, causal_base=3, index_elem_type=TensorProto.INT64, seed=206,
            ),
            expected_hw_ops       = (OpType.GATHER, OpType.RMSNORM, OpType.BATCHED_MATMUL, OpType.SOFTMAX, OpType.GEMM, OpType.ELEMWISE_MUL),
            description           = "S=21 UINT8 3-head Gather(axis=0, INT64) + KV-offset (causal_base=3) Causal Decoder.",
        ),
        ModelSpec(
            name                  = "medium_vit_cls_s50",
            family                = "vit_hybrid",
            scale                 = "medium",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.VIT,
            fallback_features     = (HWFeature.CNN,),
            incompatible_features = (HWFeature.CNN, HWFeature.SEQ_TF, HWFeature.CORE_BASE),
            input_shape           = (1, 3, 14, 14),
            build_fn              = lambda _: build_parametric_vit_onnx(in_c=3, img_h=14, img_w=14, patch=2, d_model=32, num_heads=2, mlp_dim=64, num_classes=10, seed=205),
            expected_hw_ops       = (OpType.CONV2D, OpType.LAYERNORM, OpType.BATCHED_MATMUL, OpType.SOFTMAX, OpType.GEMM),
            description           = "Hybrid ViT [1, 3, 14, 14] with non-aligned S=50 (7x7+CLS) tokens.",
        ),
        ModelSpec(
            name             = "medium_mnist_cnn_real",
            family           = "mnist_real",
            scale            = "medium",
            alignment        = "aligned",
            quant_mode       = "int8",
            primary_features = HWFeature.CNN,
            fallback_features = (HWFeature.CORE_BASE,),
            input_shape      = (1, 1, 28, 28),
            build_fn         = _build_or_reuse_mnist_cnn,
            expected_hw_ops  = (OpType.CONV2D, OpType.MAXPOOL2D, OpType.GEMM),
            description      = "Trained 28x28 MNIST Conv+BN-fused INT8 QDQ CNN evaluated on real digit samples.",
        ),

        # --- LARGE SCALE ---
        ModelSpec(
            name                  = "large_k_accum_multichunk_w4",
            family                = "w4a8_ops",
            scale                 = "large",
            alignment             = "odd",
            quant_mode            = "w4a8_grp",
            primary_features      = HWFeature.FULL,
            fallback_features     = (HWFeature.CORE_BASE,),
            incompatible_features = (HWFeature.VIT, HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 29, 256),
            max_k_chunk_override  = 64,
            build_fn              = lambda _: build_parametric_gemm_onnx(m_rows=29, k_cols=256, n_cols=40, hidden_dim=128, w_bits=4, group_size=64, seed=301),
            expected_hw_ops       = (OpType.GEMM,),
            description           = "Large-K (K=256, hidden=128, M=29, N=40) W4A8 group_size=64 MLP with multi-chunk K accumulation.",
        ),
        ModelSpec(
            name                  = "large_deep_resnet_multibranch",
            family                = "resnet",
            scale                 = "large",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.CNN,
            fallback_features     = (HWFeature.CORE_BASE,),
            incompatible_features = (HWFeature.CORE_BASE,),
            input_shape           = (1, 3, 24, 24),
            build_fn              = lambda _: build_parametric_resnet_onnx(in_c=3, in_h=24, in_w=24, stage_channels=(16, 24, 40, 64), out_classes=12, seed=302),
            expected_hw_ops       = (OpType.CONV2D, OpType.ELEMWISE_ADD, OpType.GLOBAL_AVGPOOL2D, OpType.GEMM),
            description           = "Deep 4-stage ResNet ([1, 3, 24, 24], C=16->24->40->64) with projection shortcuts.",
        ),
        ModelSpec(
            name                  = "large_vit_s197_cls",
            family                = "vit_hybrid",
            scale                 = "large",
            alignment             = "odd",
            quant_mode            = "int8",
            primary_features      = HWFeature.VIT,
            fallback_features     = (HWFeature.CNN,),
            incompatible_features = (HWFeature.CNN, HWFeature.SEQ_TF, HWFeature.CORE_BASE),
            input_shape           = (1, 3, 28, 28),
            build_fn              = lambda _: build_parametric_vit_onnx(in_c=3, img_h=28, img_w=28, patch=2, d_model=32, num_heads=2, mlp_dim=64, num_classes=10, seed=303),
            expected_hw_ops       = (OpType.CONV2D, OpType.LAYERNORM, OpType.BATCHED_MATMUL, OpType.SOFTMAX, OpType.GEMM),
            description           = "Full S=197 (14x14 patches + 1 CLS) non-16-aligned Vision Transformer.",
        ),
        ModelSpec(
            name                  = "large_hybrid_w8_w4_vit_llm",
            family                = "vit_hybrid",
            scale                 = "large",
            alignment             = "odd",
            quant_mode            = "mixed_w8_w4",
            primary_features      = HWFeature.FULL,
            fallback_features     = (HWFeature.VIT, HWFeature.CNN),
            incompatible_features = (HWFeature.VIT, HWFeature.CNN, HWFeature.SEQ_TF, HWFeature.CORE_BASE),
            input_shape           = (1, 3, 14, 14),
            build_fn              = lambda _: build_parametric_vit_onnx(in_c=3, img_h=14, img_w=14, patch=2, d_model=32, num_heads=2, mlp_dim=64, num_classes=10, w4_attn=True, seed=304),
            expected_hw_ops       = (OpType.CONV2D, OpType.LAYERNORM, OpType.BATCHED_MATMUL, OpType.SOFTMAX, OpType.GEMM),
            description           = "Mixed-precision W8A8 + W4A8 (MatMulNBits + group_size=16/32) Hybrid ViT exercising FULL=0x0F.",
        ),
        ModelSpec(
            name                  = "large_gather_causal_w4_wide288",
            family                = "llama_decoder",
            scale                 = "large",
            alignment             = "odd",
            quant_mode            = "w4a8_grp",
            primary_features      = HWFeature.FULL,
            fallback_features     = (HWFeature.SEQ_TF, HWFeature.CORE_BASE),
            incompatible_features = (HWFeature.SEQ_TF, HWFeature.CNN, HWFeature.CORE_BASE),
            input_shape           = (1, 19),
            build_fn              = lambda _: build_parametric_causal_decoder_onnx(
                vocab_size=128, seq_len=19, d_model=288, num_heads=6, ffn_dim=384,
                num_blocks=2, w_bits=4, causal_base=1, index_elem_type=TensorProto.INT32, seed=305,
            ),
            expected_hw_ops       = (OpType.GATHER, OpType.RMSNORM, OpType.BATCHED_MATMUL, OpType.SOFTMAX, OpType.GEMM, OpType.ELEMWISE_MUL),
            description           = "2-layer D=288 (>256B 0-BRAM Gather) S=19 6-head W4A8 Causal LLaMA Decoder.",
        ),
    ]
    return {s.name: s for s in specs}


def select_model_specs(
    *,
    names: list[str] | tuple[str, ...] | None = None,
    families: list[str] | tuple[str, ...] | None = None,
    scales: list[str] | tuple[str, ...] | None = None,
    alignments: list[str] | tuple[str, ...] | None = None,
    compatible_with_hw_features: HWFeature | None = None,
) -> list[ModelSpec]:
    """Filter the canonical `ModelSpec` catalog by name, family, scale, alignment, or HW capability."""
    catalog = get_model_catalog()
    if names:
        missing = [n for n in names if n not in catalog]
        if missing:
            raise KeyError(f"Unknown ModelSpec name(s): {missing}; available: {sorted(catalog.keys())}")
        items = [catalog[n] for n in names]
    else:
        items = list(catalog.values())

    if families and "all" not in families:
        fam_set = {f.strip().lower() for f in families}
        items   = [s for s in items if s.family.lower() in fam_set]
    if scales and "all" not in scales:
        sc_set = {sc.strip().lower() for sc in scales}
        items  = [s for s in items if s.scale.lower() in sc_set]
    if alignments and "all" not in alignments:
        al_set = {a.strip().lower() for a in alignments}
        items  = [s for s in items if s.alignment.lower() in al_set]
    if compatible_with_hw_features is not None:
        hw_f  = HWFeature.parse(compatible_with_hw_features)
        items = [s for s in items if (hw_f & s.min_compile_features) == s.min_compile_features]
    return items
