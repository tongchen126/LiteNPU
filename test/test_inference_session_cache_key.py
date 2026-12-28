#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Unit tests for ONNX inference session cache-key separation and async preservation.

Verifies:
* ``_cache_key`` / ``_cache_key_payload`` include ``parallel_profile``,
  ``num_cores``, normalized/hashed ``hw_dir``, and ``output_format`` alongside
  all existing cache-key fields (without embedding raw host paths for
  ``hw_dir``).
* Changing any one of those fields produces a distinct cache key and prevents
  erroneous cache reuse in ``partition_and_cache_onnx``.
* Identical parameters (and equivalent normalized spellings) hit the exact same
  cache key.
* Default ``output_format="custom_op"`` preserves existing behavior and legacy
  positional call signatures.
* Async session classes, methods, attributes, and native/fallback execution
  semantics from commit ``2122e0f`` remain intact.
"""

from __future__ import annotations

from pathlib import Path
import os
import re
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
)
from litenpu.common import HardwareConfig, get_build_dir
from litenpu.demo.app_common.inference.onnx import session as ort_session


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _make_dummy_input_onnx(path: Path, tag: bytes = b"v1") -> Path:
    """Create a minimal valid ONNX model file on disk."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Relu", inputs=["x"], outputs=["y"], name=tag.decode("ascii"))
    graph = helper.make_graph([node], "tiny_relu", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(path))
    return path


def _make_partitioned_custom_op_model(device_uri: str | None = "npu://0") -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    attrs = {"required_features": 1, "num_layers": 1, "arena_bytes": 64}
    if device_uri:
        attrs["device_uri"] = device_uri
    node = helper.make_node(
        LITENPU_CUSTOM_OP_NAME,
        inputs=["x"],
        outputs=["y"],
        domain=LITENPU_CUSTOM_OP_DOMAIN,
        **attrs,
    )
    graph = helper.make_graph([node], "part_custom_op", [x], [y])
    return helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 13),
            helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1),
        ],
    )


def _make_partitioned_epcontext_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node(
        "EPContext",
        inputs=["x"],
        outputs=["y"],
        domain="com.microsoft",
        ep_cache_context="litenpu_ctx",
        source="LiteNPUExecutionProvider",
    )
    graph = helper.make_graph([node], "part_epcontext", [x], [y])
    return helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 13),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )


class TestInferenceSessionCacheKey(unittest.TestCase):
    def setUp(self) -> None:
        base_tmp = get_build_dir() / "test_tmp"
        base_tmp.mkdir(parents=True, exist_ok=True)
        self._tmpdir_obj = tempfile.TemporaryDirectory(
            prefix="session_cache_key_", dir=str(base_tmp)
        )
        self.tmpdir = Path(self._tmpdir_obj.name)
        self.model_path = _make_dummy_input_onnx(self.tmpdir / "tiny.onnx")
        self.hw_dir_a = self.tmpdir / "hw_a"
        self.hw_dir_b = self.tmpdir / "hw_b"
        self.hw_dir_a.mkdir()
        self.hw_dir_b.mkdir()
        (self.hw_dir_a / "csr.csv").write_text(
            "constant,litenpu_num_cores,1,None\n", encoding="utf-8"
        )
        (self.hw_dir_b / "csr.csv").write_text(
            "constant,litenpu_num_cores,2,None\n", encoding="utf-8"
        )
        self.hw_cfg = HardwareConfig()
        self._orig_device_uri_env = os.environ.get("LITENPU_DEVICE_URI")

    def tearDown(self) -> None:
        if self._orig_device_uri_env is None:
            os.environ.pop("LITENPU_DEVICE_URI", None)
        else:
            os.environ["LITENPU_DEVICE_URI"] = self._orig_device_uri_env
        self._tmpdir_obj.cleanup()

    def test_cache_key_payload_fields_and_hw_dir_hashing(self) -> None:
        payload = ort_session._cache_key_payload(
            self.model_path,
            self.hw_cfg,
            "auto_cpu",
            "npu://0",
            parallel_profile="auto",
            num_cores=2,
            hw_dir=self.hw_dir_a,
        )
        expected_keys = {
            "cache_schema",
            "model_path",
            "model_mtime_ns",
            "model_size",
            "hw_config",
            "fallback_policy",
            "device_uri",
            "parallel_profile",
            "num_cores",
            "hw_dir",
            "output_format",
        }
        self.assertEqual(set(payload.keys()), expected_keys)
        self.assertGreaterEqual(ort_session.CACHE_SCHEMA_VERSION, 2)
        self.assertEqual(payload["cache_schema"], ort_session.CACHE_SCHEMA_VERSION)
        self.assertEqual(payload["parallel_profile"], "auto")
        self.assertEqual(payload["num_cores"], 2)
        self.assertEqual(payload["output_format"], "custom_op")
        self.assertRegex(payload["hw_dir"], _HEX64_RE)
        self.assertNotIn(str(self.hw_dir_a), payload["hw_dir"])
        self.assertNotIn("/", payload["hw_dir"])

    def test_identical_parameters_and_normalized_spellings_hit_same_key(self) -> None:
        k1 = ort_session._cache_key(
            self.model_path,
            self.hw_cfg,
            "auto_cpu",
            "npu://0",
            parallel_profile="serial",
            num_cores=2,
            hw_dir=self.hw_dir_a,
            output_format="custom_op",
        )
        k2 = ort_session._cache_key(
            self.model_path,
            self.hw_cfg,
            " AUTO_CPU ",
            " npu://0 ",
            parallel_profile=" serial ",
            num_cores=2,
            hw_dir=self.hw_dir_a / "csr.csv",
            output_format=" CUSTOM_OP ",
        )
        k3 = ort_session._cache_key(
            self.model_path,
            self.hw_cfg,
            "auto_cpu",
            "npu://0",
            parallel_profile="serial",
            num_cores=2,
            hw_dir=str(self.hw_dir_a / "."),
        )
        self.assertEqual(k1, k2)
        self.assertEqual(k1, k3)

        # Default output_format="custom_op" matches omitting output_format.
        k_default_omitted = ort_session._cache_key(
            self.model_path, self.hw_cfg, "auto_cpu", "npu://0"
        )
        k_default_explicit = ort_session._cache_key(
            self.model_path,
            self.hw_cfg,
            "auto_cpu",
            "npu://0",
            parallel_profile="",
            num_cores=None,
            hw_dir="",
            output_format=ort_session.DEFAULT_OUTPUT_FORMAT,
        )
        self.assertEqual(ort_session.DEFAULT_OUTPUT_FORMAT, "custom_op")
        self.assertEqual(k_default_omitted, k_default_explicit)

    def test_changing_each_new_field_produces_distinct_cache_key(self) -> None:
        base_kwargs = dict(
            parallel_profile="auto",
            num_cores=2,
            hw_dir=self.hw_dir_a,
            output_format="custom_op",
        )
        base_key = ort_session._cache_key(
            self.model_path, self.hw_cfg, "auto_cpu", "npu://0", **base_kwargs
        )

        # 1. Changing parallel_profile
        profile_keys = {
            ort_session._cache_key(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                **{**base_kwargs, "parallel_profile": prof},
            )
            for prof in (None, "auto", "serial", "cnn_throughput")
        }
        self.assertEqual(len(profile_keys), 4)

        # 2. Changing num_cores
        core_keys = {
            ort_session._cache_key(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                **{**base_kwargs, "num_cores": nc},
            )
            for nc in (None, 1, 2, 4)
        }
        self.assertEqual(len(core_keys), 4)

        # 3. Changing hw_dir (None vs dir_a vs dir_b)
        hw_dir_keys = {
            ort_session._cache_key(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                **{**base_kwargs, "hw_dir": hd},
            )
            for hd in (None, self.hw_dir_a, self.hw_dir_b)
        }
        self.assertEqual(len(hw_dir_keys), 3)

        # 4. In-place csr.csv update inside the same hw_dir invalidates key
        (self.hw_dir_a / "csr.csv").write_text(
            "constant,litenpu_num_cores,4,None\n", encoding="utf-8"
        )
        key_after_csr_edit = ort_session._cache_key(
            self.model_path, self.hw_cfg, "auto_cpu", "npu://0", **base_kwargs
        )
        self.assertNotEqual(base_key, key_after_csr_edit)
        # Restore csr.csv for subsequent checks
        (self.hw_dir_a / "csr.csv").write_text(
            "constant,litenpu_num_cores,1,None\n", encoding="utf-8"
        )

        # 5. Changing output_format ("custom_op" vs "epcontext")
        epctx_key = ort_session._cache_key(
            self.model_path,
            self.hw_cfg,
            "auto_cpu",
            "npu://0",
            **{**base_kwargs, "output_format": "epcontext"},
        )
        self.assertNotEqual(base_key, epctx_key)

        # 6. Existing cache-key dimensions remain active
        self.assertNotEqual(
            base_key,
            ort_session._cache_key(
                self.model_path, self.hw_cfg, "disabled", "npu://0", **base_kwargs
            ),
        )
        self.assertNotEqual(
            base_key,
            ort_session._cache_key(
                self.model_path, self.hw_cfg, "auto_cpu", "npu://1", **base_kwargs
            ),
        )
        alt_hw_cfg = HardwareConfig(tile_m=32)
        self.assertNotEqual(
            base_key,
            ort_session._cache_key(
                self.model_path, alt_hw_cfg, "auto_cpu", "npu://0", **base_kwargs
            ),
        )

    def test_invalid_num_cores_and_output_format_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ort_session._cache_key(
                self.model_path, self.hw_cfg, "auto_cpu", "npu://0", num_cores=0
            )
        with self.assertRaises(TypeError):
            ort_session._cache_key(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                num_cores=True,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            ort_session._cache_key(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                output_format="unknown_format",
            )

    def test_partition_and_cache_onnx_reuse_and_separation(self) -> None:
        work_dir = self.tmpdir / "work"
        recorded_calls: list[dict[str, object]] = []

        def fake_partition_with_output_format(
            onnx_model: str,
            *,
            hw_config: HardwareConfig,
            fallback_policy: str,
            device_uri: str | None = None,
            parallel_profile: str | None = None,
            num_cores: int | None = None,
            hw_dir: Path | str | None = None,
            output_format: str = "custom_op",
        ) -> onnx.ModelProto:
            recorded_calls.append(
                {
                    "onnx_model": onnx_model,
                    "fallback_policy": fallback_policy,
                    "device_uri": device_uri,
                    "parallel_profile": parallel_profile,
                    "num_cores": num_cores,
                    "hw_dir": hw_dir,
                    "output_format": output_format,
                }
            )
            if output_format == "epcontext":
                return _make_partitioned_epcontext_model()
            return _make_partitioned_custom_op_model(device_uri=device_uri)

        with mock.patch(
            "litenpu.adapters.onnxruntime.ep_partitioner.partition_onnx_for_litenpu",
            new=fake_partition_with_output_format,
        ):
            # Legacy 5-arg positional call (default output_format="custom_op")
            p_default = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                verbose=False,
            )
            self.assertEqual(len(recorded_calls), 1)
            self.assertEqual(recorded_calls[-1]["output_format"], "custom_op")
            self.assertIsNone(recorded_calls[-1]["parallel_profile"])
            self.assertIsNone(recorded_calls[-1]["num_cores"])
            self.assertIsNone(recorded_calls[-1]["hw_dir"])

            # Exact same parameters -> cache hit (no new partition call)
            p_hit = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                output_format="custom_op",
                verbose=False,
            )
            self.assertEqual(p_hit, p_default)
            self.assertEqual(len(recorded_calls), 1)

            # Distinct parallel_profile -> distinct file, no reuse
            p_prof = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                parallel_profile="serial",
                verbose=False,
            )
            self.assertNotEqual(p_prof, p_default)
            self.assertEqual(len(recorded_calls), 2)
            self.assertEqual(recorded_calls[-1]["parallel_profile"], "serial")

            # Distinct num_cores -> distinct file, no reuse
            p_cores = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                parallel_profile="serial",
                num_cores=2,
                verbose=False,
            )
            self.assertNotEqual(p_cores, p_prof)
            self.assertEqual(len(recorded_calls), 3)
            self.assertEqual(recorded_calls[-1]["num_cores"], 2)

            # Distinct hw_dir -> distinct file, no reuse
            p_hw_a = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                parallel_profile="serial",
                num_cores=2,
                hw_dir=self.hw_dir_a,
                verbose=False,
            )
            p_hw_b = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                parallel_profile="serial",
                num_cores=2,
                hw_dir=self.hw_dir_b,
                verbose=False,
            )
            self.assertNotEqual(p_hw_a, p_cores)
            self.assertNotEqual(p_hw_b, p_hw_a)
            self.assertEqual(len(recorded_calls), 5)
            self.assertEqual(recorded_calls[-2]["hw_dir"], self.hw_dir_a.resolve())
            self.assertEqual(recorded_calls[-1]["hw_dir"], self.hw_dir_b.resolve())

            # Distinct output_format="epcontext" -> distinct file + cache hit on repeat
            p_epctx = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                parallel_profile="serial",
                num_cores=2,
                hw_dir=self.hw_dir_b,
                output_format="epcontext",
                verbose=False,
            )
            self.assertNotEqual(p_epctx, p_hw_b)
            self.assertEqual(len(recorded_calls), 6)
            self.assertEqual(recorded_calls[-1]["output_format"], "epcontext")

            p_epctx_hit = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                parallel_profile="serial",
                num_cores=2,
                hw_dir=self.hw_dir_b,
                output_format="epcontext",
                verbose=False,
            )
            self.assertEqual(p_epctx_hit, p_epctx)
            self.assertEqual(len(recorded_calls), 6)

    def test_default_custom_op_works_without_partitioner_output_format_param(self) -> None:
        work_dir = self.tmpdir / "work_compat"
        seen_kwargs: list[dict[str, object]] = []

        def legacy_sig_partitioner(
            onnx_model: str,
            *,
            hw_config: HardwareConfig,
            fallback_policy: str,
            device_uri: str | None = None,
            parallel_profile: str | None = None,
            num_cores: int | None = None,
            hw_dir: Path | str | None = None,
        ) -> onnx.ModelProto:
            seen_kwargs.append(
                {
                    "parallel_profile": parallel_profile,
                    "num_cores": num_cores,
                    "hw_dir": hw_dir,
                }
            )
            return _make_partitioned_custom_op_model(device_uri=device_uri)

        with mock.patch(
            "litenpu.adapters.onnxruntime.ep_partitioner.partition_onnx_for_litenpu",
            new=legacy_sig_partitioner,
        ):
            out = ort_session.partition_and_cache_onnx(
                self.model_path,
                self.hw_cfg,
                "auto_cpu",
                "npu://0",
                work_dir,
                parallel_profile="auto",
                num_cores=1,
                hw_dir=self.hw_dir_a,
                verbose=False,
            )
            self.assertTrue(out.is_file())
            self.assertEqual(len(seen_kwargs), 1)
            self.assertEqual(seen_kwargs[0]["parallel_profile"], "auto")
            self.assertEqual(seen_kwargs[0]["num_cores"], 1)
            self.assertEqual(seen_kwargs[0]["hw_dir"], self.hw_dir_a.resolve())

            with self.assertRaises(ValueError):
                ort_session.partition_and_cache_onnx(
                    self.model_path,
                    self.hw_cfg,
                    "auto_cpu",
                    "npu://0",
                    work_dir,
                    output_format="epcontext",
                    verbose=False,
                )

    def test_ort_model_from_onnx_forwards_cache_dimensions(self) -> None:
        fake_plugin = self.hw_dir_b / "liblitenpu_ort.so"
        fake_plugin.write_bytes(b"")
        fake_part = self.tmpdir / "part.onnx"
        onnx.save(_make_partitioned_custom_op_model(), str(fake_part))

        captured: dict[str, object] = {}

        def fake_partition_and_cache(*args, **kwargs) -> Path:
            captured["args"] = args
            captured["kwargs"] = kwargs
            return fake_part

        with (
            mock.patch.object(
                ort_session, "partition_and_cache_onnx", side_effect=fake_partition_and_cache
            ),
            mock.patch.object(
                ort_session.OrtModel, "__init__", return_value=None
            ),
        ):
            model = ort_session.OrtModel.from_onnx(
                self.model_path,
                hw_config=self.hw_cfg,
                hw_dir=self.hw_dir_b,
                plugin=fake_plugin,
                parallel_profile="cnn_throughput",
                num_cores=2,
                output_format="custom_op",
                work_dir=self.tmpdir / "work_from_onnx",
                verbose=False,
            )
        self.assertIsInstance(model, ort_session.OrtModel)
        self.assertIs(model.hw_config, self.hw_cfg)
        self.assertEqual(captured["kwargs"]["parallel_profile"], "cnn_throughput")
        self.assertEqual(captured["kwargs"]["num_cores"], 2)
        self.assertEqual(captured["kwargs"]["hw_dir"], self.hw_dir_b.resolve())
        self.assertEqual(captured["kwargs"]["output_format"], "custom_op")

    def test_async_pipeline_from_2122e0f_preserved(self) -> None:
        # Public/internal symbols and methods from commit 2122e0f must remain intact.
        self.assertIn("OrtAsyncResult", ort_session.__all__)
        for attr in ("wait", "cancel", "_complete", "_native_callback", "_bind_fallback_future"):
            self.assertTrue(hasattr(ort_session.OrtAsyncResult, attr), attr)
        for attr in ("wait", "cancel"):
            self.assertTrue(hasattr(ort_session._FirstOutputOrtAsyncResult, attr), attr)
        for attr in (
            "_prepare_feed",
            "_session_for_run",
            "run_feed",
            "_fallback_run_feed",
            "_ensure_fallback_executor",
            "_is_native_async_unsupported_error",
            "run_feed_async",
            "run_async",
            "close",
        ):
            self.assertTrue(hasattr(ort_session.OrtModel, attr), attr)

        # Native run_async path + transient error propagation (does NOT disable native async).
        class _NativeAsyncSession:
            def __init__(self) -> None:
                self.async_calls = 0
                self.sync_calls = 0
                self.raise_once: BaseException | None = None

            def run_async(self, output_names, ort_feed, callback, user_data) -> None:
                self.async_calls += 1
                if self.raise_once is not None:
                    exc = self.raise_once
                    self.raise_once = None
                    raise exc
                arr = np.asarray(ort_feed["x"], dtype=np.float32) * 2.0
                callback([arr], user_data, "")

            def run(self, output_names, ort_feed):
                self.sync_calls += 1
                arr = np.asarray(ort_feed["x"], dtype=np.float32) * 3.0
                return [arr]

        def _make_stub_model(fake_sess: object) -> ort_session.OrtModel:
            m = object.__new__(ort_session.OrtModel)
            m._fallback_executor = None
            m._fallback_executor_lock = threading.Lock()
            m._native_async_disabled = False
            m._native_async_disabled_reason = ""
            m.model_path = self.model_path
            m.session = fake_sess
            m.input_names = ["x"]
            m.output_names = ["y"]
            return m

        native_sess = _NativeAsyncSession()
        model = _make_stub_model(native_sess)
        try:
            inp = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
            out_feed = model.run_feed_async({"x": inp}).wait(timeout=5.0)
            np.testing.assert_allclose(out_feed[0], inp * 2.0)

            out_single = model.run_async(inp).wait(timeout=5.0)
            np.testing.assert_allclose(out_single, inp * 2.0)
            self.assertFalse(model._native_async_disabled)
            self.assertEqual(native_sess.async_calls, 2)
            self.assertEqual(native_sess.sync_calls, 0)

            # Transient error propagates without permanently disabling native async.
            native_sess.raise_once = RuntimeError("transient busy error")
            with self.assertRaises(RuntimeError):
                model.run_feed_async({"x": inp})
            self.assertFalse(model._native_async_disabled)

            # Capability error switches permanently to thread-pool fallback.
            native_sess.raise_once = NotImplementedError("run_async not supported")
            out_fb = model.run_async(inp).wait(timeout=5.0)
            np.testing.assert_allclose(out_fb, inp * 3.0)
            self.assertTrue(model._native_async_disabled)
            self.assertEqual(native_sess.sync_calls, 1)
            self.assertIsNotNone(model._fallback_executor)
        finally:
            model.close()
        self.assertIsNone(model.session)
        self.assertIsNone(model._fallback_executor)


if __name__ == "__main__":
    unittest.main()
