#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX Runtime session helpers for LiteNPU CustomOp execution.

Responsibilities:

* Resolve the LiteNPU hardware build directory (``csr.csv``) and load its
  :class:`litenpu.common.HardwareConfig`.
* Locate ``liblitenpu_ort.so`` (explicit ``--plugin``, ``LITENPU_ORT_PLUGIN``
  environment variable, or the hardware build directory).
* Partition an ONNX model into ``com.litenpu::LiteNPUSubgraph`` custom-op
  nodes using :func:`litenpu.adapters.onnxruntime.ep_partitioner.partition_onnx_for_litenpu`
  and cache the result deterministically under ``<work_dir>/partitioned``.
* Create an ``onnxruntime.InferenceSession`` with ``ORT_DISABLE_ALL`` and the
  LiteNPU custom-op library registered on ``CPUExecutionProvider``.

The module is imported as ``litenpu.demo.app_common.inference.onnx.session``.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import threading
from typing import Any

from ..common.hardware import resolve_hardware
from ..common.paths import (
    REPO_ROOT,
    default_work_dir,
    ensure_litenpu_importable,
    resolve_hw_dir,
)

ensure_litenpu_importable()

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402

from litenpu.common import (  # noqa: E402
    HardwareConfig,
    load_hw_config_from_dir,
    serialize_hw_config_manifest,
)

# Public constants ----------------------------------------------------------------------------------

FALLBACK_POLICIES: tuple[str, ...] = ("auto_cpu", "disabled", "force_cpu")
DEFAULT_FALLBACK_POLICY: str = "auto_cpu"
OUTPUT_FORMATS: tuple[str, ...] = ("custom_op", "epcontext")
DEFAULT_OUTPUT_FORMAT: str = "custom_op"
DEFAULT_DEVICE_URI: str = "npu://0"
CACHE_SCHEMA_VERSION: int = 2
_HW_DIR_METADATA_FILES: tuple[tuple[str, ...], ...] = (
    ("hw_manifest.json",),
    ("bundle_manifest.json",),
    ("csr.csv",),
    ("soc", "hw_manifest.json"),
    ("soc", "bundle_manifest.json"),
    ("soc", "csr.csv"),
)

# Lazily imported/cached ep_partitioner symbols so importing session.py stays fast.
_LITENPU_CUSTOM_OP_DOMAIN: str | None = None
_LITENPU_CUSTOM_OP_NAME: str | None = None


def _custom_op_ids() -> tuple[str, str]:
    global _LITENPU_CUSTOM_OP_DOMAIN, _LITENPU_CUSTOM_OP_NAME
    if _LITENPU_CUSTOM_OP_DOMAIN is None or _LITENPU_CUSTOM_OP_NAME is None:
        from litenpu.adapters.onnxruntime.ep_partitioner import (
            LITENPU_CUSTOM_OP_DOMAIN,
            LITENPU_CUSTOM_OP_NAME,
        )

        _LITENPU_CUSTOM_OP_DOMAIN = str(LITENPU_CUSTOM_OP_DOMAIN)
        _LITENPU_CUSTOM_OP_NAME = str(LITENPU_CUSTOM_OP_NAME)
    return _LITENPU_CUSTOM_OP_DOMAIN, _LITENPU_CUSTOM_OP_NAME


# Hardware / plugin discovery ----------------------------------------------------------------------

def _plugin_missing_error(candidate: Path, hw_dir: Path | None, source: str) -> FileNotFoundError:
    odir = hw_dir if hw_dir is not None else candidate.parent
    rebuild_hint = (
        f"Rebuild the ONNX Runtime custom-op plugin with "
        f"`make -C driver OUT_DIR={odir} all ort_plugin` "
        f"(or `make -C adapters/onnxruntime plugin OUT_DIR={odir}`), "
        f"or pass --plugin PATH / set LITENPU_ORT_PLUGIN."
    )
    return FileNotFoundError(
        f"LiteNPU ONNX Runtime plugin not found ({source}: {candidate}). {rebuild_hint}"
    )


def resolve_plugin_path(
    plugin: str | Path | None = None,
    hw_dir: str | Path | None = None,
    *,
    csr_csv: str | Path | None = None,
) -> Path:
    """Resolve ``liblitenpu_ort.so``.

    Resolution order: explicit ``plugin`` argument, ``LITENPU_ORT_PLUGIN``
    environment variable, then ``<hw_dir>/liblitenpu_ort.so``.
    """
    resolved_hw_dir: Path | None = None
    if hw_dir is not None:
        resolved_hw_dir = resolve_hw_dir(hw_dir)
    elif csr_csv is not None:
        resolved_hw_dir = resolve_hw_dir(csr_csv)

    if plugin is not None and str(plugin).strip():
        candidate = Path(str(plugin)).expanduser()
        if not candidate.is_absolute():
            candidate = (Path.cwd() / candidate).resolve()
        else:
            candidate = candidate.resolve()
        if not candidate.is_file():
            raise _plugin_missing_error(candidate, resolved_hw_dir, "explicit --plugin")
        return candidate

    env_value = os.environ.get("LITENPU_ORT_PLUGIN", "").strip()
    if env_value:
        candidate = Path(env_value).expanduser()
        if not candidate.is_absolute():
            candidate = (REPO_ROOT / candidate).resolve()
        else:
            candidate = candidate.resolve()
        if not candidate.is_file():
            raise _plugin_missing_error(
                candidate, resolved_hw_dir, "LITENPU_ORT_PLUGIN environment variable"
            )
        return candidate

    if resolved_hw_dir is None:
        resolved_hw_dir = resolve_hw_dir(None)
    candidate = (resolved_hw_dir / "liblitenpu_ort.so").resolve()
    if not candidate.is_file():
        raise _plugin_missing_error(candidate, resolved_hw_dir, "default hardware build plugin")
    return candidate


# Partitioned model inspection / device-uri helpers ------------------------------------------------

def _set_node_string_attr(node: onnx.NodeProto, name: str, value: str) -> bool:
    """Set/overwrite a STRING attribute on ``node``; return True when changed."""
    encoded = str(value).encode("utf-8")
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == onnx.AttributeProto.STRING and bytes(attr.s) == encoded:
                return False
            attr.type = onnx.AttributeProto.STRING
            attr.s = encoded
            return True
    node.attribute.append(onnx.helper.make_attribute(name, str(value)))
    return True


def _attr_int(node: onnx.NodeProto, name: str) -> int | None:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.INT:
            return int(attr.i)
    return None


def _attr_str(node: onnx.NodeProto, name: str) -> str | None:
    for attr in node.attribute:
        if attr.name == name and attr.type == onnx.AttributeProto.STRING:
            raw = bytes(attr.s)
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return None
    return None


def _custom_nodes(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    domain, op_name = _custom_op_ids()
    return [
        node
        for node in model.graph.node
        if str(node.domain) == domain and str(node.op_type) == op_name
    ]


def _ep_context_nodes(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    from litenpu.adapters.onnxruntime.ep_context import is_litenpu_ep_context_node

    return [node for node in model.graph.node if is_litenpu_ep_context_node(node)]


def inspect_partitioned_model(model_or_path: onnx.ModelProto | str | Path) -> dict[str, Any]:
    """Return a summary of LiteNPU custom-op / EPContext nodes in a partitioned model."""
    if isinstance(model_or_path, onnx.ModelProto):
        model = model_or_path
    else:
        model = onnx.load(str(model_or_path))
    custom = _custom_nodes(model)
    ep_nodes = _ep_context_nodes(model)
    domain, op_name = _custom_op_ids()
    ep_node_ids = {id(n) for n in ep_nodes}
    cpu_ops = [
        str(n.op_type)
        for n in model.graph.node
        if not (str(n.domain) == domain and str(n.op_type) == op_name)
        and id(n) not in ep_node_ids
    ]
    required_features = 0
    num_layers = 0
    arena_bytes = 0
    device_uris: list[str] = []
    for node in custom:
        rf = _attr_int(node, "required_features")
        if rf is not None:
            required_features |= int(rf)
        nl = _attr_int(node, "num_layers")
        if nl is not None:
            num_layers += int(nl)
        ab = _attr_int(node, "arena_bytes")
        if ab is not None:
            arena_bytes = max(arena_bytes, int(ab))
        uri = _attr_str(node, "device_uri")
        if uri:
            device_uris.append(uri)
    if ep_nodes:
        from litenpu.adapters.onnxruntime import ep_context as _ep_context

        for node in ep_nodes:
            if _attr_int(node, _ep_context.epc.EPC_ATTR_EMBED_MODE) == _ep_context.epc.EPC_EMBED_MODE_EMBEDDED:
                for attr in node.attribute:
                    if attr.name == _ep_context.epc.EPC_ATTR_EP_CACHE_CONTEXT and attr.type == onnx.AttributeProto.STRING:
                        try:
                            parsed = _ep_context.parse_and_validate_ep_context_payload(bytes(attr.s))
                            required_features |= int(parsed.required_features)
                        except _ep_context.EpContextError:
                            pass
                        break
    return {
        "custom_ops": len(custom),
        "ep_context_nodes": len(ep_nodes),
        "required_features": int(required_features),
        "num_layers": int(num_layers),
        "arena_bytes": int(arena_bytes),
        "device_uris": device_uris,
        "cpu_ops": cpu_ops,
        "cpu_nodes": len(cpu_ops),
        "input_names": [i.name for i in model.graph.input],
        "output_names": [o.name for o in model.graph.output],
    }


def _ensure_device_uri_in_model(model: onnx.ModelProto, device_uri: str | None) -> bool:
    """Embed ``device_uri`` on every LiteNPU custom node; return True when modified."""
    if device_uri is None or not str(device_uri).strip():
        return False
    uri = str(device_uri).strip()
    changed = False
    for node in _custom_nodes(model):
        if _set_node_string_attr(node, "device_uri", uri):
            changed = True
    return changed


def _normalize_parallel_profile(parallel_profile: str | None) -> str:
    if parallel_profile is None:
        return ""
    return str(parallel_profile).strip()


def _normalize_num_cores(num_cores: int | None) -> int | None:
    if num_cores is None:
        return None
    if isinstance(num_cores, bool) or not isinstance(num_cores, int):
        raise TypeError(
            f"num_cores must be a positive int or None, got {type(num_cores).__name__}"
        )
    if num_cores < 1:
        raise ValueError(f"num_cores must be >= 1, got {num_cores}")
    return int(num_cores)


def _normalize_output_format(output_format: str | None) -> str:
    raw = (
        DEFAULT_OUTPUT_FORMAT
        if output_format is None
        else str(output_format).strip().lower()
    )
    if not raw:
        raw = DEFAULT_OUTPUT_FORMAT
    if raw not in OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output_format {output_format!r}; expected one of "
            f"{', '.join(OUTPUT_FORMATS)}."
        )
    return raw


def _normalize_hw_dir(hw_dir: str | Path | None) -> Path | None:
    if hw_dir is None:
        return None
    raw = str(hw_dir).strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve(strict=False)
    if candidate.is_file() and candidate.name.lower().endswith(".csv"):
        candidate = candidate.parent
    elif not candidate.exists() and candidate.name.lower() == "csr.csv":
        candidate = candidate.parent
    return candidate


def _hw_dir_cache_identity(hw_dir: str | Path | None) -> str:
    """Return a normalized SHA-256 identity for ``hw_dir`` (empty if unset).

    Hashes the canonical directory path plus any present board metadata files
    (``hw_manifest.json``, ``bundle_manifest.json``, ``csr.csv``, including
    under ``soc/``) so distinct build directories never collide, in-place
    hardware metadata rebuilds invalidate stale cache entries, and raw host
    absolute paths are never embedded verbatim in cache-key metadata.
    """
    resolved = _normalize_hw_dir(hw_dir)
    if resolved is None:
        return ""
    hasher = hashlib.sha256()
    hasher.update(b"hw_dir\0")
    hasher.update(os.path.normcase(str(resolved)).encode("utf-8"))
    for rel_parts in _HW_DIR_METADATA_FILES:
        meta_path = resolved.joinpath(*rel_parts)
        try:
            if meta_path.is_file():
                hasher.update(b"\0meta\0")
                hasher.update("/".join(rel_parts).encode("utf-8"))
                hasher.update(b"\0")
                hasher.update(meta_path.read_bytes())
        except OSError:
            continue
    return hasher.hexdigest()


def _has_partitioned_nodes(model: onnx.ModelProto, output_format: str) -> bool:
    if output_format == DEFAULT_OUTPUT_FORMAT:
        return bool(_custom_nodes(model))
    return bool(_ep_context_nodes(model))


def _cache_key_payload(
    onnx_path: str | Path,
    hw_config: HardwareConfig,
    fallback_policy: str,
    device_uri: str | None,
    *,
    parallel_profile: str | None = None,
    num_cores: int | None = None,
    hw_dir: str | Path | None = None,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> dict[str, Any]:
    resolved_model = Path(onnx_path).expanduser().resolve()
    stat = resolved_model.stat()
    policy = str(fallback_policy or DEFAULT_FALLBACK_POLICY).strip().lower()
    return {
        "cache_schema": CACHE_SCHEMA_VERSION,
        "model_path": str(resolved_model),
        "model_mtime_ns": int(stat.st_mtime_ns),
        "model_size": int(stat.st_size),
        "hw_config": serialize_hw_config_manifest(hw_config),
        "fallback_policy": policy,
        "device_uri": "" if device_uri is None else str(device_uri).strip(),
        "parallel_profile": _normalize_parallel_profile(parallel_profile),
        "num_cores": _normalize_num_cores(num_cores),
        "hw_dir": _hw_dir_cache_identity(hw_dir),
        "output_format": _normalize_output_format(output_format),
    }


def _cache_key(
    onnx_path: str | Path,
    hw_config: HardwareConfig,
    fallback_policy: str,
    device_uri: str | None,
    *,
    parallel_profile: str | None = None,
    num_cores: int | None = None,
    hw_dir: str | Path | None = None,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> str:
    payload = _cache_key_payload(
        onnx_path,
        hw_config,
        fallback_policy,
        device_uri,
        parallel_profile=parallel_profile,
        num_cores=num_cores,
        hw_dir=hw_dir,
        output_format=output_format,
    )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def partition_and_cache_onnx(
    onnx_path: str | Path,
    hw_config: HardwareConfig,
    fallback_policy: str = DEFAULT_FALLBACK_POLICY,
    device_uri: str | None = DEFAULT_DEVICE_URI,
    work_dir: str | Path | None = None,
    *,
    parallel_profile: str | None = None,
    num_cores: int | None = None,
    hw_dir: str | Path | None = None,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    verbose: bool = True,
    refresh: bool = False,
) -> Path:
    """Partition ``onnx_path`` for LiteNPU and return a cached partitioned ONNX path.

    The cache lives under ``<work_dir>/partitioned/<stem>_<hash>.onnx`` and is
    keyed by the model path, mtime, size, hardware geometry/features
    (``serialize_hw_config_manifest``), ``fallback_policy``, ``device_uri``,
    ``parallel_profile``, ``num_cores``, normalized ``hw_dir`` identity, and
    ``output_format``. Existing valid partitioned models are reused; stale
    cache files without expected partitioned nodes are rebuilt.
    """
    model_path = Path(onnx_path).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    model_path = model_path.resolve()

    if not isinstance(hw_config, HardwareConfig):
        raise TypeError(
            f"hw_config must be litenpu.common.HardwareConfig, got {type(hw_config).__name__}"
        )

    policy = str(fallback_policy or DEFAULT_FALLBACK_POLICY).strip().lower()
    if policy not in FALLBACK_POLICIES:
        raise ValueError(
            f"Unsupported fallback_policy {fallback_policy!r}; expected one of "
            f"{', '.join(FALLBACK_POLICIES)}."
        )
    uri_value = None if device_uri is None else str(device_uri).strip()
    if uri_value == "":
        uri_value = None
    profile_value = _normalize_parallel_profile(parallel_profile) or None
    cores_value = _normalize_num_cores(num_cores)
    resolved_hw_dir = _normalize_hw_dir(hw_dir)
    format_value = _normalize_output_format(output_format)

    wd = default_work_dir() if work_dir is None else Path(work_dir).expanduser()
    wd.mkdir(parents=True, exist_ok=True)
    partition_dir = wd / "partitioned"
    partition_dir.mkdir(parents=True, exist_ok=True)

    digest = _cache_key(
        model_path,
        hw_config,
        policy,
        uri_value,
        parallel_profile=profile_value,
        num_cores=cores_value,
        hw_dir=resolved_hw_dir,
        output_format=format_value,
    )
    cache_path = partition_dir / f"{model_path.stem}_{digest[:16]}.onnx"

    cache_valid = False
    if not refresh and cache_path.is_file():
        try:
            if cache_path.stat().st_size > 0:
                cached_model = onnx.load(str(cache_path))
                if _has_partitioned_nodes(cached_model, format_value):
                    changed = (
                        _ensure_device_uri_in_model(cached_model, uri_value)
                        if format_value == DEFAULT_OUTPUT_FORMAT
                        else False
                    )
                    if changed:
                        tmp_cached = cache_path.with_name(
                            f".{cache_path.name}.{os.getpid()}.tmp"
                        )
                        onnx.save(cached_model, str(tmp_cached))
                        os.replace(tmp_cached, cache_path)
                    cache_valid = True
                    info = inspect_partitioned_model(cached_model)
                    if verbose:
                        print(
                            f"[onnx-session] partitioned model cache hit: {cache_path} "
                            f"custom_ops={info['custom_ops']} "
                            f"required_features={info['required_features']}",
                            flush=True,
                        )
        except Exception:
            # Corrupt/unreadable cache entries are rebuilt below.
            cache_valid = False

    if not cache_valid:
        from litenpu.adapters.onnxruntime.ep_partitioner import partition_onnx_for_litenpu

        if uri_value is not None:
            os.environ["LITENPU_DEVICE_URI"] = uri_value
        part_kwargs: dict[str, Any] = {
            "hw_config": hw_config,
            "fallback_policy": policy,
            "device_uri": uri_value,
            "parallel_profile": profile_value,
            "num_cores": cores_value,
            "hw_dir": resolved_hw_dir,
        }
        sig = inspect.signature(partition_onnx_for_litenpu)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if "output_format" in params or has_var_kw:
            part_kwargs["output_format"] = format_value
        elif format_value != DEFAULT_OUTPUT_FORMAT:
            raise ValueError(
                f"partition_onnx_for_litenpu does not support "
                f"output_format={format_value!r}."
            )
        part_model = partition_onnx_for_litenpu(
            str(model_path),
            **part_kwargs,
        )
        info = inspect_partitioned_model(part_model)
        if not _has_partitioned_nodes(part_model, format_value):
            if format_value == DEFAULT_OUTPUT_FORMAT:
                domain, op_name = _custom_op_ids()
                raise RuntimeError(
                    f"No {domain}::{op_name} custom-op nodes were produced when partitioning "
                    f"{model_path} (fallback_policy={policy}, features={hw_config.features}). "
                    "Check the hardware features/geometry and try --fallback-policy auto_cpu."
                )
            raise RuntimeError(
                f"No EPContext nodes were produced when partitioning {model_path} "
                f"(output_format={format_value}, fallback_policy={policy}, "
                f"features={hw_config.features})."
            )
        if format_value == DEFAULT_OUTPUT_FORMAT and _ensure_device_uri_in_model(
            part_model, uri_value
        ):
            info = inspect_partitioned_model(part_model)
        tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
        try:
            onnx.save(part_model, str(tmp_path))
            os.replace(tmp_path, cache_path)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
        if uri_value is not None:
            os.environ["LITENPU_DEVICE_URI"] = uri_value
        if verbose:
            print(
                f"[onnx-session] partitioned model written: {cache_path} "
                f"custom_ops={info['custom_ops']} "
                f"required_features={info['required_features']} "
                f"fallback_policy={policy} "
                f"output_format={format_value}",
                flush=True,
            )

    if not cache_path.is_file():
        raise FileNotFoundError(f"Partitioned ONNX cache file was not created: {cache_path}")
    return cache_path


# ONNX Runtime session -----------------------------------------------------------------------------

class OrtAsyncResult:
    """Waitable result for :meth:`OrtModel.run_feed_async`.

    Native ORT ``InferenceSession.run_async`` callbacks run on an ORT C++ thread;
    the callback stores outputs or the error string and signals an event. The
    fallback path (when ``run_async`` is unavailable) runs synchronous
    ``session.run`` on a bounded thread pool and uses the same wait interface.
    """

    def __init__(
        self,
        session: Any,
        feed_ref: Any,
        ort_feed: Mapping[str, Any],
    ) -> None:
        self._session = session
        self._feed_ref = feed_ref
        self._ort_feed = dict(ort_feed)
        self._event = threading.Event()
        self._outputs: list[np.ndarray] | None = None
        self._error: BaseException | None = None
        self._future: Future | None = None
        self._lock = threading.Lock()

    def _complete(
        self,
        outputs: list[np.ndarray] | None = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            self._outputs = outputs
            self._error = error
            self._ort_feed = {}
            self._feed_ref = None
        self._event.set()

    def _native_callback(self, results: Any, _user_data: Any, err: str) -> None:
        try:
            if err:
                self._complete(
                    error=RuntimeError(f"ONNX Runtime async inference failed: {err}")
                )
                return
            outputs = [np.asarray(out) for out in (results or [])]
            self._complete(outputs=outputs)
        except BaseException as exc:  # Never let an exception cross into ORT C++
            try:
                self._complete(error=exc)
            except BaseException:
                self._event.set()

    def _bind_fallback_future(self, future: Future) -> None:
        self._future = future

        def _done(done_future: Future) -> None:
            try:
                raw_outputs = done_future.result()
                outputs = [np.asarray(out) for out in raw_outputs]
                self._complete(outputs=outputs)
            except BaseException as exc:
                self._complete(error=exc)

        try:
            future.add_done_callback(_done)
        except BaseException as exc:
            self._complete(error=exc)

    def wait(self, timeout: float | None = None) -> list[np.ndarray]:
        """Wait for completion and return all output arrays in model order."""
        if not self._event.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for ONNX Runtime async inference.")
        if self._error is not None:
            raise self._error
        outputs = self._outputs
        return list(outputs) if outputs is not None else []

    def cancel(self) -> bool:
        """Best-effort cancellation (only queued fallback work can be cancelled)."""
        future = self._future
        if future is None:
            return False
        try:
            return bool(future.cancel())
        except Exception:
            return False


class _FirstOutputOrtAsyncResult:
    """Single-output wrapper matching the vision demo async handle protocol."""

    def __init__(self, inner: OrtAsyncResult) -> None:
        self._inner = inner

    def wait(self, timeout: float | None = None) -> np.ndarray:
        outputs = self._inner.wait(timeout=timeout)
        if not outputs:
            raise RuntimeError("ONNX Runtime returned no outputs.")
        return outputs[0]

    def cancel(self) -> bool:
        return self._inner.cancel()


class OrtModel:
    """Thin wrapper around an ``onnxruntime.InferenceSession`` with LiteNPU custom ops.

    The constructor accepts an already-partitioned ONNX file containing at
    least one ``com.litenpu::LiteNPUSubgraph`` node. Use :meth:`from_onnx` to
    partition and cache an original ONNX model first.
    """

    def __init__(
        self,
        partitioned_model_path: str | Path,
        *,
        plugin: str | Path | None = None,
        csr_csv: str | Path | None = None,
        hw_dir: str | Path | None = None,
        device_uri: str | None = DEFAULT_DEVICE_URI,
        fallback_policy: str = DEFAULT_FALLBACK_POLICY,
        require_custom_ops: bool = True,
        use_host_iobinding: bool = False,
    ) -> None:
        self._fallback_executor: ThreadPoolExecutor | None = None
        self._fallback_executor_lock = threading.Lock()
        self._native_async_disabled = False
        self._native_async_disabled_reason = ""
        # Opt-in A2.4 experiment (default OFF): HOST CPU IoBinding only
        # (pre-bound contiguous host NumPy input buffers via bind_cpu_input and
        # CPU output binding via bind_output(..., device_type="cpu")). This is
        # NOT device zero-copy; device-resident IoBinding belongs strictly to
        # Stage 3B ORT >= 1.23 Plugin EP.
        self.use_host_iobinding: bool = bool(use_host_iobinding)
        self._host_iobinding_lock = threading.Lock()
        self._host_iobinding_inputs: dict[str, np.ndarray] = {}
        self._host_iobinding: Any = None
        self.model_path = Path(partitioned_model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Partitioned ONNX model not found: {self.model_path}")

        # Validate the partitioned graph before handing it to ORT.
        self.partition_info: dict[str, Any] = inspect_partitioned_model(self.model_path)
        self.custom_ops: int = int(self.partition_info["custom_ops"])
        if require_custom_ops and self.custom_ops < 1:
            domain, op_name = _custom_op_ids()
            raise RuntimeError(
                f"Model {self.model_path} contains no {domain}::{op_name} custom-op node; "
                "refusing to run a CPU-only partitioned model. Pass an original ONNX model "
                "to partition_and_cache_onnx()/OrtModel.from_onnx() with a compatible HW config."
            )

        # Resolve plugin: explicit path, env var, or <hw_dir>/liblitenpu_ort.so.
        # Pure-CPU models opened with require_custom_ops=False and no explicit
        # plugin/hw_dir/env may skip custom-op plugin registration.
        resolved_hw_dir: Path | None = None
        if hw_dir is not None:
            resolved_hw_dir = resolve_hw_dir(hw_dir)
        elif csr_csv is not None:
            resolved_hw_dir = resolve_hw_dir(csr_csv)
        has_plugin_source = (
            plugin is not None
            or bool(os.environ.get("LITENPU_ORT_PLUGIN", "").strip())
            or resolved_hw_dir is not None
        )
        self.plugin_path: Path | None
        if require_custom_ops or self.custom_ops > 0 or has_plugin_source:
            if has_plugin_source:
                self.plugin_path = resolve_plugin_path(plugin, resolved_hw_dir)
            else:
                self.plugin_path = resolve_plugin_path(None, None)
        else:
            self.plugin_path = None

        # Determine and export the effective device URI before creating the ORT session.
        embedded_uris = list(self.partition_info.get("device_uris", []))
        effective_uri: str | None
        if device_uri is not None and str(device_uri).strip():
            effective_uri = str(device_uri).strip()
        elif embedded_uris:
            effective_uri = embedded_uris[0]
        else:
            effective_uri = None
        if effective_uri is not None:
            os.environ["LITENPU_DEVICE_URI"] = effective_uri
        self.device_uri: str = effective_uri or os.environ.get("LITENPU_DEVICE_URI", "")
        self.fallback_policy: str = str(fallback_policy)

        if self.plugin_path is not None and not self.plugin_path.is_file():
            raise _plugin_missing_error(self.plugin_path, resolved_hw_dir, "resolved plugin")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if self.plugin_path is not None:
            sess_options.register_custom_ops_library(str(self.plugin_path))
        try:
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to create ONNX Runtime session for {self.model_path} "
                f"(plugin={self.plugin_path}, device={self.device_uri or 'auto'}): {exc}"
            ) from exc

        ort_inputs = list(self.session.get_inputs())
        ort_outputs = list(self.session.get_outputs())
        self.input_names: list[str] = [str(i.name) for i in ort_inputs]
        self.output_names: list[str] = [str(o.name) for o in ort_outputs]
        self.input_shapes: list[list[Any]] = [list(i.shape) for i in ort_inputs]
        self.output_shapes: list[list[Any]] = [list(o.shape) for o in ort_outputs]
        self.input_types: list[str] = [str(i.type) for i in ort_inputs]
        self.output_types: list[str] = [str(o.type) for o in ort_outputs]

    @property
    def input_shape(self) -> list[Any]:
        """Shape of the first model input (convenience for single-input models)."""
        return self.input_shapes[0] if self.input_shapes else []

    @property
    def output_shape(self) -> list[Any]:
        """Shape of the first model output (convenience for single-output models)."""
        return self.output_shapes[0] if self.output_shapes else []

    @classmethod
    def from_onnx(
        cls,
        onnx_path: str | Path,
        *,
        hw_config: HardwareConfig | None = None,
        csr_csv: str | Path | None = None,
        hw_dir: str | Path | None = None,
        plugin: str | Path | None = None,
        fallback_policy: str = DEFAULT_FALLBACK_POLICY,
        device_uri: str | None = DEFAULT_DEVICE_URI,
        work_dir: str | Path | None = None,
        parallel_profile: str | None = None,
        num_cores: int | None = None,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        verbose: bool = True,
        refresh: bool = False,
        use_host_iobinding: bool = False,
    ) -> "OrtModel":
        """Partition ``onnx_path`` (with caching) and return an :class:`OrtModel`."""
        resolved_hw_dir: Path | None = None
        if hw_dir is not None:
            resolved_hw_dir = resolve_hw_dir(hw_dir)
        elif csr_csv is not None:
            resolved_hw_dir = resolve_hw_dir(csr_csv)
        elif hw_config is None or plugin is None:
            resolved_hw_dir = resolve_hw_dir(None)

        cfg = hw_config
        if cfg is None:
            if resolved_hw_dir is None:
                resolved_hw_dir, cfg = resolve_hardware(csr_csv)
            else:
                cfg = load_hw_config_from_dir(resolved_hw_dir / "csr.csv")
        plugin_path = resolve_plugin_path(plugin, resolved_hw_dir)
        partitioned = partition_and_cache_onnx(
            onnx_path,
            cfg,
            fallback_policy,
            device_uri,
            work_dir,
            parallel_profile=parallel_profile,
            num_cores=num_cores,
            hw_dir=resolved_hw_dir,
            output_format=output_format,
            verbose=verbose,
            refresh=refresh,
        )
        model = cls(
            partitioned,
            plugin=plugin_path,
            hw_dir=resolved_hw_dir,
            device_uri=device_uri,
            fallback_policy=fallback_policy,
            use_host_iobinding=bool(use_host_iobinding),
        )
        model.hw_config = cfg
        return model

    def _prepare_feed(self, feed: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(feed, Mapping):
            raise TypeError(f"run_feed expects a mapping of input name -> array, got {type(feed).__name__}")
        if not feed:
            raise ValueError("run_feed requires a non-empty input feed mapping.")
        unknown = [str(k) for k in feed.keys() if str(k) not in self.input_names]
        if unknown:
            raise ValueError(
                f"Unknown input name(s) {unknown}; model expects {self.input_names}."
            )
        missing = [name for name in self.input_names if name not in feed]
        if missing:
            raise ValueError(
                f"Missing required input(s) {missing}; model expects {self.input_names}."
            )
        ort_feed: dict[str, Any] = {}
        for name in self.input_names:
            value = feed[name]
            if isinstance(value, np.ndarray):
                ort_feed[name] = np.ascontiguousarray(value)
            else:
                ort_feed[name] = value
        return ort_feed

    def _session_for_run(self):
        session = getattr(self, "session", None)
        if session is None:
            raise RuntimeError("OrtModel is closed.")
        return session

    def _run_feed_host_iobinding(
        self, session: Any, ort_feed: Mapping[str, Any]
    ) -> list[np.ndarray]:
        """Run one forward pass via ORT **HOST CPU** ``IOBinding`` (opt-in A2.4).

        Binds pre-allocated contiguous host CPU NumPy input buffers
        (``bind_cpu_input``) and host CPU outputs (``bind_output(...,
        device_type="cpu")``). This is **HOST CPU IoBinding only** — NOT device
        zero-copy; device-resident IoBinding belongs strictly to Stage 3B ORT
        ``>= 1.23`` Plugin EP.
        """
        lock = getattr(self, "_host_iobinding_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._host_iobinding_lock = lock
        with lock:
            iob = getattr(self, "_host_iobinding", None)
            inputs_cache = getattr(self, "_host_iobinding_inputs", None)
            if inputs_cache is None:
                inputs_cache = {}
                self._host_iobinding_inputs = inputs_cache
            if iob is None:
                iob = session.io_binding()
                self._host_iobinding = iob
                inputs_cache.clear()
            for name in self.input_names:
                raw_val = ort_feed[name]
                arr = (
                    np.ascontiguousarray(raw_val)
                    if isinstance(raw_val, np.ndarray)
                    else np.ascontiguousarray(np.asarray(raw_val))
                )
                buf = inputs_cache.get(name)
                if (
                    buf is not None
                    and buf.shape == arr.shape
                    and buf.dtype == arr.dtype
                    and buf.flags["C_CONTIGUOUS"]
                ):
                    np.copyto(buf, arr)
                else:
                    buf = np.empty(arr.shape, dtype=arr.dtype, order="C")
                    np.copyto(buf, arr)
                    inputs_cache[name] = buf
                    iob.bind_cpu_input(name, buf)
            if hasattr(iob, "clear_binding_outputs"):
                iob.clear_binding_outputs()
            for out_name in self.output_names:
                iob.bind_output(out_name, device_type="cpu")
            session.run_with_iobinding(iob)
            outputs = iob.copy_outputs_to_cpu()
            return [np.asarray(out) for out in outputs]

    def run_feed(self, feed: Mapping[str, Any]) -> list[np.ndarray]:
        """Run the session with an explicit input feed dict and return all outputs."""
        ort_feed = self._prepare_feed(feed)
        session = self._session_for_run()
        if getattr(self, "use_host_iobinding", False):
            return self._run_feed_host_iobinding(session, ort_feed)
        outputs = session.run(self.output_names, ort_feed)
        return [np.asarray(out) for out in outputs]

    def _fallback_run_feed(
        self, session: Any, ort_feed: Mapping[str, Any]
    ) -> list[np.ndarray]:
        outputs = session.run(self.output_names, dict(ort_feed))
        return [np.asarray(out) for out in outputs]

    def _ensure_fallback_executor(self) -> ThreadPoolExecutor:
        with self._fallback_executor_lock:
            if self._fallback_executor is None:
                self._fallback_executor = ThreadPoolExecutor(
                    max_workers=4,
                    thread_name_prefix="litenpu-ort-async",
                )
            return self._fallback_executor

    @staticmethod
    def _is_native_async_unsupported_error(exc: BaseException) -> bool:
        """Only classify genuine capability/not-supported errors as permanent."""
        if isinstance(exc, (AttributeError, NotImplementedError)):
            return True
        text = str(exc).strip().lower()
        if not text:
            return False
        markers = (
            "not supported",
            "unsupported",
            "not implemented",
            "not available",
            "unavailable",
            "does not support",
        )
        return any(marker in text for marker in markers)

    def run_feed_async(self, feed: Mapping[str, Any]) -> OrtAsyncResult:
        """Submit an explicit input feed asynchronously and return a waitable result.

        Uses ``InferenceSession.run_async`` when available (native ORT async
        execution; multiple concurrent submissions on the same session are
        supported by ORT). If native ``run_async`` is missing or reports a
        genuine capability/not-supported error, falls back to a bounded thread
        pool calling synchronous ``session.run`` while preserving the exact same
        waitable contract. Malformed input and transient submission errors are
        propagated directly without disabling native async for the session.
        """
        ort_feed = self._prepare_feed(feed)
        session = self._session_for_run()
        result = OrtAsyncResult(session, feed, ort_feed)
        native_run_async = getattr(session, "run_async", None)
        if callable(native_run_async) and not self._native_async_disabled:
            try:
                native_run_async(
                    self.output_names,
                    ort_feed,
                    result._native_callback,
                    result,
                )
                return result
            except Exception as exc:
                if not self._is_native_async_unsupported_error(exc):
                    raise
                # Native async unsupported for this session/provider; switch
                # permanently to the thread-pool fallback.
                self._native_async_disabled = True
                self._native_async_disabled_reason = str(exc)
        executor = self._ensure_fallback_executor()
        future = executor.submit(
            self._fallback_run_feed, session, dict(ort_feed)
        )
        result._bind_fallback_future(future)
        return result

    def run(self, input_array: Any) -> np.ndarray:
        """Run a single-input model and return its first output as a NumPy array."""
        if len(self.input_names) != 1:
            raise ValueError(
                f"OrtModel.run() requires a single-input model, but {self.model_path.name} "
                f"has inputs {self.input_names}; use run_feed(feed) instead."
            )
        if isinstance(input_array, Mapping):
            outputs = self.run_feed(input_array)
        else:
            arr = np.ascontiguousarray(input_array)
            outputs = self.run_feed({self.input_names[0]: arr})
        if not outputs:
            raise RuntimeError("ONNX Runtime returned no outputs.")
        return outputs[0]

    def run_async(self, input_array: Any) -> _FirstOutputOrtAsyncResult:
        """Submit a single-input model asynchronously; wait() returns first output."""
        if len(self.input_names) != 1:
            raise ValueError(
                f"OrtModel.run_async() requires a single-input model, but "
                f"{self.model_path.name} has inputs {self.input_names}; use "
                "run_feed_async(feed) instead."
            )
        if isinstance(input_array, Mapping):
            inner = self.run_feed_async(input_array)
        else:
            arr = np.ascontiguousarray(input_array)
            inner = self.run_feed_async({self.input_names[0]: arr})
        return _FirstOutputOrtAsyncResult(inner)

    def close(self) -> None:
        """Release the underlying ONNX Runtime session reference (idempotent)."""
        iob_inputs = getattr(self, "_host_iobinding_inputs", None)
        if isinstance(iob_inputs, dict):
            iob_inputs.clear()
        if hasattr(self, "_host_iobinding"):
            self._host_iobinding = None
        session = getattr(self, "session", None)
        if session is not None:
            try:
                del session
            finally:
                self.session = None  # type: ignore[assignment]
        executor = getattr(self, "_fallback_executor", None)
        self._fallback_executor = None
        if executor is not None:
            try:
                executor.shutdown(wait=True)
            except Exception:
                pass


# CPU reference helper -----------------------------------------------------------------------------

def cpu_reference_output(onnx_path: str | Path, input_array: Any) -> np.ndarray:
    """Run ``onnx_path`` on plain ORT ``CPUExecutionProvider`` (no LiteNPU plugin).

    ``input_array`` is either a single NumPy array for single-input models or a
    mapping of ``input name -> array``. Returns the first model output.
    """
    model_path = Path(onnx_path).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        str(model_path.resolve()),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    ort_inputs = list(session.get_inputs())
    ort_outputs = list(session.get_outputs())
    if not ort_outputs:
        raise RuntimeError(f"ONNX model {model_path} has no outputs.")
    if isinstance(input_array, Mapping):
        feed = {
            str(k): np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v
            for k, v in input_array.items()
        }
    else:
        if len(ort_inputs) != 1:
            raise ValueError(
                f"cpu_reference_output() requires a feed mapping for multi-input model "
                f"{model_path} (inputs: {[i.name for i in ort_inputs]})."
            )
        feed = {str(ort_inputs[0].name): np.ascontiguousarray(input_array)}
    outputs = session.run([str(ort_outputs[0].name)], feed)
    return np.asarray(outputs[0])


# Shared CLI argument helper -----------------------------------------------------------------------

def add_session_arguments(parser: Any, *, include_work_dir: bool = True) -> None:
    """Add the standard LiteNPU ORT session CLI flags to ``parser``."""
    parser.add_argument(
        "--csr-csv",
        type=Path,
        default=None,
        help="LiteNPU hardware csr.csv file or build directory (default: auto-discover).",
    )
    parser.add_argument(
        "--plugin",
        type=Path,
        default=None,
        help="Path to liblitenpu_ort.so (default: $LITENPU_ORT_PLUGIN or <hw_dir>/liblitenpu_ort.so).",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE_URI,
        help=f"LiteNPU device URI (default: {DEFAULT_DEVICE_URI}).",
    )
    parser.add_argument(
        "--fallback-policy",
        choices=FALLBACK_POLICIES,
        default=DEFAULT_FALLBACK_POLICY,
        help=f"Partitioner CPU fallback policy (default: {DEFAULT_FALLBACK_POLICY}).",
    )
    if include_work_dir:
        parser.add_argument(
            "--work-dir",
            type=Path,
            default=None,
            help="Scratch/output directory (default: build/inference_demo).",
        )


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "DEFAULT_DEVICE_URI",
    "DEFAULT_FALLBACK_POLICY",
    "DEFAULT_OUTPUT_FORMAT",
    "FALLBACK_POLICIES",
    "OUTPUT_FORMATS",
    "OrtAsyncResult",
    "OrtModel",
    "add_session_arguments",
    "cpu_reference_output",
    "inspect_partitioned_model",
    "partition_and_cache_onnx",
    "resolve_hardware",
    "resolve_plugin_path",
]
