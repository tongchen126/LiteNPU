#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-stdlib thin orchestration layer for running upstream ``llama.cpp`` on LiteNPU.

This package intentionally depends ONLY on the Python standard library so it
can launch ``llama-cli``, ``llama-completion``, and ``llama-server`` with
``libggml-litenpu.so`` without pulling in ONNX Runtime, NumPy, FastAPI, or
``software/llm/``.
"""

from .launcher import (
    LITENPU_MONITOR_MAX_CORES,
    LITENPU_MONITOR_MAX_DEVICES,
    VALID_URI_SCHEMES,
    ArtifactPaths,
    GgufMetadata,
    LaunchPlan,
    LitenpuMonitorCore,
    LitenpuMonitorDeviceDesc,
    LitenpuMonitorInfo,
    LitenpuMonitorSnapshot,
    NpuDeviceInfo,
    add_common_args,
    build_int_range_regex,
    build_launch_plan,
    compute_layer_partitions,
    compute_tensor_split,
    discover_artifacts,
    discover_npu_devices,
    format_launch_plan,
    get_build_dir,
    get_repo_root,
    inspect_gguf_metadata,
    parse_tensor_split,
    parse_uri_list,
    resolve_llama_binary,
    run_launch_plan,
    split_passthrough_args,
    validate_device_uri,
)

__all__ = [
    "LITENPU_MONITOR_MAX_CORES",
    "LITENPU_MONITOR_MAX_DEVICES",
    "VALID_URI_SCHEMES",
    "ArtifactPaths",
    "GgufMetadata",
    "LaunchPlan",
    "LitenpuMonitorCore",
    "LitenpuMonitorDeviceDesc",
    "LitenpuMonitorInfo",
    "LitenpuMonitorSnapshot",
    "NpuDeviceInfo",
    "add_common_args",
    "build_int_range_regex",
    "build_launch_plan",
    "compute_layer_partitions",
    "compute_tensor_split",
    "discover_artifacts",
    "discover_npu_devices",
    "format_launch_plan",
    "get_build_dir",
    "get_repo_root",
    "inspect_gguf_metadata",
    "parse_tensor_split",
    "parse_uri_list",
    "resolve_llama_binary",
    "run_launch_plan",
    "split_passthrough_args",
    "validate_device_uri",
]
