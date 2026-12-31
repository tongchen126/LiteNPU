#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Host ``mock://`` probe for the CURRENT bare-metal main shared driver/common path.

Compiles ``test/profiling/baremetal_runner_probe.c`` with
``-DLITENPU_PROFILE_BAREMETAL=1`` and **without** ``linux_platform.c`` /
``linux_file_io.c`` / ``backend_baremetal.c`` so that:

* ``dev->hooks.host_alloc == NULL`` (no host platform-hooks provider registered),
  forcing shared ``driver/common`` (BO/scheduler/runner) onto its static bare-metal pools,
* the in-tree ``backend_mock.c`` + ``mock_tile_exec.c`` backend executes the tile
  work on the host (no MMIO, CSR, kernel, or FPGA needed),
* the probe runs the same runner-centric flow as ``deploy/baremetal/main.c``:
  ``litenpu_open_uri("mock://") -> litenpu_runner_create ->
  litenpu_bo_alloc -> litenpu_runner_run -> litenpu_runner_run_batch_bo`` with
  raw quantized tensors and 64B-aligned BOs.

Limitations: the mock backend replaces ``backend_baremetal.c`` (no MMIO, IRQ/WFI,
CSR timebase, or real D-Cache/L2 flush cost), and host timings are wall-clock only.
Static pool limits (``LITENPU_PROFILE_BAREMETAL`` macros, ``sizeof(device)+BO+job``
pool budget, static runner-slot capacity/exhaustion enforcement) are compiled and checked.
The probe exercises the production default ``enable_hw_baking=true`` path with baked
graph descriptors and runtime/hybrid streaming scratch in disjoint buffers (so
``pure_hw_single_seg`` and repeated-run/batch baked metrics are not masked).  It also
checks ``litenpu_model_load_buffer(..., copy_pkg_blob=false)`` against the shared
driver/common static model pool.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np

from litenpu.common import HardwareConfig, get_build_dir, get_tool_env
from litenpu.compiler import CompiledPackage
from test.profiling.catalog import repo_root


def _cache_dir() -> Path:
    return get_build_dir("profiling", "_cache", "baremetal_runner_probe")


def _manifest_source_paths(manifest_path: Path, var_name: str) -> list[Path]:
    text = manifest_path.read_text(encoding="utf-8").replace("\\\n", " ")
    match = re.search(rf"(?m)^\s*{re.escape(var_name)}\s*:?=\s*(.+)$", text)
    if match is None:
        raise RuntimeError(f"{var_name} missing from canonical driver/sources.mk")
    rels = re.findall(r"(?:common|backends)/[A-Za-z0-9_]+\.c", match.group(1))
    if not rels:
        raise RuntimeError(f"{var_name} lists no C sources in canonical driver/sources.mk")
    return [manifest_path.parent / rel for rel in rels]


def _sources() -> tuple[list[Path], list[Path]]:
    root = repo_root()
    inc = root / "driver" / "include"
    int_inc = inc / "internal"
    common = root / "driver" / "common"
    backends = root / "driver" / "backends"
    include_dirs = [inc, int_inc, common, backends]
    manifest = root / "driver" / "sources.mk"
    srcs = (
        sorted(common.glob("*.c"))
        + _manifest_source_paths(manifest, "LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    )
    return include_dirs, srcs


def _header_deps(include_dirs: list[Path]) -> list[Path]:
    root = repo_root()
    seen: dict[Path, Path] = {}
    for d in include_dirs:
        if not d.is_dir():
            continue
        for hfile in sorted(d.rglob("*.h")):
            seen[hfile.resolve()] = hfile
    return sorted(seen.values(), key=lambda p: p.as_posix())


def ensure_baremetal_runner_probe_binary(*, force: bool = False) -> Path:
    cache = _cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parent / "baremetal_runner_probe.c"
    include_dirs, dep_srcs = _sources()
    header_deps = _header_deps(include_dirs)
    bin_path = cache / "litenpu_baremetal_runner_probe"
    stamp_path = cache / "litenpu_baremetal_runner_probe.stamp.json"
    flags = [
        "-std=gnu99", "-D_DEFAULT_SOURCE", "-D_POSIX_C_SOURCE=200809L",
        "-DLITENPU_PROFILE_BAREMETAL=1",
        "-O2", "-Wall", "-Wextra", "-Werror",
    ]
    h = hashlib.sha256()
    h.update(src.read_bytes())
    for p in dep_srcs:
        st = p.stat()
        h.update(f"{p.parent.name}/{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    root = repo_root()
    for p in header_deps:
        st = p.stat()
        rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else p.name
        h.update(f"hdr:{rel}:{st.st_size}:{st.st_mtime_ns}:".encode())
        h.update(p.read_bytes())
    h.update(" ".join(flags).encode())
    digest = h.hexdigest()
    if not force and bin_path.is_file() and stamp_path.is_file():
        try:
            if json.loads(stamp_path.read_text(encoding="utf-8")).get("digest") == digest:
                return bin_path
        except Exception:
            pass
    cc = os.environ.get("CC") or shutil.which("gcc") or "gcc"
    cmd = [
        cc, *flags,
        *[f"-I{d}" for d in include_dirs],
        str(src),
        *[str(p) for p in dep_srcs],
        "-o", str(bin_path),
        "-pthread", "-lm",
    ]
    proc = subprocess.run(
        cmd, env=get_tool_env(include_vivado=False),
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Failed to compile baremetal_runner_probe:\n" + (proc.stderr or proc.stdout)[-4000:]
        )
    stamp_path.write_text(json.dumps({"digest": digest, "flags": flags}, indent=2), encoding="utf-8")
    return bin_path


def run_baremetal_runner_probe(
    compiled: CompiledPackage,
    hw_config: HardwareConfig,
    q_in: np.ndarray,
    expected_out: np.ndarray | None,
    *,
    batch_size: int = 2,
    timeout_s: float = 120.0,
    cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run the static-profile host mock runner probe; failures are captured, never raised."""
    out: dict[str, Any] = {
        "available": False,
        "kind": "host_mock_baremetal_runner_static_profile_probe",
        "path_class": "current_baremetal_main",
        "timing_note": (
            "HOST WALL-CLOCK TIMINGS ONLY on mock:// backend with LITENPU_PROFILE_BAREMETAL=1 "
            "static driver/common pools; backend_baremetal.c MMIO/cache/IRQ costs are not included."
        ),
        "note": (
            "Shared driver/common runner/BO static-pool path + raw quantized views, mirroring "
            "deploy/baremetal/main.c; mock_tile_exec replaces backend_baremetal hardware execution."
        ),
    }
    try:
        bin_path = ensure_baremetal_runner_probe_binary()
        work = Path(cache_dir) if cache_dir is not None else _cache_dir()
        work.mkdir(parents=True, exist_ok=True)
        tag = hashlib.sha256(bytes(compiled.pkg_bytes)).hexdigest()[:16]
        pkg_p = work / f"{tag}_model.pkg.bin"
        in_p = work / f"{tag}_in.bin"
        gold_p = work / f"{tag}_gold.bin"
        pkg_p.write_bytes(compiled.pkg_bytes)
        in_p.write_bytes(np.ascontiguousarray(q_in).tobytes())
        result: dict[str, Any] = {}
        if expected_out is not None:
            exp = np.ascontiguousarray(expected_out)
            gold_p.write_bytes(exp.tobytes())
            arg_gold = str(gold_p)
        else:
            arg_gold = "-"
        cmd = [
            str(bin_path),
            str(pkg_p), str(in_p), arg_gold,
            hex(int(hw_config.feature_mask)),
            str(int(hw_config.tile_m)), str(int(hw_config.tile_n)), str(int(hw_config.tile_k)),
            str(int(hw_config.simd_k)), str(int(hw_config.lanes_n)),
            str(int(hw_config.dma_bus_width // 8)),
            str(int(batch_size)),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        data = json.loads(line) if line.startswith("{") else None
        if data is None:
            raise RuntimeError(
                f"baremetal runner probe returned non-JSON (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout)[-2000:]}"
            )
        out.update(data)
        out["available"] = bool(int(data.get("rc", 1)) == 0)
        out["probe_process_rc"] = int(proc.returncode)
        out["stderr_tail"] = proc.stderr[-1000:] if proc.stderr else ""
        # Derived host wall breakdown fields.
        tim = data.get("timing_ns_host_only", {}) or {}
        out["timings_host_only_ms"] = {
            k: round(float(v) / 1e6, 6) for k, v in tim.items()
        }
        return out
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out


__all__ = ["ensure_baremetal_runner_probe_binary", "run_baremetal_runner_probe"]
