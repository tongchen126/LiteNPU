#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF1.R (`G-PF1R`) Cross-Track ONCHIP Runtime Staging end-to-end C99 tests.

Exercises the real C99 ``liblitenpu.so`` shared library (``mock://`` backend) AND an
ASAN+UBSAN standalone C99 probe compiled from ``driver/sources.mk`` against real L2.2b
v6 packages (``--onchip-io-staging auto|off``) and ``GoldenTileEmulator``:

  1. M=32 single GEMM (``SLICE`` & ``CONCAT`` ONCHIP ``COPY_IN``, ``32 x 3584 = 112 KiB``):
     ``auto`` ONCHIP-staged vs ``off`` DDR baseline vs ``GoldenTileEmulator`` — 0-ULP exact,
     strictly 1 ``COPY_2D`` executed, 0 ``OP_SET_BASE`` on ONCHIP, 0 host copies on ONCHIP.
  2. M=32 1-to-N ``gate_proj + up_proj`` fan-out (``32 x 3584 = 112 KiB <= 128 KiB``):
     single shared ``COPY_2D`` ``DDR->ONCHIP`` feeding both projections — 0-ULP exact,
     strictly 1 ``COPY_2D`` total (fan-out reuse ratio 2.0), plus DDR fallback & ``FORCE_CPU``.
  3. M=32 ``COPY_IN + COPY_OUT`` chained GEMMs (2 ``COPY_2D``), mixed slot 4 ONCHIP +
     slot 6 ``arena_ddr`` sibling (active ONCHIP + DDR-fallback merged subview + 2-slot async
     ``grow_slices``), and ``STATE_INOUT`` 4-step ping-pong on ONCHIP-staged model — all 0-ULP.
  4. Capacity insufficient (``onchip_arena_bytes == 0``, over-capacity ``256 KiB``,
     ``COPY_2D`` ONCHIP OOB, multi-workspace exhaustion, DDR fallback): deterministic
     ``LITENPU_ERR_ARENA_TOO_SMALL`` / fallback with zero leaks and clean teardown.
  5. Negative rejection matrix (14 cases, verifying **0 HW jobs submitted** on every case):
     illegal mixed slot, mixed-slot OpRecord mismatch, unpaired slot 6, multi-ONCHIP slots,
     non-pure-HW / CPU-fallback step touching ONCHIP, host pointer on ONCHIP BO, external
     host graph-IO binding ONCHIP / tile-blocked views, ``LayoutKind.TILED_BLOCKED (2)``,
     scatter ``> 1`` ``COPY_2D``, ``OP_SET_BASE`` targeting ONCHIP, ``STATE_INOUT`` targeting
     ONCHIP / ``DEVICE_ONLY`` / ``IMPORTED_USERPTR`` / ``IMPORTED_DMABUF`` / tampered ONCHIP
     tensor, and overlapping/aliasing ``STATE_INOUT`` BOs.
  6. Abort / error / timeout / drain / reset recovery mid-ONCHIP-staged execution: inject
     ``DMA_ERR``, ``CFG_ERR``, ``DMA_TIMEOUT`` at descriptor 1 (right after ``COPY_IN``),
     plus async fault/cancel + ``soft_reset_core`` + ``device_reset`` -> clean error return,
     zero deadlock, zero leaked reservation/workspace/async/BO slots, zero stale commands,
     immediately followed by clean 0-ULP ONCHIP-staged runs on fresh inputs.
  7. Static guard assertion confirming 0 diff on ``driver/common/litenpu_layout*.c`` and
     frozen CPU fallback files, plus deterministic ``build/verify/pf1r/pf1r_runtime_metrics.json``
     with zero hardcoded absolute paths.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import unittest
import zlib

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    LAYER_SPACE_IN_ONCHIP,
    LAYER_SPACE_OUT_ONCHIP,
    AddrSpaceID,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    get_build_dir,
    get_tool_env,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.compiler import _plan_contract_gen as pg  # noqa: E402
from litenpu.compiler import packer  # noqa: E402
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import GoldenTileEmulator  # noqa: E402
from litenpu.compiler.passes.activation_placement import (  # noqa: E402
    ActivationPlacementPolicy,
    StagingStepOpChoice,
)
from litenpu.driver import (  # noqa: E402
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)
from test.test_l2_2b_onchip_staging_emitter import (  # noqa: E402
    _build_copy_in_out_reuse_onnx,
    _build_fanout_gate_up_onnx,
    _build_mixed_slot4_slot6_onnx,
    _build_single_gemm_onnx,
    _hw_xcku5p_128k,
)
from test.test_l2_3_onchip_staging_emulator import (  # noqa: E402
    _build_state_inout_gemm_add_onnx,
    _make_sample_inputs,
    _mutate_v6_section,
    _rebuild_with_mutated_op_record,
)

_DRIVER_DIR = _REPO_ROOT / "driver"
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
_WORK_DIR = Path(get_build_dir("verify", "pf1r"))
_FIXTURE_DIR = _WORK_DIR / "fixtures"
_SHARED_MOCK_DIR = Path(get_build_dir("shared_driver_mock"))
_METRICS_JSON = _WORK_DIR / "pf1r_runtime_metrics.json"
_ASAN_PROBE_SRC = _WORK_DIR / "pf1r_asan_probe.c"
_SHARED_CLIENT_SRC = _WORK_DIR / "pf1r_shared_so_client.c"

_XCKU5P_ONCHIP_KB = 128
_XCKU5P_ONCHIP_BYTES = _XCKU5P_ONCHIP_KB * 1024
_MOCK_URI_128K = "mock://1?onchip_kb=128&features=0x1f&vram=134217728"
_MOCK_URI_0K = "mock://1?onchip_kb=0&features=0x1f&vram=134217728"


def _hw_mock_128k(*, onchip_bytes: int = _XCKU5P_ONCHIP_BYTES) -> HardwareConfig:
    """Default mock:// tile geometry (16x16x16, 128-bit DMA) with 128 KiB ONCHIP."""
    return HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        features=HWFeature.FULL,
        onchip_arena_bytes=int(onchip_bytes),
    )

def _resolve_frozen_guard_files() -> tuple[list[str], list[str]]:
    common_dir = _DRIVER_DIR / "common"
    layout_files = sorted(
        str(p.relative_to(_REPO_ROOT))
        for p in common_dir.glob("litenpu_layout*")
        if p.suffix == ".c"
    )
    cpu_files = sorted(
        str(p.relative_to(_REPO_ROOT))
        for pat in ("litenpu_cpu_fallback*", "litenpu_cpu_step*")
        for p in common_dir.glob(pat)
        if p.suffix == ".c"
    )
    if len(layout_files) != 4:
        raise AssertionError(f"Expected 4 layout files, found {layout_files}")
    if len(cpu_files) != 4:
        raise AssertionError(f"Expected 4 frozen CPU fallback files, found {cpu_files}")
    return layout_files, cpu_files


# Compiler / Build Helpers -------------------------------------------------------------------------

def _find_cc() -> list[str]:
    cc_env = os.environ.get("CC", "").strip()
    argv = shlex.split(cc_env) if cc_env else []
    if not argv:
        cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if cc is None:
            raise AssertionError("Host C compiler unavailable (set CC or install gcc/cc/clang)")
        argv = [cc]
    elif shutil.which(argv[0]) is None and not Path(argv[0]).is_file():
        raise AssertionError(f"Configured CC {argv[0]!r} not found")
    return argv


def _parse_driver_sources_mk() -> dict[str, str]:
    if not _SOURCES_MK.is_file():
        raise AssertionError(f"Canonical driver source manifest missing: {_SOURCES_MK}")
    parsed: dict[str, str] = {}
    current: str | None = None
    for raw_line in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        continued = line.endswith("\\")
        if continued:
            line = line[:-1].rstrip()
        stripped = line.strip()
        match = None
        if current is None:
            match = re.match(r"^([A-Za-z0-9_]+)\s*[:?+]?=\s*(.*)$", stripped)
        if match is not None:
            current = match.group(1)
            parsed[current] = match.group(2)
        elif current is not None:
            parsed[current] = (parsed[current] + " " + stripped).strip()
        if not continued:
            current = None
    return parsed


def _manifest_sources(var_name: str) -> list[Path]:
    raw_vars = _parse_driver_sources_mk()
    if var_name not in raw_vars:
        raise AssertionError(f"{_SOURCES_MK} missing {var_name}")
    value = raw_vars[var_name].replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR))
    pattern_re = re.compile(r"\$\(wildcard\s+([^()]*)\)")
    while True:
        match = pattern_re.search(value)
        if match is None:
            break
        expanded: list[str] = []
        for token in match.group(1).split():
            pattern = Path(token)
            for path in sorted(pattern.parent.glob(pattern.name)):
                expanded.append(str(path))
        value = value[: match.start()] + " ".join(expanded) + value[match.end() :]
    value = re.sub(r"\$\(sort\s+([^()]*)\)", r"\1", value)
    if "$(" in value:
        raise AssertionError(f"Unexpanded make expression in {var_name}: {value!r}")
    paths = [Path(tok) for tok in value.split() if tok]
    if not paths:
        raise AssertionError(f"{var_name} resolves to no files")
    for path in paths:
        if not path.is_file():
            raise AssertionError(f"Manifest source missing: {path}")
    return paths


def _resolve_probe_sources() -> tuple[list[Path], list[Path]]:
    common_srcs = _manifest_sources("LITENPU_DRIVER_COMMON_SRCS")
    mock_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
    prod_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_PROD_SRCS")
    marker = "int litenpu_get_default_platform_hooks("
    platform_srcs = [p for p in prod_srcs if marker in p.read_text(encoding="utf-8")]
    if len(platform_srcs) != 1:
        raise AssertionError(f"Expected 1 default platform hooks file, found {len(platform_srcs)}")
    return common_srcs, [*mock_srcs, *platform_srcs]


def _ensure_shared_driver_mock(env: dict[str, str]) -> Path:
    lib_so = _SHARED_MOCK_DIR / "liblitenpu.so"
    if not lib_so.is_file():
        proc = subprocess.run(
            [
                "make", "-C", str(_DRIVER_DIR),
                f"OUT_DIR={_SHARED_MOCK_DIR}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"-j{os.cpu_count() or 4}",
                "all",
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Failed to build shared_driver_mock/liblitenpu.so (rc={proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
    if not lib_so.is_file():
        raise AssertionError(f"Missing built shared library: {lib_so}")
    return lib_so


def _write_if_changed(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")


# Real `liblitenpu.so` Shared-Library Client Source (Public `litenpu.h` ONLY) ----------------------

_SHARED_CLIENT_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu.h"

static uint8_t *read_all(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static void init_raw_view(litenpu_tensor_view_t *v, const litenpu_io_info_t *info, void *data)
{
    uint32_t d;
    litenpu_tensor_view_init(v);
    v->data   = data;
    v->dtype  = info->dtype;
    v->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim   = (uint32_t)info->ndim;
    for (d = 0u; d < (uint32_t)info->ndim && d < (uint32_t)LITENPU_TENSOR_MAX_DIMS; ++d) {
        v->shape[d] = (int64_t)info->shape[d];
    }
}

/*
 * Usage:
 *   pf1r_shared_so_client run <uri> <pkg> <in0> <exp0> [exp1]
 *   pf1r_shared_so_client run_force_cpu <uri> <pkg> <in0> <exp0> [exp1]
 *   pf1r_shared_so_client run_two_ctx <uri> <pkg> <in0> <exp0> [exp1]
 */
int main(int argc, char **argv)
{
    const char *cmd;
    const char *uri;
    const char *pkg_path;
    const char *in_path;
    uint8_t *pkg = NULL, *in_buf = NULL;
    uint8_t *exp_bufs[2] = {NULL, NULL};
    uint8_t *out_bufs[2] = {NULL, NULL};
    size_t pkg_len = 0u, in_len = 0u;
    size_t exp_lens[2] = {0u, 0u};
    uint32_t n_exp = 0u, i;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx1 = NULL;
    litenpu_context_t *ctx2 = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_context_cfg_t ccfg;
    litenpu_io_info_t in_info, out_infos[2];
    litenpu_tensor_view_t in_view, out_views[2];
    litenpu_run_stats_t stats;
    litenpu_device_stats_t dstats;
    int rc = 0;

    if (argc < 6 || argc > 7) {
        fprintf(stderr, "usage: %s <cmd> <uri> <pkg> <in> <exp0> [exp1]\n", argv[0]);
        return 2;
    }
    cmd      = argv[1];
    uri      = argv[2];
    pkg_path = argv[3];
    in_path  = argv[4];
    n_exp    = (uint32_t)(argc - 5);

    pkg = read_all(pkg_path, &pkg_len);
    in_buf = read_all(in_path, &in_len);
    if (pkg == NULL || in_buf == NULL) {
        fprintf(stderr, "failed reading pkg/input\n");
        return 3;
    }
    for (i = 0u; i < n_exp; ++i) {
        exp_bufs[i] = read_all(argv[5 + i], &exp_lens[i]);
        if (exp_bufs[i] == NULL) {
            fprintf(stderr, "failed reading exp[%u]\n", (unsigned)i);
            return 3;
        }
        out_bufs[i] = (uint8_t *)calloc(1u, exp_lens[i] > 0u ? exp_lens[i] : 1u);
        if (out_bufs[i] == NULL) {
            return 3;
        }
    }

    rc = litenpu_open(uri, NULL, &dev);
    if (rc != LITENPU_OK || dev == NULL) {
        fprintf(stderr, "litenpu_open failed rc=%d\n", rc);
        return 4;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    rc = litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model);
    if (rc != LITENPU_OK || model == NULL) {
        fprintf(stderr, "litenpu_model_load_buffer failed rc=%d\n", rc);
        litenpu_close(dev);
        return 5;
    }
    if (litenpu_model_num_inputs(model) != 1u ||
        litenpu_model_num_outputs(model) != n_exp) {
        fprintf(stderr, "io count mismatch in=%u out=%u expected_out=%u\n",
                (unsigned)litenpu_model_num_inputs(model),
                (unsigned)litenpu_model_num_outputs(model),
                (unsigned)n_exp);
        litenpu_model_destroy(model);
        litenpu_close(dev);
        return 6;
    }
    if (litenpu_model_get_input_info(model, 0u, &in_info) != LITENPU_OK ||
        in_info.byte_size != (uint32_t)in_len) {
        fprintf(stderr, "input info mismatch\n");
        return 6;
    }
    init_raw_view(&in_view, &in_info, in_buf);
    for (i = 0u; i < n_exp; ++i) {
        if (litenpu_model_get_output_info(model, i, &out_infos[i]) != LITENPU_OK ||
            out_infos[i].byte_size != (uint32_t)exp_lens[i]) {
            fprintf(stderr, "output[%u] info mismatch\n", (unsigned)i);
            return 6;
        }
        init_raw_view(&out_views[i], &out_infos[i], out_bufs[i]);
    }

    litenpu_context_cfg_init_default(&ccfg);
    if (strcmp(cmd, "run_force_cpu") == 0) {
        ccfg.fallback_policy = LITENPU_FALLBACK_FORCE_CPU;
    }
    rc = litenpu_model_create_context(model, &ccfg, &ctx1);
    if (rc != LITENPU_OK || ctx1 == NULL) {
        fprintf(stderr, "create ctx1 failed rc=%d\n", rc);
        return 7;
    }
    memset(&stats, 0, sizeof(stats));
    rc = litenpu_context_run(ctx1, &in_view, 1u, out_views, n_exp, &stats);
    if (rc != LITENPU_OK) {
        fprintf(stderr, "ctx1 run failed rc=%d err=%s\n", rc, litenpu_context_last_error(ctx1));
        return 8;
    }
    for (i = 0u; i < n_exp; ++i) {
        if (memcmp(out_bufs[i], exp_bufs[i], exp_lens[i]) != 0) {
            fprintf(stderr, "ctx1 output[%u] mismatch\n", (unsigned)i);
            return 9;
        }
    }

    if (strcmp(cmd, "run_two_ctx") == 0) {
        /* Second context triggers ONCHIP->DDR fallback when core0 ONCHIP is full. */
        rc = litenpu_model_create_context(model, &ccfg, &ctx2);
        if (rc != LITENPU_OK || ctx2 == NULL) {
            fprintf(stderr, "create ctx2 (fallback) failed rc=%d\n", rc);
            return 10;
        }
        for (i = 0u; i < n_exp; ++i) {
            memset(out_bufs[i], 0xA5, exp_lens[i]);
        }
        rc = litenpu_context_run(ctx2, &in_view, 1u, out_views, n_exp, &stats);
        if (rc != LITENPU_OK) {
            fprintf(stderr, "ctx2 fallback run failed rc=%d err=%s\n",
                    rc, litenpu_context_last_error(ctx2));
            return 11;
        }
        for (i = 0u; i < n_exp; ++i) {
            if (memcmp(out_bufs[i], exp_bufs[i], exp_lens[i]) != 0) {
                fprintf(stderr, "ctx2 fallback output[%u] mismatch\n", (unsigned)i);
                return 12;
            }
        }
        litenpu_context_destroy(ctx2);
        ctx2 = NULL;
    }

    memset(&dstats, 0, sizeof(dstats));
    (void)litenpu_get_device_stats(dev, &dstats);
    printf("OK cmd=%s submitted_jobs=%llu completed_jobs=%llu hw_layers=%u cpu_layers=%u\n",
           cmd,
           (unsigned long long)dstats.submitted_jobs,
           (unsigned long long)dstats.completed_jobs,
           (unsigned)stats.hw_layers,
           (unsigned)stats.cpu_fallback_layers);

    litenpu_context_destroy(ctx1);
    litenpu_model_destroy(model);
    litenpu_close(dev);
    free(pkg);
    free(in_buf);
    for (i = 0u; i < n_exp; ++i) {
        free(exp_bufs[i]);
        free(out_bufs[i]);
    }
    return 0;
}
"""


# ASAN+UBSAN C99 Probe Source (Uses ONLY Public API + Runtime Accessors + Generated HWD Getters) ---

_ASAN_PROBE_C = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_session.h"
#include "litenpu_runtime.h"
#include "litenpu_scheduler.h"
#include "litenpu_executor.h"
#include "litenpu_context.h"
#include "litenpu_hw_desc_contract_gen.h"

int litenpu_mock_bctx_dmabuf_create(
    void     *bctx,
    uint64_t  size_bytes,
    uint32_t  mock_flags,
    int      *fd_out,
    void    **backing_ptr_out);

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static uint8_t *read_all(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (buf == NULL) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

static uint32_t active_bo_count(const litenpu_device_t *dev)
{
    uint32_t i, n = 0u;
    if (dev->bo_chunks != NULL) {
        const litenpu_bo_chunk_t *c = dev->bo_chunks;
        while (c != NULL) {
            for (i = 0u; i < c->cap; ++i) {
                if (c->slots[i].in_use != 0u) ++n;
            }
            c = c->next;
        }
    } else if (dev->bo_slots != NULL) {
        for (i = 0u; i < dev->bo_slot_cap; ++i) {
            if (dev->bo_slots[i].in_use != 0u) ++n;
        }
    }
    return n;
}

static void init_raw_view(litenpu_tensor_view_t *v, const litenpu_io_info_t *info, void *data)
{
    uint32_t d;
    litenpu_tensor_view_init(v);
    v->data   = data;
    v->dtype  = info->dtype;
    v->layout = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    v->ndim   = (uint32_t)info->ndim;
    for (d = 0u; d < (uint32_t)info->ndim && d < (uint32_t)LITENPU_TENSOR_MAX_DIMS; ++d) {
        v->shape[d] = (int64_t)info->shape[d];
    }
}

typedef struct {
    uint32_t total_descs;
    uint32_t copy2d_count;
    uint32_t copy_in_count;
    uint32_t copy_out_count;
    uint32_t set_base_onchip_count;
    uint32_t onchip_desc_refs;
} tpl_inspect_t;

static int inspect_templates(const uint8_t *buf, uint32_t len, tpl_inspect_t *out)
{
    uint32_t n, i;
    memset(out, 0, sizeof(*out));
    if (buf == NULL || (len % (uint32_t)LP_HWD_BYTES) != 0u) {
        return LITENPU_ERR_BAD_PACKAGE;
    }
    n = len / (uint32_t)LP_HWD_BYTES;
    out->total_descs = n;
    for (i = 0u; i < n; ++i) {
        const uint8_t *d = buf + ((size_t)i * (size_t)LP_HWD_BYTES);
        uint32_t w0  = lp_hwd_load_le32(d + LP_HWD_FIELD_FLAGS_OFFSET);
        uint32_t w5  = lp_hwd_load_le32(d + LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET);
        uint32_t w6  = lp_hwd_load_le32(d + LP_HWD_FIELD_OUT_ROW_STRIDE_OFFSET);
        uint32_t w7  = lp_hwd_load_le32(d + LP_HWD_FIELD_K_LEN_OFFSET);
        uint32_t w12 = lp_hwd_load_le32(d + LP_HWD_FIELD_WINDOW_CFG_OFFSET);
        uint32_t w15 = lp_hwd_load_le32(d + LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);
        uint32_t opcode = lp_hwd_get_addr_space_cfg_opcode(w15);

        if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_OP_SET_BASE) {
            if (lp_hwd_get_addr_space_cfg_op_space_id(w15) == (uint32_t)LP_HWD_SPACE_ONCHIP) {
                out->set_base_onchip_count += 1u;
            }
        } else if (opcode == (uint32_t)LP_HWD_DESC_OPCODE_TILE) {
            uint32_t in_sp  = lp_hwd_get_addr_space_cfg_in_space(w15);
            uint32_t out_sp = lp_hwd_get_addr_space_cfg_out_space(w15);
            uint32_t in2_sp = lp_hwd_get_addr_space_cfg_in2_space(w15);
            uint32_t mode   = lp_hwd_get_flags_op_mode(w0);
            uint32_t sub    = lp_hwd_get_window_cfg_aux(w12) & 0xFFu;
            if (in_sp == (uint32_t)LP_HWD_SPACE_ONCHIP ||
                out_sp == (uint32_t)LP_HWD_SPACE_ONCHIP ||
                in2_sp == (uint32_t)LP_HWD_SPACE_ONCHIP) {
                out->onchip_desc_refs += 1u;
            }
            if (mode == (uint32_t)LP_HWD_OP_MODE_DMA_2D_OP &&
                sub == (uint32_t)LP_HWD_DMA_SUBMODE_COPY_2D) {
                out->copy2d_count += 1u;
                if (w5 != w7 || w6 != w7) {
                    return LITENPU_ERR_BAD_PLAN;
                }
                if (in_sp == (uint32_t)LP_HWD_SPACE_INPUT &&
                    out_sp == (uint32_t)LP_HWD_SPACE_ONCHIP) {
                    out->copy_in_count += 1u;
                } else if (in_sp == (uint32_t)LP_HWD_SPACE_ONCHIP &&
                           out_sp == (uint32_t)LP_HWD_SPACE_OUTPUT) {
                    out->copy_out_count += 1u;
                }
            }
        }
    }
    return LITENPU_OK;
}

static int open_mock_dev(const char *spec, litenpu_device_t **dev_out)
{
    if (strcmp(spec, "xcku5p_128k") == 0 || strcmp(spec, "xcku5p_0k") == 0) {
        litenpu_mock_cfg_t mcfg;
        litenpu_device_cfg_t dcfg;
        litenpu_mock_cfg_init_default(&mcfg);
        mcfg.num_cores = 1u;
        mcfg.tile_m = 32u;
        mcfg.tile_n = 32u;
        mcfg.tile_k = 32u;
        mcfg.simd_k = 16u;
        mcfg.lanes_n = 8u;
        mcfg.dma_bytes = 32u;
        mcfg.feature_mask = 0x1Fu;
        mcfg.has_feature_mask = true;
        mcfg.vram_bytes = 128ULL * 1024ULL * 1024ULL;
        if (strcmp(spec, "xcku5p_0k") == 0) {
            mcfg.use_zero_onchip = true;
            mcfg.onchip_kb = 0u;
        } else {
            mcfg.onchip_kb = 128u;
        }
        litenpu_device_cfg_init_default(&dcfg);
        dcfg.backend_cfg = &mcfg;
        return litenpu_open("mock://", &dcfg, dev_out);
    }
    return litenpu_open(spec, NULL, dev_out);
}

/* Command 1: positive_run <uri> <pkg> <in> <exp0> [exp1] -- direct ws + context + inspect + 0-host-copy */
static int cmd_positive_run(int argc, char **argv)
{
    const char *uri = argv[2];
    const char *pkg_path = argv[3];
    const char *in_path = argv[4];
    uint32_t n_exp = (uint32_t)(argc - 5);
    uint8_t *pkg = NULL, *in_buf = NULL;
    uint8_t *exp_bufs[2] = {NULL, NULL}, *out_bufs[2] = {NULL, NULL};
    size_t pkg_len = 0u, in_len = 0u, exp_lens[2] = {0u, 0u};
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt = NULL;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t sync_st;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_device_info_t dinfo_base, dinfo_end;
    litenpu_model_cfg_t mcfg;
    litenpu_context_t *ctx = NULL;
    litenpu_context_cfg_t ccfg;
    litenpu_io_info_t in_info, out_infos[2];
    litenpu_tensor_view_t in_view, out_views[2];
    litenpu_run_stats_t stats;
    tpl_inspect_t ti;
    uint32_t tlen = 0u, i;
    uint64_t onchip_reserved = 0ULL;
    const litenpu_rt_slot_t *s4;
    uint8_t dummy_byte = 0u;

    CHECK(n_exp == 1u || n_exp == 2u, "1 or 2 expected outputs");
    pkg = read_all(pkg_path, &pkg_len);
    in_buf = read_all(in_path, &in_len);
    CHECK(pkg != NULL && in_buf != NULL, "read pkg/input");
    for (i = 0u; i < n_exp; ++i) {
        exp_bufs[i] = read_all(argv[5 + i], &exp_lens[i]);
        CHECK(exp_bufs[i] != NULL, "read expected");
        out_bufs[i] = (uint8_t *)calloc(1u, exp_lens[i]);
        CHECK(out_bufs[i] != NULL, "alloc out");
    }

    CHECK(open_mock_dev(uri, &dev) == LITENPU_OK && dev != NULL, "open mock");
    CHECK(litenpu_get_device_info(dev, &dinfo_base) == LITENPU_OK, "base info");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    CHECK(litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) == LITENPU_OK, "load model");
    rt = litenpu_model_get_rt_model(model);
    CHECK(rt != NULL && litenpu_rt_model_is_initialized(rt), "rt model ready");

    /* Inspect relocated templates + ONCHIP slot invariants on direct workspace. */
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.sync_state = &sync_st;
    CHECK(litenpu_rt_workspace_init(&ws, dev, rt, &wcfg) == LITENPU_OK, "ws init");
    onchip_reserved = litenpu_rt_workspace_get_onchip_reserved_bytes(&ws);
    s4 = litenpu_rt_workspace_get_slot(&ws, 4u);
    CHECK(s4 != NULL, "slot 4 exists");
    if (s4->layout_onchip != 0u) {
        CHECK(s4->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP, "slot4 space7");
        CHECK(s4->bo != NULL && s4->bo->host_ptr == NULL, "slot4 ONCHIP BO host_ptr NULL");
        CHECK(s4->bo->space_id == (uint8_t)LP_HWD_SPACE_ONCHIP, "slot4 BO space7");
        CHECK(litenpu_bo_write(dev, s4->bo, 0ULL, &dummy_byte, 1ULL) == LITENPU_ERR_UNSUPPORTED_OP,
              "bo_write rejected on ONCHIP BO");
        CHECK(litenpu_bo_read(dev, s4->bo, 0ULL, &dummy_byte, 1ULL) == LITENPU_ERR_UNSUPPORTED_OP,
              "bo_read rejected on ONCHIP BO");
        CHECK(litenpu_bo_sync(dev, s4->bo, LITENPU_SYNC_TO_DEV) == LITENPU_ERR_INVALID_ARG,
              "bo_sync rejected on ONCHIP BO");
    }
    CHECK(litenpu_rt_workspace_prepare_templates(rt, &ws, NULL, &tlen) == LITENPU_OK,
          "prepare templates");
    CHECK(inspect_templates(litenpu_rt_workspace_get_scratch(&ws), tlen, &ti) == LITENPU_OK,
          "inspect templates");
    CHECK(ti.set_base_onchip_count == 0u, "zero OP_SET_BASE on ONCHIP");

    /* Destroy direct workspace to free ONCHIP before public context run. */
    litenpu_rt_workspace_fini(&ws);

    /* Public context run (verifies 0-ULP through exec_core + runner + scheduler + mock). */
    litenpu_context_cfg_init_default(&ccfg);
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK, "create ctx");
    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK, "in info");
    init_raw_view(&in_view, &in_info, in_buf);
    for (i = 0u; i < n_exp; ++i) {
        CHECK(litenpu_model_get_output_info(model, i, &out_infos[i]) == LITENPU_OK, "out info");
        init_raw_view(&out_views[i], &out_infos[i], out_bufs[i]);
    }
    memset(&stats, 0, sizeof(stats));
    CHECK(litenpu_context_run(ctx, &in_view, 1u, out_views, n_exp, &stats) == LITENPU_OK, "ctx run");
    for (i = 0u; i < n_exp; ++i) {
        CHECK(memcmp(out_bufs[i], exp_bufs[i], exp_lens[i]) == 0, "0-ULP output match");
    }

    /* Also verify async submit+wait AND 2-item batch (grow_slices demotion ONCHIP->DDR) are 0-ULP. */
    {
        litenpu_async_handle_t h0;
        litenpu_batch_item_t items[2];
        uint8_t *out_a[2] = {NULL, NULL}, *out_b[2] = {NULL, NULL};
        litenpu_tensor_view_t va[2], vb[2];
        for (i = 0u; i < n_exp; ++i) {
            out_a[i] = (uint8_t *)calloc(1u, exp_lens[i]);
            out_b[i] = (uint8_t *)calloc(1u, exp_lens[i]);
            CHECK(out_a[i] != NULL && out_b[i] != NULL, "alloc async/batch outs");
            init_raw_view(&va[i], &out_infos[i], out_a[i]);
            init_raw_view(&vb[i], &out_infos[i], out_b[i]);
        }
        CHECK(litenpu_context_run_async(ctx, &in_view, 1u, va, n_exp, &h0) == LITENPU_OK, "async0");
        CHECK(litenpu_context_wait(ctx, h0, 5000u, NULL) == LITENPU_OK, "wait async0");
        for (i = 0u; i < n_exp; ++i) {
            CHECK(memcmp(out_a[i], exp_bufs[i], exp_lens[i]) == 0, "async0 0-ULP");
            memset(out_a[i], 0x5A, exp_lens[i]);
        }
        items[0].inputs  = &in_view;
        items[0].num_in  = 1u;
        items[0].outputs = va;
        items[0].num_out = n_exp;
        items[1].inputs  = &in_view;
        items[1].num_in  = 1u;
        items[1].outputs = vb;
        items[1].num_out = n_exp;
        CHECK(litenpu_context_run_batch(ctx, items, 2u, 0u, NULL) == LITENPU_OK, "batch2");
        for (i = 0u; i < n_exp; ++i) {
            CHECK(memcmp(out_a[i], exp_bufs[i], exp_lens[i]) == 0, "batch2 item0 0-ULP");
            CHECK(memcmp(out_b[i], exp_bufs[i], exp_lens[i]) == 0, "batch2 item1 0-ULP");
            free(out_a[i]);
            free(out_b[i]);
        }
    }

    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    CHECK(active_bo_count(dev) == 0u, "zero BO leaks");
    CHECK(litenpu_get_device_info(dev, &dinfo_end) == LITENPU_OK, "end info");
    CHECK(dinfo_end.mem_free_bytes == dinfo_base.mem_free_bytes, "mem_free restored");
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == dinfo_base.onchip_total_bytes, "onchip avail restored");

    printf("OK total_descs=%u copy2d=%u copy_in=%u copy_out=%u onchip_refs=%u "
           "set_base_onchip=%u onchip_reserved=%llu\n",
           (unsigned)ti.total_descs,
           (unsigned)ti.copy2d_count,
           (unsigned)ti.copy_in_count,
           (unsigned)ti.copy_out_count,
           (unsigned)ti.onchip_desc_refs,
           (unsigned)ti.set_base_onchip_count,
           (unsigned long long)onchip_reserved);

    litenpu_close(dev);
    free(pkg);
    free(in_buf);
    for (i = 0u; i < n_exp; ++i) {
        free(exp_bufs[i]);
        free(out_bufs[i]);
    }
    return 0;
}

/* Command 2: capacity_and_fallback <uri_128k> <uri_0k> <pkg_112k> <pkg_over256k> <pkg_zero_oc> <pkg_oob_c2d> <in> <exp0> <exp1> */
static int cmd_capacity_and_fallback(int argc, char **argv)
{
    const char *uri_128k = argv[2];
    const char *uri_0k   = argv[3];
    const char *p_112k   = argv[4];
    const char *p_over   = argv[5];
    const char *p_zero   = argv[6];
    const char *p_oob    = argv[7];
    const char *p_in     = argv[8];
    const char *p_e0     = argv[9];
    const char *p_e1     = argv[10];
    uint8_t *b_112k, *b_over, *b_zero, *b_oob, *in_buf, *e0, *e1;
    size_t l_112k, l_over, l_zero, l_oob, l_in, l_e0, l_e1;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_rt_model_t *rt;
    litenpu_model_cfg_t mcfg;
    litenpu_load_diag_t pdiag;
    litenpu_device_stats_t dstats;
    litenpu_device_info_t base_info, end_info;
    litenpu_rt_workspace_t ws1, ws2, ws_fb;
    litenpu_rt_sync_state_t s1, s2, sfb;
    litenpu_rt_workspace_cfg_t wcfg;
    lp_load_diag_t wdiag;
    litenpu_binding_table_t bt;
    uint32_t tlen = 0u;
    int rc;

    (void)argc;
    b_112k = read_all(p_112k, &l_112k);
    b_over = read_all(p_over, &l_over);
    b_zero = read_all(p_zero, &l_zero);
    b_oob  = read_all(p_oob, &l_oob);
    in_buf = read_all(p_in, &l_in);
    e0     = read_all(p_e0, &l_e0);
    e1     = read_all(p_e1, &l_e1);
    CHECK(b_112k && b_over && b_zero && b_oob && in_buf && e0 && e1, "read capacity fixtures");

    /* 4A: Device onchip_arena_bytes == 0 with ONCHIP package -> deterministic ARENA_TOO_SMALL, 0 jobs. */
    CHECK(open_mock_dev(uri_0k, &dev) == LITENPU_OK, "open 0k");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    memset(&pdiag, 0, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, b_zero, l_zero, &mcfg, &model, &pdiag);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL && model == NULL, "0k device rejects ONCHIP ARENA_TOO_SMALL");
    CHECK(active_bo_count(dev) == 0u, "0k reject zero BO leak");
    CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK && dstats.submitted_jobs == 0ULL, "0k 0 jobs");
    litenpu_close(dev);
    dev = NULL;

    /* 4B & 4C: 128 KiB device rejects 256 KiB overcap AND COPY_2D OOB with ARENA_TOO_SMALL, 0 jobs. */
    CHECK(open_mock_dev(uri_128k, &dev) == LITENPU_OK, "open 128k");
    CHECK(litenpu_get_device_info(dev, &base_info) == LITENPU_OK, "base 128k info");
    memset(&pdiag, 0, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, b_over, l_over, &mcfg, &model, &pdiag);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL && model == NULL, "256k overcap ARENA_TOO_SMALL");
    CHECK(pdiag.required_onchip_bytes == 262144u && pdiag.available_onchip_bytes == 131072u,
          "overcap diag exact");
    CHECK(active_bo_count(dev) == 0u, "overcap zero BO leak");

    memset(&pdiag, 0, sizeof(pdiag));
    rc = litenpu_model_load_buffer_ex(dev, b_oob, l_oob, &mcfg, &model, &pdiag);
    CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL && model == NULL, "COPY_2D OOB ARENA_TOO_SMALL");
    CHECK(active_bo_count(dev) == 0u, "COPY_2D OOB zero BO leak");
    CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK && dstats.submitted_jobs == 0ULL, "oob 0 jobs");

    /* 4D: Multi-workspace exhaustion on 128 KiB core (112 KiB fits once, strict 2nd fails ARENA_TOO_SMALL). */
    CHECK(litenpu_model_load_buffer(dev, b_112k, l_112k, &mcfg, &model) == LITENPU_OK, "load 112k");
    rt = litenpu_model_get_rt_model(model);
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.sync_state = &s1;
    CHECK(litenpu_rt_workspace_init(&ws1, dev, rt, &wcfg) == LITENPU_OK, "ws1 112k ok");
    CHECK(litenpu_rt_workspace_get_onchip_reserved_bytes(&ws1) == 114688ULL, "ws1 112 KiB reserved");
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 16384ULL, "16 KiB left");

    {
        uint32_t bo_before = active_bo_count(dev);
        litenpu_rt_workspace_cfg_init_default(&wcfg);
        wcfg.sync_state = &s2;
        wcfg.diag_out = &wdiag;
        wcfg.allow_onchip_ddr_fallback = false;
        rc = litenpu_rt_workspace_init(&ws2, dev, rt, &wcfg);
        CHECK(rc == LITENPU_ERR_ARENA_TOO_SMALL && !litenpu_rt_workspace_is_initialized(&ws2),
              "strict ws2 ARENA_TOO_SMALL");
        CHECK(wdiag.required_onchip_bytes == 114688u && wdiag.available_onchip_bytes == 16384u,
              "strict ws2 diag exact");
        CHECK(active_bo_count(dev) == bo_before, "strict ws2 zero BO leak");
        CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 16384ULL, "strict ws2 preserves avail");
    }

    /* 4E: Fallback workspace (allow_onchip_ddr_fallback=true) rewrites ONCHIP(7)->ARENA(2) & runs 0-ULP! */
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.sync_state = &sfb;
    wcfg.allow_onchip_ddr_fallback = true;
    CHECK(litenpu_rt_workspace_init(&ws_fb, dev, rt, &wcfg) == LITENPU_OK, "fallback ws init ok");
    CHECK(litenpu_rt_workspace_get_onchip_ddr_fallback(&ws_fb) != 0u, "fallback flag set");
    CHECK(litenpu_rt_workspace_get_slot(&ws_fb, 4u)->space_id == (uint8_t)LP_HWD_SPACE_ARENA,
          "fallback slot4 is ARENA(2)");
    CHECK(litenpu_rt_workspace_prepare_templates(rt, &ws_fb, NULL, &tlen) == LITENPU_OK,
          "fallback prepare_templates ONCHIP->ARENA rewrite ok");
    {
        tpl_inspect_t ti;
        CHECK(inspect_templates(litenpu_rt_workspace_get_scratch(&ws_fb), tlen, &ti) == LITENPU_OK,
              "inspect fallback templates");
        CHECK(ti.onchip_desc_refs == 0u && ti.copy2d_count == 1u,
              "fallback templates have 0 ONCHIP refs and 1 DDR COPY_2D");
    }
    CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws_fb, &bt) == LITENPU_OK, "fallback bt");
    {
        litenpu_bo_t *in_bo = litenpu_rt_slot_bo(rt, &ws_fb, 0u);
        litenpu_bo_t *out_bo = litenpu_rt_slot_bo(rt, &ws_fb, 5u);
        litenpu_io_info_t oi0, oi1;
        litenpu_run_stats_t rstats;
        CHECK(in_bo != NULL && out_bo != NULL && in_bo->host_ptr != NULL && out_bo->host_ptr != NULL,
              "fallback io bos");
        CHECK(litenpu_model_get_output_info(model, 0u, &oi0) == LITENPU_OK &&
              litenpu_model_get_output_info(model, 1u, &oi1) == LITENPU_OK, "out infos");
        memcpy(in_bo->host_ptr, in_buf, l_in);
        memset(out_bo->host_ptr, 0, (size_t)out_bo->size_bytes);
        CHECK(litenpu_exec_run_sync(rt, &ws_fb, litenpu_rt_workspace_sync_state(&ws_fb),
                                    litenpu_rt_workspace_get_scratch(&ws_fb), tlen, &bt,
                                    0u, 0u, 5000u, &rstats) == LITENPU_OK, "fallback exec ok");
        CHECK(memcmp((uint8_t *)out_bo->host_ptr + oi0.arena_offset, e0, l_e0) == 0, "fallback out0 0-ULP");
        CHECK(memcmp((uint8_t *)out_bo->host_ptr + oi1.arena_offset, e1, l_e1) == 0, "fallback out1 0-ULP");
    }

    litenpu_rt_workspace_fini(&ws_fb);
    litenpu_rt_workspace_fini(&ws1);
    litenpu_model_destroy(model);
    CHECK(active_bo_count(dev) == 0u, "capacity teardown zero BO leaks");
    CHECK(litenpu_get_device_info(dev, &end_info) == LITENPU_OK, "end info");
    CHECK(end_info.mem_free_bytes == base_info.mem_free_bytes, "capacity mem_free restored");
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 131072ULL, "capacity onchip restored");
    litenpu_close(dev);
    free(b_112k); free(b_over); free(b_zero); free(b_oob);
    free(in_buf); free(e0); free(e1);
    printf("OK capacity_checks=5 zero_leaks=1\n");
    return 0;
}

/* Command 3: reject_pkg <uri> <pkg> -- assert model load fails with 0 HW jobs & 0 BO leaks */
static int cmd_reject_pkg(int argc, char **argv)
{
    const char *uri = argv[2];
    const char *pkg_path = argv[3];
    uint8_t *pkg;
    size_t pkg_len = 0u;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_load_diag_t diag;
    litenpu_device_stats_t dstats;
    int rc;

    (void)argc;
    pkg = read_all(pkg_path, &pkg_len);
    CHECK(pkg != NULL && pkg_len > 0u, "read negative pkg");
    CHECK(open_mock_dev(uri, &dev) == LITENPU_OK && dev != NULL, "open dev");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    memset(&diag, 0, sizeof(diag));
    rc = litenpu_model_load_buffer_ex(dev, pkg, pkg_len, &mcfg, &model, &diag);
    CHECK(rc != LITENPU_OK && model == NULL, "negative pkg must be rejected");
    CHECK(active_bo_count(dev) == 0u, "negative pkg zero BO leaks");
    CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK && dstats.submitted_jobs == 0ULL,
          "negative pkg 0 HW jobs submitted");
    litenpu_close(dev);
    free(pkg);
    printf("OK rejected rc=%d submitted_jobs=0\n", rc);
    return 0;
}

/* Command 4: runtime_negatives <uri> <pkg_staged> <pkg_state> -- host_ptr on ONCHIP, ext ONCHIP view, STATE_INOUT bad BOs (0 HW jobs!) */
static int cmd_runtime_negatives(int argc, char **argv)
{
    const char *uri = argv[2];
    const char *pkg_staged_path = argv[3];
    const char *pkg_state_path  = argv[4];
    uint8_t *pkg_staged, *pkg_state;
    size_t len_staged = 0u, len_state = 0u;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *m_staged = NULL, *m_state = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx_staged = NULL, *ctx_state = NULL;
    litenpu_rt_model_t *rt;
    litenpu_rt_workspace_t ws;
    litenpu_rt_sync_state_t sync_st;
    litenpu_rt_workspace_cfg_t wcfg;
    litenpu_bo_t *oc_bo = NULL, *dev_bo = NULL, *uptr_bo = NULL, *dmabuf_bo = NULL, *hv_bo = NULL;
    void *uptr_mem = NULL;
    void *dmabuf_back = NULL;
    int dmabuf_fd = -1;
    litenpu_device_stats_t dstats;
    litenpu_io_info_t in0, in1, out0, out1;
    litenpu_tensor_view_t ins[2], outs[2];
    uint8_t *tmp_x = NULL, *tmp_y = NULL;
    uint8_t dummy_host[64];
    int rc;

    (void)argc;
    memset(dummy_host, 0, sizeof(dummy_host));
    pkg_staged = read_all(pkg_staged_path, &len_staged);
    pkg_state  = read_all(pkg_state_path, &len_state);
    CHECK(pkg_staged && pkg_state, "read runtime_negatives pkgs");
    CHECK(open_mock_dev(uri, &dev) == LITENPU_OK && dev != NULL, "open dev");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    CHECK(litenpu_model_load_buffer(dev, pkg_staged, len_staged, &mcfg, &m_staged) == LITENPU_OK,
          "load staged");
    CHECK(litenpu_model_load_buffer(dev, pkg_state, len_state, &mcfg, &m_state) == LITENPU_OK,
          "load state");

    /* 5E: Host pointer attached to ONCHIP BO -> rejected by binding table & slot binding (0 HW jobs). */
    rt = litenpu_model_get_rt_model(m_staged);
    litenpu_rt_workspace_cfg_init_default(&wcfg);
    wcfg.sync_state = &sync_st;
    CHECK(litenpu_rt_workspace_init(&ws, dev, rt, &wcfg) == LITENPU_OK, "ws init for host_ptr test");
    {
        const litenpu_rt_slot_t *s4 = litenpu_rt_workspace_get_slot(&ws, 4u);
        litenpu_binding_table_t bt;
        lp_slot_binding_t sb;
        CHECK(s4 != NULL && s4->bo != NULL && s4->bo->host_ptr == NULL, "slot4 ONCHIP BO clean");
        s4->bo->host_ptr = dummy_host; /* Inject illegal host_ptr on ONCHIP BO */
        CHECK(litenpu_rt_workspace_get_slot_binding(rt, &ws, 4u, &sb) == LITENPU_ERR_INVALID_ARG,
              "host_ptr on ONCHIP rejected by get_slot_binding");
        CHECK(litenpu_rt_workspace_build_binding_table(rt, &ws, &bt) == LITENPU_ERR_INVALID_ARG,
              "host_ptr on ONCHIP rejected by build_binding_table");
        s4->bo->host_ptr = NULL;
    }
    litenpu_rt_workspace_fini(&ws);

    /* 5F: External host graph-IO binding an ONCHIP BO -> rejected cleanly (0 HW jobs). */
    CHECK(litenpu_onchip_alloc(dev, 0u, 16384ULL, &oc_bo) == LITENPU_OK && oc_bo != NULL, "alloc oc_bo");
    litenpu_context_cfg_init_default(&ccfg);
    CHECK(litenpu_model_create_context(m_staged, &ccfg, &ctx_staged) == LITENPU_OK, "ctx_staged");
    CHECK(litenpu_model_get_input_info(m_staged, 0u, &in0) == LITENPU_OK, "staged in0");
    CHECK(litenpu_model_get_output_info(m_staged, 0u, &out0) == LITENPU_OK, "staged out0");
    tmp_x = (uint8_t *)calloc(1u, in0.byte_size);
    tmp_y = (uint8_t *)calloc(1u, out0.byte_size);
    CHECK(tmp_x && tmp_y, "alloc tmp");
    init_raw_view(&ins[0], &in0, NULL);
    ins[0].bo = oc_bo;
    init_raw_view(&outs[0], &out0, tmp_y);
    rc = litenpu_context_run(ctx_staged, ins, 1u, outs, 1u, NULL);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "ext input ONCHIP BO rejected");
    init_raw_view(&ins[0], &in0, tmp_x);
    init_raw_view(&outs[0], &out0, NULL);
    outs[0].bo = oc_bo;
    rc = litenpu_context_run(ctx_staged, ins, 1u, outs, 1u, NULL);
    CHECK(rc == LITENPU_ERR_INVALID_ARG, "ext output ONCHIP BO rejected");
    litenpu_context_destroy(ctx_staged);
    ctx_staged = NULL;
    free(tmp_x); free(tmp_y);
    tmp_x = NULL; tmp_y = NULL;

    /* 5K & aliasing: STATE_INOUT rejects ONCHIP BO, DEVICE_ONLY BO, IMPORTED_USERPTR BO,
     * IMPORTED_DMABUF BO, host pointer (no BO), and aliased in==out BO (0 HW jobs!). */
    CHECK(litenpu_model_create_context(m_state, &ccfg, &ctx_state) == LITENPU_OK, "ctx_state");
    CHECK(litenpu_model_get_input_info(m_state, 0u, &in0) == LITENPU_OK, "st in0");
    CHECK(litenpu_model_get_input_info(m_state, 1u, &in1) == LITENPU_OK, "st in1");
    CHECK(litenpu_model_get_output_info(m_state, 0u, &out0) == LITENPU_OK, "st out0");
    CHECK(litenpu_model_get_output_info(m_state, 1u, &out1) == LITENPU_OK, "st out1");
    CHECK(in1.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT &&
          out1.direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT, "state_inout direction");

    tmp_x = (uint8_t *)calloc(1u, in0.byte_size);
    tmp_y = (uint8_t *)calloc(1u, out0.byte_size);
    CHECK(tmp_x && tmp_y, "alloc st tmp");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in1.byte_size, &hv_bo) == LITENPU_OK, "hv_bo");
    CHECK(litenpu_bo_alloc_ex(dev, LITENPU_BO_INPUT, (uint64_t)in1.byte_size, 64ULL,
                              LITENPU_BO_FLAG_DEVICE_ONLY, &dev_bo) == LITENPU_OK, "dev_bo");
    CHECK(posix_memalign(&uptr_mem, 64u, (size_t)in1.byte_size) == 0 && uptr_mem != NULL, "uptr mem");
    memset(uptr_mem, 0, (size_t)in1.byte_size);
    CHECK(litenpu_bo_import_userptr(dev, LITENPU_BO_INPUT, uptr_mem, (uint64_t)in1.byte_size,
                                    LITENPU_BO_IMPORT_FLAG_WRITE, &uptr_bo) == LITENPU_OK, "uptr_bo");
    CHECK(litenpu_mock_bctx_dmabuf_create(dev->bctx, (uint64_t)in1.byte_size, 0u,
                                          &dmabuf_fd, &dmabuf_back) == LITENPU_OK, "dmabuf create");
    CHECK(litenpu_bo_import_dmabuf_internal(dev, LITENPU_BO_INPUT, dmabuf_fd, 0u, &dmabuf_bo) == LITENPU_OK,
          "dmabuf_bo");

    init_raw_view(&ins[0], &in0, tmp_x);
    init_raw_view(&outs[0], &out0, tmp_y);

    /* STATE_INOUT with ONCHIP BO */
    init_raw_view(&ins[1], &in1, NULL); ins[1].bo = oc_bo;
    init_raw_view(&outs[1], &out1, NULL); outs[1].bo = hv_bo;
    CHECK(litenpu_context_run(ctx_state, ins, 2u, outs, 2u, NULL) != LITENPU_OK, "state ONCHIP rejected");

    /* STATE_INOUT with DEVICE_ONLY BO */
    init_raw_view(&ins[1], &in1, NULL); ins[1].bo = dev_bo;
    init_raw_view(&outs[1], &out1, NULL); outs[1].bo = hv_bo;
    CHECK(litenpu_context_run(ctx_state, ins, 2u, outs, 2u, NULL) == LITENPU_ERR_UNSUPPORTED_OP,
          "state DEVICE_ONLY rejected");

    /* STATE_INOUT with IMPORTED_USERPTR BO */
    init_raw_view(&ins[1], &in1, NULL); ins[1].bo = uptr_bo;
    init_raw_view(&outs[1], &out1, NULL); outs[1].bo = hv_bo;
    CHECK(litenpu_context_run(ctx_state, ins, 2u, outs, 2u, NULL) == LITENPU_ERR_UNSUPPORTED_OP,
          "state IMPORTED_USERPTR rejected");

    /* STATE_INOUT with IMPORTED_DMABUF BO */
    init_raw_view(&ins[1], &in1, NULL); ins[1].bo = dmabuf_bo;
    init_raw_view(&outs[1], &out1, NULL); outs[1].bo = hv_bo;
    CHECK(litenpu_context_run(ctx_state, ins, 2u, outs, 2u, NULL) == LITENPU_ERR_UNSUPPORTED_OP,
          "state IMPORTED_DMABUF rejected");

    /* STATE_INOUT with raw host pointer (no BO) */
    init_raw_view(&ins[1], &in1, uptr_mem);
    init_raw_view(&outs[1], &out1, NULL); outs[1].bo = hv_bo;
    CHECK(litenpu_context_run(ctx_state, ins, 2u, outs, 2u, NULL) == LITENPU_ERR_UNSUPPORTED_OP,
          "state non-BO rejected");

    /* STATE_INOUT aliasing (in BO == out BO) */
    init_raw_view(&ins[1], &in1, NULL); ins[1].bo = hv_bo;
    init_raw_view(&outs[1], &out1, NULL); outs[1].bo = hv_bo;
    CHECK(litenpu_context_run(ctx_state, ins, 2u, outs, 2u, NULL) != LITENPU_OK,
          "state aliased in==out BO rejected");

    /* Verify ZERO HW jobs were submitted across all negative checks! */
    CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK && dstats.submitted_jobs == 0ULL,
          "runtime negatives submitted 0 HW jobs");

    litenpu_context_destroy(ctx_state);
    CHECK(litenpu_bo_free(dev, dmabuf_bo) == LITENPU_OK, "free dmabuf_bo");
    CHECK(litenpu_bo_free(dev, uptr_bo) == LITENPU_OK, "free uptr_bo");
    CHECK(litenpu_bo_free(dev, dev_bo) == LITENPU_OK, "free dev_bo");
    CHECK(litenpu_bo_free(dev, hv_bo) == LITENPU_OK, "free hv_bo");
    CHECK(litenpu_bo_free(dev, oc_bo) == LITENPU_OK, "free oc_bo");
    litenpu_model_destroy(m_state);
    litenpu_model_destroy(m_staged);
    CHECK(active_bo_count(dev) == 0u, "runtime negatives zero BO leaks");
    litenpu_close(dev);
    free(uptr_mem);
    free(tmp_x); free(tmp_y);
    free(pkg_staged); free(pkg_state);
    printf("OK runtime_negatives=8 submitted_jobs=0\n");
    return 0;
}

/* Command 5: state_inout_pingpong <uri> <pkg_state> <x0..x3> <y0..y3> <s0..s3> */
static int cmd_state_inout_pingpong(int argc, char **argv)
{
    const char *uri = argv[2];
    const char *pkg_path = argv[3];
    uint8_t *pkg;
    size_t pkg_len = 0u;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_context_cfg_t ccfg;
    litenpu_context_t *ctx = NULL;
    litenpu_io_info_t in0, in1, out0, out1;
    litenpu_bo_t *s_bo[2] = {NULL, NULL};
    uint32_t step;

    (void)argc;
    pkg = read_all(pkg_path, &pkg_len);
    CHECK(pkg != NULL, "read state pkg");
    CHECK(open_mock_dev(uri, &dev) == LITENPU_OK, "open dev");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    CHECK(litenpu_model_load_buffer(dev, pkg, pkg_len, &mcfg, &model) == LITENPU_OK, "load state model");
    litenpu_context_cfg_init_default(&ccfg);
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK, "create state ctx");
    CHECK(litenpu_model_get_input_info(model, 0u, &in0) == LITENPU_OK &&
          litenpu_model_get_input_info(model, 1u, &in1) == LITENPU_OK &&
          litenpu_model_get_output_info(model, 0u, &out0) == LITENPU_OK &&
          litenpu_model_get_output_info(model, 1u, &out1) == LITENPU_OK, "state io infos");
    CHECK(litenpu_bo_alloc(dev, LITENPU_BO_INPUT, (uint64_t)in1.byte_size, &s_bo[0]) == LITENPU_OK &&
          litenpu_bo_alloc(dev, LITENPU_BO_OUTPUT, (uint64_t)out1.byte_size, &s_bo[1]) == LITENPU_OK,
          "alloc pingpong state BOs");
    memset(litenpu_bo_host_ptr(s_bo[0]), 0, (size_t)in1.byte_size);
    memset(litenpu_bo_host_ptr(s_bo[1]), 0, (size_t)out1.byte_size);

    for (step = 0u; step < 4u; ++step) {
        size_t lx = 0u, ly = 0u, ls = 0u;
        uint8_t *x = read_all(argv[4 + step], &lx);
        uint8_t *ey = read_all(argv[8 + step], &ly);
        uint8_t *es = read_all(argv[12 + step], &ls);
        uint8_t *y = (uint8_t *)calloc(1u, ly);
        litenpu_tensor_view_t ins[2], outs[2];
        litenpu_bo_t *bo_in = s_bo[step & 1u];
        litenpu_bo_t *bo_out = s_bo[(step + 1u) & 1u];
        CHECK(x && ey && es && y, "read step tensors");
        init_raw_view(&ins[0], &in0, x);
        init_raw_view(&ins[1], &in1, NULL); ins[1].bo = bo_in;
        init_raw_view(&outs[0], &out0, y);
        init_raw_view(&outs[1], &out1, NULL); outs[1].bo = bo_out;
        CHECK(litenpu_context_run(ctx, ins, 2u, outs, 2u, NULL) == LITENPU_OK, "state step run");
        CHECK(memcmp(y, ey, ly) == 0, "state step Y 0-ULP");
        CHECK(memcmp(litenpu_bo_host_ptr(bo_out), es, ls) == 0, "state step state_out 0-ULP");
        free(x); free(ey); free(es); free(y);
    }

    litenpu_context_destroy(ctx);
    CHECK(litenpu_bo_free(dev, s_bo[0]) == LITENPU_OK &&
          litenpu_bo_free(dev, s_bo[1]) == LITENPU_OK, "free pingpong BOs");
    litenpu_model_destroy(model);
    CHECK(active_bo_count(dev) == 0u, "state zero BO leaks");
    litenpu_close(dev);
    free(pkg);
    printf("OK state_steps=4\n");
    return 0;
}

/* Command 6: fault_recovery <uri> <pkg_fanout> <inA> <expA0> <expA1> <inB> <expB0> <expB1> */
static int cmd_fault_recovery(int argc, char **argv)
{
    const char *uri = argv[2];
    uint8_t *pkg, *inA, *eA0, *eA1, *inB, *eB0, *eB1;
    uint8_t *o0, *o1;
    size_t lpkg, linA, leA0, leA1, linB, leB0, leB1;
    litenpu_device_t *dev = NULL;
    litenpu_model_t *model = NULL;
    litenpu_context_t *ctx = NULL;
    litenpu_model_cfg_t mcfg;
    litenpu_context_cfg_t ccfg;
    litenpu_device_info_t base_info, end_info;
    litenpu_device_stats_t dstats;
    litenpu_io_info_t in_info, out_infos[2];
    litenpu_tensor_view_t v_inA, v_inB, v_outs[2];
    uint64_t avail_with_ctx;
    int rc;

    (void)argc;
    pkg = read_all(argv[3], &lpkg);
    inA = read_all(argv[4], &linA);
    eA0 = read_all(argv[5], &leA0);
    eA1 = read_all(argv[6], &leA1);
    inB = read_all(argv[7], &linB);
    eB0 = read_all(argv[8], &leB0);
    eB1 = read_all(argv[9], &leB1);
    CHECK(pkg && inA && eA0 && eA1 && inB && eB0 && eB1, "read recovery fixtures");
    o0 = (uint8_t *)calloc(1u, leA0);
    o1 = (uint8_t *)calloc(1u, leA1);
    CHECK(o0 && o1, "alloc recovery outs");

    CHECK(open_mock_dev(uri, &dev) == LITENPU_OK, "open recovery dev");
    CHECK(litenpu_get_device_info(dev, &base_info) == LITENPU_OK, "base info");
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = true;
    CHECK(litenpu_model_load_buffer(dev, pkg, lpkg, &mcfg, &model) == LITENPU_OK, "load fanout");
    litenpu_context_cfg_init_default(&ccfg);
    CHECK(litenpu_model_create_context(model, &ccfg, &ctx) == LITENPU_OK, "create ctx");
    avail_with_ctx = litenpu_onchip_avail_bytes(dev, 0u);
    CHECK(avail_with_ctx == 16384ULL, "112 KiB ONCHIP reserved for recovery ctx");

    CHECK(litenpu_model_get_input_info(model, 0u, &in_info) == LITENPU_OK &&
          litenpu_model_get_output_info(model, 0u, &out_infos[0]) == LITENPU_OK &&
          litenpu_model_get_output_info(model, 1u, &out_infos[1]) == LITENPU_OK, "io infos");
    init_raw_view(&v_inA, &in_info, inA);
    init_raw_view(&v_inB, &in_info, inB);
    init_raw_view(&v_outs[0], &out_infos[0], o0);
    init_raw_view(&v_outs[1], &out_infos[1], o1);

    /* Warm clean baseline run on input A. */
    CHECK(litenpu_context_run(ctx, &v_inA, 1u, v_outs, 2u, NULL) == LITENPU_OK, "baseline A ok");
    CHECK(memcmp(o0, eA0, leA0) == 0 && memcmp(o1, eA1, leA1) == 0, "baseline A 0-ULP");

    /* 6A: Inject DMA_ERR at desc 1 (right AFTER COPY_2D COPY_IN wrote input A into ONCHIP!). */
    CHECK(litenpu_mock_inject_error(dev, 0u, LITENPU_STATUS_DMA_ERR, 1u) == LITENPU_OK, "arm DMA_ERR");
    rc = litenpu_context_run(ctx, &v_inA, 1u, v_outs, 2u, NULL);
    CHECK(rc == LITENPU_ERR_HAL_DMA, "mid-run DMA_ERR returned");
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == avail_with_ctx, "DMA_ERR preserved live ONCHIP reservation");
    CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK && dstats.active_jobs == 0u, "DMA_ERR 0 active_jobs");
    /* Immediately run fresh input B -> must overwrite ONCHIP cleanly and match 0-ULP! */
    memset(o0, 0xCC, leB0); memset(o1, 0xCC, leB1);
    CHECK(litenpu_context_run(ctx, &v_inB, 1u, v_outs, 2u, NULL) == LITENPU_OK, "post DMA_ERR B ok");
    CHECK(memcmp(o0, eB0, leB0) == 0 && memcmp(o1, eB1, leB1) == 0, "post DMA_ERR B 0-ULP");

    /* 6B: Inject CFG_ERR at desc 1 (right after COPY_IN). */
    CHECK(litenpu_mock_inject_error(dev, 0u, LITENPU_STATUS_CFG_ERR, 1u) == LITENPU_OK, "arm CFG_ERR");
    rc = litenpu_context_run(ctx, &v_inB, 1u, v_outs, 2u, NULL);
    CHECK(rc == LITENPU_ERR_HAL_CFG, "mid-run CFG_ERR returned");
    CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK && dstats.active_jobs == 0u, "CFG_ERR 0 active_jobs");
    memset(o0, 0xCC, leA0); memset(o1, 0xCC, leA1);
    CHECK(litenpu_context_run(ctx, &v_inA, 1u, v_outs, 2u, NULL) == LITENPU_OK, "post CFG_ERR A ok");
    CHECK(memcmp(o0, eA0, leA0) == 0 && memcmp(o1, eA1, leA1) == 0, "post CFG_ERR A 0-ULP");

    /* 6C: Inject DMA_TIMEOUT at desc 1 (right after COPY_IN). */
    CHECK(litenpu_mock_inject_error(dev, 0u, LITENPU_STATUS_DMA_TIMEOUT, 1u) == LITENPU_OK, "arm DMA_TIMEOUT");
    rc = litenpu_context_run(ctx, &v_inA, 1u, v_outs, 2u, NULL);
    CHECK(rc == LITENPU_ERR_HAL_TIMEOUT, "mid-run DMA_TIMEOUT returned");
    CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK && dstats.active_jobs == 0u, "TIMEOUT 0 active_jobs");
    memset(o0, 0xCC, leB0); memset(o1, 0xCC, leB1);
    CHECK(litenpu_context_run(ctx, &v_inB, 1u, v_outs, 2u, NULL) == LITENPU_OK, "post TIMEOUT B ok");
    CHECK(memcmp(o0, eB0, leB0) == 0 && memcmp(o1, eB1, leB1) == 0, "post TIMEOUT B 0-ULP");

    /* 6D: Async mid-run fault + poll/cancel + explicit soft_reset_core + device_reset drain. */
    {
        litenpu_async_handle_t h;
        CHECK(litenpu_mock_inject_error(dev, 0u, LITENPU_STATUS_DMA_ERR, 1u) == LITENPU_OK, "arm async DMA_ERR");
        CHECK(litenpu_context_run_async(ctx, &v_inA, 1u, v_outs, 2u, &h) == LITENPU_OK, "async submit");
        rc = litenpu_context_wait(ctx, h, 5000u, NULL);
        CHECK(rc == LITENPU_ERR_HAL_DMA, "async wait DMA_ERR");
        /* Explicit soft_reset_core + device_reset drain while workspace is live. */
        CHECK(litenpu_soft_reset_core(dev, 0u) == LITENPU_OK, "soft_reset_core");
        CHECK(litenpu_device_reset(dev) == LITENPU_OK, "device_reset");
        CHECK(litenpu_onchip_avail_bytes(dev, 0u) == avail_with_ctx, "reset preserved live workspace ONCHIP");
        CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK && dstats.active_jobs == 0u, "reset 0 active_jobs");
        /* Immediate sync + async runs on fresh input A & B must succeed 0-ULP! */
        memset(o0, 0xAA, leA0); memset(o1, 0xAA, leA1);
        CHECK(litenpu_context_run(ctx, &v_inA, 1u, v_outs, 2u, NULL) == LITENPU_OK, "post reset sync A ok");
        CHECK(memcmp(o0, eA0, leA0) == 0 && memcmp(o1, eA1, leA1) == 0, "post reset sync A 0-ULP");

        memset(o0, 0x55, leB0); memset(o1, 0x55, leB1);
        CHECK(litenpu_context_run_async(ctx, &v_inB, 1u, v_outs, 2u, &h) == LITENPU_OK, "post reset async B");
        CHECK(litenpu_context_wait(ctx, h, 5000u, NULL) == LITENPU_OK, "post reset async B wait");
        CHECK(memcmp(o0, eB0, leB0) == 0 && memcmp(o1, eB1, leB1) == 0, "post reset async B 0-ULP");

        /* Also exercise cancel on a completed/active handle cleanly. */
        CHECK(litenpu_context_run_async(ctx, &v_inA, 1u, v_outs, 2u, &h) == LITENPU_OK, "async for cancel");
        rc = litenpu_context_cancel(ctx, h);
        CHECK(rc == LITENPU_OK || rc == LITENPU_ERR_BUSY || rc == LITENPU_ERR_JOB_NOT_FOUND,
              "cancel clean return");
        (void)litenpu_context_wait(ctx, h, 5000u, NULL);
        CHECK(litenpu_context_run(ctx, &v_inB, 1u, v_outs, 2u, NULL) == LITENPU_OK, "post cancel B ok");
        CHECK(memcmp(o0, eB0, leB0) == 0 && memcmp(o1, eB1, leB1) == 0, "post cancel B 0-ULP");
    }

    CHECK(litenpu_get_device_stats(dev, &dstats) == LITENPU_OK, "final stats");
    CHECK(dstats.active_jobs == 0u && dstats.watchdog_resets >= 4u, "watchdog resets recorded & 0 active");

    litenpu_context_destroy(ctx);
    litenpu_model_destroy(model);
    CHECK(active_bo_count(dev) == 0u, "recovery teardown zero BO leaks");
    CHECK(litenpu_get_device_info(dev, &end_info) == LITENPU_OK, "end info");
    CHECK(end_info.mem_free_bytes == base_info.mem_free_bytes, "recovery mem_free restored");
    CHECK(litenpu_onchip_avail_bytes(dev, 0u) == 131072ULL, "recovery onchip restored");
    litenpu_close(dev);
    free(pkg); free(inA); free(eA0); free(eA1); free(inB); free(eB0); free(eB1);
    free(o0); free(o1);
    printf("OK recovery_cases=5 watchdog_resets=%u completed_jobs=%llu\n",
           (unsigned)dstats.watchdog_resets,
           (unsigned long long)dstats.completed_jobs);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "missing command\n");
        return 2;
    }
    if (strcmp(argv[1], "positive_run") == 0) {
        return cmd_positive_run(argc, argv);
    }
    if (strcmp(argv[1], "capacity_and_fallback") == 0) {
        return cmd_capacity_and_fallback(argc, argv);
    }
    if (strcmp(argv[1], "reject_pkg") == 0) {
        return cmd_reject_pkg(argc, argv);
    }
    if (strcmp(argv[1], "runtime_negatives") == 0) {
        return cmd_runtime_negatives(argc, argv);
    }
    if (strcmp(argv[1], "state_inout_pingpong") == 0) {
        return cmd_state_inout_pingpong(argc, argv);
    }
    if (strcmp(argv[1], "fault_recovery") == 0) {
        return cmd_fault_recovery(argc, argv);
    }
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    return 2;
}
"""


def _compile_asan_probe(cc: list[str], env: dict[str, str]) -> Path:
    inc_dir = Path(get_driver_include_dir())
    int_dir = Path(get_driver_internal_include_dir())
    com_dir = Path(get_driver_common_dir())
    bak_dir = Path(get_driver_backends_dir())
    common_srcs, backend_srcs = _resolve_probe_sources()
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _write_if_changed(_ASAN_PROBE_SRC, _ASAN_PROBE_C)

    obj_dir = _WORK_DIR / "obj_asan"
    exe_path = _WORK_DIR / "pf1r_asan_probe"
    san_flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g", "-O1"]
    common_flags = [
        "-std=c99", "-D_POSIX_C_SOURCE=200809L", "-D_DEFAULT_SOURCE", "-D_FILE_OFFSET_BITS=64",
        *san_flags, "-Wall", "-Wextra", "-Werror",
        f"-I{inc_dir}", f"-I{int_dir}", f"-I{com_dir}", f"-I{bak_dir}",
    ]
    all_srcs = [*common_srcs, *backend_srcs, _ASAN_PROBE_SRC]
    jobs: list[tuple[Path, Path, list[str]]] = []
    objs: list[Path] = []
    for src in all_srcs:
        tag = f"{src.parent.name}_{src.stem}.o"
        obj = obj_dir / tag
        objs.append(obj)
        if not obj.is_file() or obj.stat().st_mtime < src.stat().st_mtime:
            jobs.append((src, obj, common_flags))

    if jobs:
        def _one(job: tuple[Path, Path, list[str]]):
            s, o, fl = job
            o.parent.mkdir(parents=True, exist_ok=True)
            return o, subprocess.run(
                [*cc, *fl, "-c", str(s), "-o", str(o)],
                cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False,
            )

        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            for obj, proc in pool.map(_one, jobs):
                if proc.returncode != 0:
                    raise AssertionError(
                        f"ASAN compile failed for {obj.name}:\n{proc.stdout}\n{proc.stderr}"
                    )

    need_link = (not exe_path.is_file()) or any(
        o.stat().st_mtime > exe_path.stat().st_mtime for o in objs
    )
    if need_link:
        proc = subprocess.run(
            [*cc, *san_flags, "-o", str(exe_path), *[str(o) for o in objs], "-pthread", "-lm"],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"ASAN probe link failed:\n{proc.stdout}\n{proc.stderr}")
    return exe_path


def _compile_shared_client(cc: list[str], lib_so: Path, env: dict[str, str]) -> Path:
    inc_dir = Path(get_driver_include_dir())
    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    _write_if_changed(_SHARED_CLIENT_SRC, _SHARED_CLIENT_C)
    exe_path = _WORK_DIR / "pf1r_shared_so_client"
    need_build = (
        not exe_path.is_file()
        or exe_path.stat().st_mtime < _SHARED_CLIENT_SRC.stat().st_mtime
        or exe_path.stat().st_mtime < lib_so.stat().st_mtime
    )
    if need_build:
        proc = subprocess.run(
            [
                *cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{inc_dir}", str(_SHARED_CLIENT_SRC),
                f"-L{lib_so.parent}", f"-Wl,-rpath,{lib_so.parent}",
                "-llitenpu", "-pthread", "-lm",
                "-o", str(exe_path),
            ],
            cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Shared-SO client build failed:\n{proc.stdout}\n{proc.stderr}"
            )
    return exe_path


def _parse_kv(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


# Test Suite ---------------------------------------------------------------------------------------

class TestPF1ROnchipRuntimeStaging(unittest.TestCase):
    """End-to-end C99 liblitenpu.so + ASAN/UBSAN runtime ONCHIP staging tests (PF1.R / G-PF1R)."""

    env: dict[str, str]
    asan_probe: Path
    shared_client: Path
    metrics: dict[str, object]

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env()
        # Keep ASAN fast and leak-detecting under Linux containers.
        cls.env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:abort_on_error=0"
        cls.env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        _FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        cc = _find_cc()
        lib_so = _ensure_shared_driver_mock(cls.env)
        cls.shared_client = _compile_shared_client(cc, lib_so, cls.env)
        cls.asan_probe = _compile_asan_probe(cc, cls.env)
        cls.metrics = {
            "stage": "PF1.R",
            "gate": "G-PF1R",
            "scenarios": {},
            "capacity_checks": {},
            "negative_matrix": {},
            "recovery_matrix": {},
            "static_guards": {},
        }

    def _run_cmd(self, argv: list[str], *, label: str) -> dict[str, str]:
        proc = subprocess.run(
            argv,
            cwd=str(_REPO_ROOT),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"{label} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        ok_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("OK ")]
        self.assertTrue(ok_lines, f"{label}: missing OK line in stdout:\n{proc.stdout}")
        return _parse_kv(ok_lines[-1])

    # 1. M=32 Single GEMM (SLICE & CONCAT ONCHIP COPY_IN) ------------------------------------------

    def test_01_m32_single_gemm_slice_and_concat_0ulp(self) -> None:
        hw = _hw_mock_128k()
        model = _build_single_gemm_onnx(32, 3584, 64, name="pf1r_m32_gemm", seed=101)

        ddr_res = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="off")
        slice_res = packer.compile_onnx_to_package(
            model, hw_config=hw, onchip_io_staging="auto", strict_hw=True
        )
        concat_res = pb.compile_onnx_to_v6_package(
            model,
            hw_config=hw,
            placement_policy=ActivationPlacementPolicy(staging_copy_op=StagingStepOpChoice.CONCAT),
        )

        emu_ddr = GoldenTileEmulator(ddr_res.pkg_bytes, hw_config=hw)
        emu_slice = GoldenTileEmulator(slice_res.pkg_bytes, hw_config=hw)
        emu_concat = GoldenTileEmulator(concat_res.pkg_bytes, hw_config=hw)

        x_u, _x_b = _make_sample_inputs(32, 3584, seed=1101)
        y_ddr = np.asarray(emu_ddr.run(x_u), dtype=np.int8).reshape(-1)
        y_slice = np.asarray(emu_slice.run(x_u), dtype=np.int8).reshape(-1)
        y_concat = np.asarray(emu_concat.run(x_u), dtype=np.int8).reshape(-1)
        np.testing.assert_array_equal(y_slice, y_ddr)
        np.testing.assert_array_equal(y_concat, y_ddr)

        p_in = _FIXTURE_DIR / "t01_in.bin"
        p_exp = _FIXTURE_DIR / "t01_exp.bin"
        p_ddr = _FIXTURE_DIR / "t01_ddr.pkg"
        p_slice = _FIXTURE_DIR / "t01_slice.pkg"
        p_concat = _FIXTURE_DIR / "t01_concat.pkg"
        p_in.write_bytes(np.ascontiguousarray(x_u).tobytes())
        p_exp.write_bytes(np.ascontiguousarray(y_ddr).tobytes())
        p_ddr.write_bytes(ddr_res.pkg_bytes)
        p_slice.write_bytes(slice_res.pkg_bytes)
        p_concat.write_bytes(concat_res.pkg_bytes)

        # DDR baseline in liblitenpu.so + ASAN probe.
        self._run_cmd(
            [str(self.shared_client), "run", _MOCK_URI_128K, str(p_ddr), str(p_in), str(p_exp)],
            label="t01_so_ddr",
        )
        kv_ddr = self._run_cmd(
            [str(self.asan_probe), "positive_run", _MOCK_URI_128K, str(p_ddr), str(p_in), str(p_exp)],
            label="t01_asan_ddr",
        )
        self.assertEqual(int(kv_ddr["copy2d"]), 0)
        self.assertEqual(int(kv_ddr["onchip_reserved"]), 0)

        # SLICE ONCHIP COPY_IN in liblitenpu.so + ASAN probe.
        self._run_cmd(
            [str(self.shared_client), "run", _MOCK_URI_128K, str(p_slice), str(p_in), str(p_exp)],
            label="t01_so_slice",
        )
        kv_slice = self._run_cmd(
            [str(self.asan_probe), "positive_run", _MOCK_URI_128K, str(p_slice), str(p_in), str(p_exp)],
            label="t01_asan_slice",
        )
        self.assertEqual(int(kv_slice["copy2d"]), 1)
        self.assertEqual(int(kv_slice["copy_in"]), 1)
        self.assertEqual(int(kv_slice["copy_out"]), 0)
        self.assertEqual(int(kv_slice["set_base_onchip"]), 0)
        self.assertEqual(int(kv_slice["onchip_reserved"]), 32 * 3584)

        # CONCAT ONCHIP COPY_IN in liblitenpu.so + ASAN probe.
        self._run_cmd(
            [str(self.shared_client), "run", _MOCK_URI_128K, str(p_concat), str(p_in), str(p_exp)],
            label="t01_so_concat",
        )
        kv_concat = self._run_cmd(
            [str(self.asan_probe), "positive_run", _MOCK_URI_128K, str(p_concat), str(p_in), str(p_exp)],
            label="t01_asan_concat",
        )
        self.assertEqual(int(kv_concat["copy2d"]), 1)
        self.assertEqual(int(kv_concat["copy_in"]), 1)
        self.assertEqual(int(kv_concat["onchip_reserved"]), 32 * 3584)

        self.metrics["scenarios"]["m32_single_gemm_slice"] = {
            "copy2d_descriptors": int(kv_slice["copy2d"]),
            "copy_in_descriptors": int(kv_slice["copy_in"]),
            "copy_out_descriptors": int(kv_slice["copy_out"]),
            "onchip_bytes": int(kv_slice["onchip_reserved"]),
            "host_copies_on_onchip": 0,
            "max_abs_diff_ulp": 0,
            "liblitenpu_so_0ulp": True,
            "asan_ubsan_probe_0ulp": True,
        }
        self.metrics["scenarios"]["m32_single_gemm_concat"] = {
            "copy2d_descriptors": int(kv_concat["copy2d"]),
            "copy_in_descriptors": int(kv_concat["copy_in"]),
            "copy_out_descriptors": int(kv_concat["copy_out"]),
            "onchip_bytes": int(kv_concat["onchip_reserved"]),
            "host_copies_on_onchip": 0,
            "max_abs_diff_ulp": 0,
            "liblitenpu_so_0ulp": True,
            "asan_ubsan_probe_0ulp": True,
        }

    # 2. M=32 1-to-N `gate_proj + up_proj` Fan-Out (112 KiB <= 128 KiB, 1 shared COPY_2D) ----------

    def test_02_m32_fanout_gate_up_proj_single_copy2d_0ulp(self) -> None:
        hw = _hw_mock_128k()
        model = _build_fanout_gate_up_onnx(32, 3584, 64, seed=202)
        ddr_res = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="off")
        staged_res = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")

        emu_ddr = GoldenTileEmulator(ddr_res.pkg_bytes, hw_config=hw)
        emu_on = GoldenTileEmulator(staged_res.pkg_bytes, hw_config=hw)
        x_u, _ = _make_sample_inputs(32, 3584, seed=2202)
        out_ddr = emu_ddr.run_multi({"X": x_u})
        out_on = emu_on.run_multi({"X": x_u})
        out_names = [
            b.name for b in emu_on.io_bindings if int(b.direction) == int(IO_DIR_OUTPUT)
        ]
        self.assertEqual(len(out_names), 2)
        for nm in out_names:
            np.testing.assert_array_equal(out_on[nm], out_ddr[nm])

        p_in = _FIXTURE_DIR / "t02_in.bin"
        p_e0 = _FIXTURE_DIR / "t02_e0.bin"
        p_e1 = _FIXTURE_DIR / "t02_e1.bin"
        p_pkg = _FIXTURE_DIR / "t02_fanout.pkg"
        p_in.write_bytes(np.ascontiguousarray(x_u).tobytes())
        p_e0.write_bytes(np.ascontiguousarray(out_ddr[out_names[0]]).astype(np.int8).tobytes())
        p_e1.write_bytes(np.ascontiguousarray(out_ddr[out_names[1]]).astype(np.int8).tobytes())
        p_pkg.write_bytes(staged_res.pkg_bytes)

        # Public liblitenpu.so: ONCHIP active + 2nd context DDR fallback + FORCE_CPU all 0-ULP!
        self._run_cmd(
            [str(self.shared_client), "run_two_ctx", _MOCK_URI_128K,
             str(p_pkg), str(p_in), str(p_e0), str(p_e1)],
            label="t02_so_fanout_two_ctx",
        )
        self._run_cmd(
            [str(self.shared_client), "run_force_cpu", _MOCK_URI_128K,
             str(p_pkg), str(p_in), str(p_e0), str(p_e1)],
            label="t02_so_fanout_force_cpu",
        )
        kv = self._run_cmd(
            [str(self.asan_probe), "positive_run", _MOCK_URI_128K,
             str(p_pkg), str(p_in), str(p_e0), str(p_e1)],
            label="t02_asan_fanout",
        )
        self.assertEqual(int(kv["copy2d"]), 1)
        self.assertEqual(int(kv["copy_in"]), 1)
        self.assertEqual(int(kv["copy_out"]), 0)
        self.assertEqual(int(kv["onchip_reserved"]), 32 * 3584)
        self.assertLessEqual(int(kv["onchip_reserved"]), _XCKU5P_ONCHIP_BYTES)

        # Also verify exact XCKU5P 32x32x16 / 256-bit DMA 128 KiB geometry in ASAN probe!
        hw_ku = _hw_xcku5p_128k()
        ku_staged = packer.compile_onnx_to_package(model, hw_config=hw_ku, onchip_io_staging="auto")
        ku_emu = GoldenTileEmulator(ku_staged.pkg_bytes, hw_config=hw_ku)
        ku_out = ku_emu.run_multi({"X": x_u})
        p_ku_pkg = _FIXTURE_DIR / "t02_fanout_xcku5p.pkg"
        p_ku_e0 = _FIXTURE_DIR / "t02_ku_e0.bin"
        p_ku_e1 = _FIXTURE_DIR / "t02_ku_e1.bin"
        p_ku_pkg.write_bytes(ku_staged.pkg_bytes)
        p_ku_e0.write_bytes(np.ascontiguousarray(ku_out[out_names[0]]).astype(np.int8).tobytes())
        p_ku_e1.write_bytes(np.ascontiguousarray(ku_out[out_names[1]]).astype(np.int8).tobytes())
        kv_ku = self._run_cmd(
            [str(self.asan_probe), "positive_run", "xcku5p_128k",
             str(p_ku_pkg), str(p_in), str(p_ku_e0), str(p_ku_e1)],
            label="t02_asan_fanout_xcku5p",
        )
        self.assertEqual(int(kv_ku["copy2d"]), 1)
        self.assertEqual(int(kv_ku["onchip_reserved"]), 32 * 3584)

        self.metrics["scenarios"]["m32_fanout_gate_up_112kib"] = {
            "copy2d_descriptors": int(kv["copy2d"]),
            "copy_in_descriptors": int(kv["copy_in"]),
            "fanout_consumers": 2,
            "fanout_reuse_ratio": 2.0,
            "onchip_bytes": int(kv["onchip_reserved"]),
            "onchip_capacity_bytes": _XCKU5P_ONCHIP_BYTES,
            "host_copies_on_onchip": 0,
            "ddr_fallback_0ulp": True,
            "force_cpu_0ulp": True,
            "xcku5p_32x32x16_0ulp": True,
            "max_abs_diff_ulp": 0,
            "liblitenpu_so_0ulp": True,
            "asan_ubsan_probe_0ulp": True,
        }

    # 3. M=32 COPY_IN + COPY_OUT, Mixed Slot 4 + Slot 6, and STATE_INOUT ---------------------------

    def test_03_m32_copy_in_out_chained_and_mixed_slot4_slot6_and_state_inout(self) -> None:
        hw = _hw_mock_128k()

        # 3A: COPY_IN + COPY_OUT chained GEMMs (2 COPY_2D steps).
        m_chain = _build_copy_in_out_reuse_onnx(32, 256, seed=303)
        c_ddr = packer.compile_onnx_to_package(m_chain, hw_config=hw, onchip_io_staging="off")
        c_on = packer.compile_onnx_to_package(m_chain, hw_config=hw, onchip_io_staging="auto")
        emu_c = GoldenTileEmulator(c_ddr.pkg_bytes, hw_config=hw)
        x_c, _ = _make_sample_inputs(32, 256, seed=3303)
        out_c = emu_c.run_multi({"X": x_c})
        c_names = [b.name for b in emu_c.io_bindings if int(b.direction) == int(IO_DIR_OUTPUT)]
        self.assertEqual(len(c_names), 2)

        p_cin = _FIXTURE_DIR / "t03_chain_in.bin"
        p_ce0 = _FIXTURE_DIR / "t03_chain_e0.bin"
        p_ce1 = _FIXTURE_DIR / "t03_chain_e1.bin"
        p_cpkg = _FIXTURE_DIR / "t03_chain.pkg"
        p_cin.write_bytes(np.ascontiguousarray(x_c).tobytes())
        p_ce0.write_bytes(np.ascontiguousarray(out_c[c_names[0]]).astype(np.int8).tobytes())
        p_ce1.write_bytes(np.ascontiguousarray(out_c[c_names[1]]).astype(np.int8).tobytes())
        p_cpkg.write_bytes(c_on.pkg_bytes)

        self._run_cmd(
            [str(self.shared_client), "run_two_ctx", _MOCK_URI_128K,
             str(p_cpkg), str(p_cin), str(p_ce0), str(p_ce1)],
            label="t03_so_chain",
        )
        kv_chain = self._run_cmd(
            [str(self.asan_probe), "positive_run", _MOCK_URI_128K,
             str(p_cpkg), str(p_cin), str(p_ce0), str(p_ce1)],
            label="t03_asan_chain",
        )
        self.assertEqual(int(kv_chain["copy2d"]), 2)
        self.assertEqual(int(kv_chain["copy_in"]), 1)
        self.assertEqual(int(kv_chain["copy_out"]), 1)
        self.assertGreater(int(kv_chain["onchip_reserved"]), 0)

        # 3B: Mixed slot 4 ONCHIP + slot 6 `arena_ddr` sibling (7-slot plan).
        m_mix = _build_mixed_slot4_slot6_onnx(32, 256, 5120, seed=404)
        mix_on = packer.compile_onnx_to_package(m_mix, hw_config=hw, onchip_io_staging="auto")
        self.assertEqual(len(mix_on.parsed_package.buffers), 7)
        emu_mix = GoldenTileEmulator(mix_on.pkg_bytes, hw_config=hw)
        x_m, _ = _make_sample_inputs(32, 256, seed=4404)
        out_m = emu_mix.run_multi({"X": x_m})
        m_names = [b.name for b in emu_mix.io_bindings if int(b.direction) == int(IO_DIR_OUTPUT)]

        p_min = _FIXTURE_DIR / "t03_mix_in.bin"
        p_me0 = _FIXTURE_DIR / "t03_mix_e0.bin"
        p_mpkg = _FIXTURE_DIR / "t03_mix.pkg"
        p_min.write_bytes(np.ascontiguousarray(x_m).tobytes())
        p_me0.write_bytes(np.ascontiguousarray(out_m[m_names[0]]).astype(np.int8).tobytes())
        # Patch total_onchip_bytes to 96 KiB so 2nd context triggers slot 4+6 merged-subview DDR fallback!
        mix_pkg_96k = ps.build_v6_package(mix_on.parsed_package.plan, total_onchip_bytes=96 * 1024)
        p_mpkg.write_bytes(mix_pkg_96k)

        self._run_cmd(
            [str(self.shared_client), "run_two_ctx", _MOCK_URI_128K,
             str(p_mpkg), str(p_min), str(p_me0)],
            label="t03_so_mixed_slot4_slot6",
        )
        kv_mix = self._run_cmd(
            [str(self.asan_probe), "positive_run", _MOCK_URI_128K,
             str(p_mpkg), str(p_min), str(p_me0)],
            label="t03_asan_mixed_slot4_slot6",
        )
        self.assertGreaterEqual(int(kv_mix["copy2d"]), 1)
        self.assertEqual(int(kv_mix["onchip_reserved"]), 96 * 1024)

        # 3C: STATE_INOUT 4-step ping-pong on ONCHIP-staged model (HOST_VISIBLE state BOs, 0-ULP).
        m_st = _build_state_inout_gemm_add_onnx(32, 256, seed=901)
        st_on = packer.compile_onnx_to_package(
            m_st, hw_config=hw, state_inout="state_in=state_out", onchip_io_staging="auto",
        )
        emu_st = GoldenTileEmulator(st_on.pkg_bytes, hw_config=hw)
        p_stpkg = _FIXTURE_DIR / "t03_state.pkg"
        p_stpkg.write_bytes(st_on.pkg_bytes)
        rng = np.random.default_rng(9901)
        s_cur = np.zeros((32, 256), dtype=np.int8)
        x_paths, y_paths, s_paths = [], [], []
        for k in range(4):
            x_k = rng.integers(-32, 33, size=(32, 256), dtype=np.int8)
            o_k = emu_st.run_multi({"X": x_k, "state_in": s_cur})
            px = _FIXTURE_DIR / f"t03_st_x{k}.bin"
            py = _FIXTURE_DIR / f"t03_st_y{k}.bin"
            ps_out = _FIXTURE_DIR / f"t03_st_s{k}.bin"
            px.write_bytes(np.ascontiguousarray(x_k).tobytes())
            py.write_bytes(np.ascontiguousarray(o_k["Y"]).astype(np.int8).tobytes())
            ps_out.write_bytes(np.ascontiguousarray(o_k["state_out"]).astype(np.int8).tobytes())
            x_paths.append(str(px))
            y_paths.append(str(py))
            s_paths.append(str(ps_out))
            s_cur = np.asarray(o_k["state_out"], dtype=np.int8).reshape(32, 256).copy()

        kv_st = self._run_cmd(
            [str(self.asan_probe), "state_inout_pingpong", _MOCK_URI_128K,
             str(p_stpkg), *x_paths, *y_paths, *s_paths],
            label="t03_asan_state_inout_4step",
        )
        self.assertEqual(int(kv_st["state_steps"]), 4)

        self.metrics["scenarios"]["m32_copy_in_out_chained"] = {
            "copy2d_descriptors": int(kv_chain["copy2d"]),
            "copy_in_descriptors": int(kv_chain["copy_in"]),
            "copy_out_descriptors": int(kv_chain["copy_out"]),
            "onchip_bytes": int(kv_chain["onchip_reserved"]),
            "host_copies_on_onchip": 0,
            "max_abs_diff_ulp": 0,
            "liblitenpu_so_0ulp": True,
            "asan_ubsan_probe_0ulp": True,
        }
        self.metrics["scenarios"]["m32_mixed_slot4_onchip_slot6_ddr"] = {
            "copy2d_descriptors": int(kv_mix["copy2d"]),
            "buffer_slots": 7,
            "onchip_bytes": int(kv_mix["onchip_reserved"]),
            "host_copies_on_onchip": 0,
            "ddr_subview_fallback_0ulp": True,
            "multi_slot_async_grow_0ulp": True,
            "max_abs_diff_ulp": 0,
            "liblitenpu_so_0ulp": True,
            "asan_ubsan_probe_0ulp": True,
        }
        self.metrics["scenarios"]["m32_state_inout_onchip_staged"] = {
            "pingpong_steps": 4,
            "state_inout_host_visible_only": True,
            "max_abs_diff_ulp": 0,
            "asan_ubsan_probe_0ulp": True,
        }

    # 4. Capacity Insufficient (0 B, overcap, COPY_2D OOB, multi-ws exhaustion, DDR fallback) ------

    def test_04_capacity_insufficient_and_fallback_zero_leaks(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_fanout_gate_up_onnx(32, 3584, 64, seed=402)
        staged = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        parsed = staged.parsed_package

        emu = GoldenTileEmulator(staged.pkg_bytes, hw_config=hw)
        x_u, _ = _make_sample_inputs(32, 3584, seed=4402)
        out_ref = emu.run_multi({"X": x_u})
        out_names = [b.name for b in emu.io_bindings if int(b.direction) == int(IO_DIR_OUTPUT)]

        # 4B: Over-capacity 256 KiB total_onchip_bytes.
        pkg_over = ps.build_v6_package(parsed.plan, total_onchip_bytes=256 * 1024)
        # 4A: Zero-ONCHIP geometry package still referencing ONCHIP.
        geom_zero = ps.make_hw_geometry(
            tile_m=hw.tile_m, tile_n=hw.tile_n, tile_k=hw.tile_k,
            simd_k=hw.simd_k, lanes_n=hw.lanes_n, dma_bus_width=hw.dma_bus_width,
            onchip_arena_bytes=0,
        )
        pkg_zero = ps.build_v6_package(
            replace(parsed.plan, hw_geometry=geom_zero, total_onchip_bytes=0)
        )
        # 4C: COPY_2D ONCHIP write OOB (offset 124 KiB + 112 KiB > 128 KiB).
        bad_relocs = list(parsed.plan.relocs)
        for ri, rel in enumerate(bad_relocs):
            if int(rel.template_byte_offset) == int(pp.HW_TILE_DESC_OFFSET_OUT_BASE) and int(rel.bo_slot) == 4:
                bad_relocs[ri] = replace(rel, bo_byte_offset=124 * 1024)
                break
        pkg_oob = ps.build_v6_package(replace(parsed.plan, relocs=tuple(bad_relocs)))

        p_112 = _FIXTURE_DIR / "t04_112k.pkg"
        p_over = _FIXTURE_DIR / "t04_over256k.pkg"
        p_zero = _FIXTURE_DIR / "t04_zero.pkg"
        p_oob = _FIXTURE_DIR / "t04_oob.pkg"
        p_in = _FIXTURE_DIR / "t04_in.bin"
        p_e0 = _FIXTURE_DIR / "t04_e0.bin"
        p_e1 = _FIXTURE_DIR / "t04_e1.bin"
        p_112.write_bytes(staged.pkg_bytes)
        p_over.write_bytes(pkg_over)
        p_zero.write_bytes(pkg_zero)
        p_oob.write_bytes(pkg_oob)
        p_in.write_bytes(np.ascontiguousarray(x_u).tobytes())
        p_e0.write_bytes(np.ascontiguousarray(out_ref[out_names[0]]).astype(np.int8).tobytes())
        p_e1.write_bytes(np.ascontiguousarray(out_ref[out_names[1]]).astype(np.int8).tobytes())

        kv = self._run_cmd(
            [
                str(self.asan_probe), "capacity_and_fallback",
                "xcku5p_128k", "xcku5p_0k",
                str(p_112), str(p_over), str(p_zero), str(p_oob),
                str(p_in), str(p_e0), str(p_e1),
            ],
            label="t04_capacity_and_fallback",
        )
        self.assertEqual(int(kv["capacity_checks"]), 5)
        self.assertEqual(int(kv["zero_leaks"]), 1)
        self.metrics["capacity_checks"] = {
            "passed": int(kv["capacity_checks"]),
            "total": 5,
            "zero_leaks": True,
        }

    # 5. Negative Rejection Matrix (0 HW Jobs Submitted Across ALL Cases!) -------------------------

    def test_05_negative_rejection_matrix_zero_hw_jobs(self) -> None:
        hw = _hw_xcku5p_128k()
        m_gemm = _build_single_gemm_onnx(32, 256, 64, name="pf1r_neg_gemm", seed=505)
        ddr_res = packer.compile_onnx_to_package(m_gemm, hw_config=hw, onchip_io_staging="off")
        staged_res = packer.compile_onnx_to_package(m_gemm, hw_config=hw, onchip_io_staging="auto")
        m_mix = _build_mixed_slot4_slot6_onnx(32, 256, 5120, seed=506)
        mix_res = packer.compile_onnx_to_package(m_mix, hw_config=hw, onchip_io_staging="auto")
        m_st = _build_state_inout_gemm_add_onnx(32, 256, seed=507)
        st_res = packer.compile_onnx_to_package(
            m_st, hw_config=hw, state_inout="state_in=state_out", onchip_io_staging="auto",
        )

        p_ddr = ddr_res.parsed_package
        p_stg = staged_res.parsed_package
        p_mix = mix_res.parsed_package
        p_st = st_res.parsed_package

        neg_pkgs: dict[str, bytes] = {}

        # 5A: Illegal mixed slot 4 (mixes ONCHIP and RAW tensors in slot 4).
        mix_t = list(p_mix.plan.tensors)
        flipped = False
        for i, t in enumerate(mix_t):
            if any(int(sp.buffer_slot) == 4 for sp in t.spans) and int(t.layout_kind) == int(ps.LayoutKind.ONCHIP):
                mix_t[i] = replace(t, layout_kind=int(ps.LayoutKind.RAW))
                flipped = True
                break
        self.assertTrue(flipped)
        neg_pkgs["illegal_mixed_slot4"] = ps.build_v6_package(replace(p_mix.plan, tensors=tuple(mix_t)))

        # 5B: Mixed-slot OpRecord flag mismatch (slot 4 ONCHIP accessed without LAYER_SPACE_IN_ONCHIP).
        stg_hdr = pp.unpack_constants_header(p_stg.constants)
        stg_ops = pp.unpack_op_records(
            p_stg.constants[stg_hdr.op_records_offset : stg_hdr.op_records_offset + stg_hdr.op_records_size],
            int(stg_hdr.record_count),
        )
        neg_pkgs["mixed_slot_oprecord_flag_mismatch"] = _rebuild_with_mutated_op_record(
            p_stg, 1, out_dtype=int(stg_ops[1].out_dtype) & ~int(LAYER_SPACE_IN_ONCHIP),
        )

        # 5C1: Unpaired slot 6 (slot 6 present when slot 4 is NOT ONCHIP).
        unpaired_t = tuple(
            replace(t, layout_kind=int(ps.LayoutKind.RAW))
            if int(t.layout_kind) == int(ps.LayoutKind.ONCHIP) else t
            for t in p_mix.plan.tensors
        )
        neg_pkgs["unpaired_slot6_without_onchip_slot4"] = ps.build_v6_package(
            replace(p_mix.plan, tensors=unpaired_t, total_onchip_bytes=0)
        )

        # 5C2: Multiple ONCHIP slots (slot 4 AND slot 6 both marked ONCHIP).
        multi_oc_t = list(p_mix.plan.tensors)
        flipped = False
        for i, t in enumerate(multi_oc_t):
            if any(int(sp.buffer_slot) == 6 for sp in t.spans):
                multi_oc_t[i] = replace(t, layout_kind=int(ps.LayoutKind.ONCHIP))
                flipped = True
                break
        self.assertTrue(flipped)
        neg_pkgs["multiple_onchip_slots"] = ps.build_v6_package(replace(p_mix.plan, tensors=tuple(multi_oc_t)))

        # 5D: Non-pure-HW / CPU-fallback step touching ONCHIP slot 4 (on explicit SPACE_ONCHIP L2.2b plan).
        cpu_steps = list(p_stg.plan.steps)
        cpu_steps[1] = replace(
            cpu_steps[1],
            kind=int(ps.StepKind.COMPUTE_CPU),
            engine_id=int(ps.EngineId.CPU),
        )
        neg_pkgs["cpu_fallback_step_touching_onchip"] = ps.build_v6_package(
            replace(p_stg.plan, steps=tuple(cpu_steps))
        )

        # 5G1: External host IO tensor marked ONCHIP (slot 0 INPUT and slot 5 OUTPUT).
        for label, target_slot in (("ext_input_tensor_onchip", 0), ("ext_output_tensor_onchip", 5)):
            t_list = list(p_ddr.plan.tensors)
            hit = False
            for i, t in enumerate(t_list):
                if any(int(sp.buffer_slot) == target_slot for sp in t.spans):
                    t_list[i] = replace(t, layout_kind=int(ps.LayoutKind.ONCHIP))
                    hit = True
                    break
            self.assertTrue(hit)
            neg_pkgs[label] = ps.build_v6_package(replace(p_ddr.plan, tensors=tuple(t_list)))

        # 5G2: External host IO tile-blocked / ONCHIP OpRecord flags + HWTileDesc tile_blocked_in on INPUT.
        ddr_hdr = pp.unpack_constants_header(p_ddr.constants)
        ddr_op0 = pp.unpack_op_records(
            p_ddr.constants[ddr_hdr.op_records_offset : ddr_hdr.op_records_offset + pp.OP_RECORD_BYTES], 1
        )[0]
        neg_pkgs["ext_input_tile_blocked_flag"] = _rebuild_with_mutated_op_record(
            p_ddr, 0, layer_flags=int(ddr_op0.layer_flags) | int(LayerFlags.TILE_BLOCKED_IN)
        )
        neg_pkgs["ext_output_tile_blocked_flag"] = _rebuild_with_mutated_op_record(
            p_ddr, 0, layer_flags=int(ddr_op0.layer_flags) | int(LayerFlags.TILE_BLOCKED_OUT)
        )
        neg_pkgs["ext_input_onchip_oprecord_bit"] = _rebuild_with_mutated_op_record(
            p_ddr, 0, out_dtype=int(ddr_op0.out_dtype) | int(LAYER_SPACE_IN_ONCHIP)
        )
        neg_pkgs["ext_output_onchip_oprecord_bit"] = _rebuild_with_mutated_op_record(
            p_ddr, 0, out_dtype=int(ddr_op0.out_dtype) | int(LAYER_SPACE_OUT_ONCHIP)
        )

        def _mut_desc0_tb_in(buf: bytearray) -> None:
            (q_word,) = struct.unpack_from("<I", buf, 32)
            q_word |= int(hwd.pack_bitfield("quant_cfg", "tile_blocked_in", 1))
            struct.pack_into("<I", buf, 32, q_word)

        neg_pkgs["ext_input_desc_tile_blocked_in"] = _mutate_v6_section(
            ddr_res.pkg_bytes, int(pg.LP_SECTION_ID_TEMPLATES), _mut_desc0_tb_in
        )

        # 5H: LayoutKind.TILED_BLOCKED (2) on tensor.
        tb_t = list(p_ddr.plan.tensors)
        tb_t[0] = replace(tb_t[0], layout_kind=int(ps.LayoutKind.TILED_BLOCKED))
        neg_pkgs["layout_kind_tiled_blocked_2"] = ps.build_v6_package(replace(p_ddr.plan, tensors=tuple(tb_t)))

        # 5I: Scatter > 1 COPY_2D descriptors on standalone staging step.
        copy_tpl = p_stg.templates[:64]
        sc_steps = list(p_stg.plan.steps)
        sc_steps[0] = replace(sc_steps[0], template_offset=0, template_size=128)
        sc_steps[1] = replace(sc_steps[1], template_offset=128)
        sc_relocs: list[ps.Reloc] = []
        for r in p_stg.plan.relocs:
            if int(r.template_byte_offset) < 64:
                sc_relocs.append(r)
                sc_relocs.append(replace(r, template_byte_offset=int(r.template_byte_offset) + 64))
            else:
                sc_relocs.append(replace(r, template_byte_offset=int(r.template_byte_offset) + 64))
        neg_pkgs["scatter_gt1_copy2d_staging"] = ps.build_v6_package(
            replace(
                p_stg.plan,
                steps=tuple(sc_steps),
                templates=copy_tpl + copy_tpl + p_stg.templates[64:],
                relocs=tuple(sc_relocs),
            )
        )

        # 5J: OP_SET_BASE targeting ONCHIP (space 7).
        def _mut_set_base_onchip(buf: bytearray) -> None:
            w15 = hwd.pack_addr_space_cfg(
                in_space=0, weight_space=0, epi_space=0, out_space=0, in2_space=0, lut_space=0,
                irq_fence=0, op_space_id=int(AddrSpaceID.ONCHIP),
                desc_opcode=int(pg.LP_HW_TILE_DESC_OP_SET_BASE),
            )
            struct.pack_into("<I", buf, 60, w15)

        neg_pkgs["op_set_base_targeting_onchip"] = _mutate_v6_section(
            staged_res.pkg_bytes, int(pg.LP_SECTION_ID_TEMPLATES), _mut_set_base_onchip
        )

        # 5K-pkg: STATE_INOUT tensor tampered to ONCHIP.
        st_emu = GoldenTileEmulator(st_res.pkg_bytes, hw_config=hw)
        st_in_tidx = int(st_emu.state_in_tensor_index)
        st_t = list(p_st.plan.tensors)
        st_t[st_in_tidx] = replace(st_t[st_in_tidx], layout_kind=int(ps.LayoutKind.ONCHIP))
        neg_pkgs["state_inout_tensor_marked_onchip"] = ps.build_v6_package(
            replace(p_st.plan, tensors=tuple(st_t))
        )

        passed = 0
        for label, blob in sorted(neg_pkgs.items()):
            with self.subTest(negative_pkg=label):
                p = _FIXTURE_DIR / f"t05_neg_{label}.pkg"
                p.write_bytes(blob)
                kv = self._run_cmd(
                    [str(self.asan_probe), "reject_pkg", "xcku5p_128k", str(p)],
                    label=f"t05_{label}",
                )
                self.assertEqual(int(kv["submitted_jobs"]), 0)
                passed += 1

        # Runtime BO/view negatives (5E host_ptr on ONCHIP, 5F ext ONCHIP BO, 5K STATE_INOUT bad BOs & alias).
        p_stg_file = _FIXTURE_DIR / "t05_valid_staged.pkg"
        p_st_file = _FIXTURE_DIR / "t05_valid_state.pkg"
        p_stg_file.write_bytes(staged_res.pkg_bytes)
        p_st_file.write_bytes(st_res.pkg_bytes)
        kv_rt = self._run_cmd(
            [str(self.asan_probe), "runtime_negatives", "xcku5p_128k",
             str(p_stg_file), str(p_st_file)],
            label="t05_runtime_negatives",
        )
        self.assertEqual(int(kv_rt["submitted_jobs"]), 0)
        rt_passed = int(kv_rt["runtime_negatives"])
        self.assertEqual(rt_passed, 8)

        total_neg = passed + rt_passed
        self.metrics["negative_matrix"] = {
            "package_load_rejections": passed,
            "runtime_binding_rejections": rt_passed,
            "passed": total_neg,
            "total": total_neg,
            "total_hw_jobs_submitted": 0,
        }

    # 6. Abort / Error / Timeout / Drain / Reset Recovery Mid-ONCHIP-Staged Execution --------------

    def test_06_abort_error_timeout_drain_reset_recovery(self) -> None:
        hw = _hw_xcku5p_128k()
        model = _build_fanout_gate_up_onnx(32, 3584, 64, seed=606)
        staged = packer.compile_onnx_to_package(model, hw_config=hw, onchip_io_staging="auto")
        emu = GoldenTileEmulator(staged.pkg_bytes, hw_config=hw)
        x_a, x_b = _make_sample_inputs(32, 3584, seed=6606)
        out_a = emu.run_multi({"X": x_a})
        out_b = emu.run_multi({"X": x_b})
        out_names = [b.name for b in emu.io_bindings if int(b.direction) == int(IO_DIR_OUTPUT)]
        self.assertFalse(np.array_equal(out_a[out_names[0]], out_b[out_names[0]]))

        p_pkg = _FIXTURE_DIR / "t06_fanout.pkg"
        p_inA = _FIXTURE_DIR / "t06_inA.bin"
        p_eA0 = _FIXTURE_DIR / "t06_eA0.bin"
        p_eA1 = _FIXTURE_DIR / "t06_eA1.bin"
        p_inB = _FIXTURE_DIR / "t06_inB.bin"
        p_eB0 = _FIXTURE_DIR / "t06_eB0.bin"
        p_eB1 = _FIXTURE_DIR / "t06_eB1.bin"
        p_pkg.write_bytes(staged.pkg_bytes)
        p_inA.write_bytes(np.ascontiguousarray(x_a).tobytes())
        p_eA0.write_bytes(np.ascontiguousarray(out_a[out_names[0]]).astype(np.int8).tobytes())
        p_eA1.write_bytes(np.ascontiguousarray(out_a[out_names[1]]).astype(np.int8).tobytes())
        p_inB.write_bytes(np.ascontiguousarray(x_b).tobytes())
        p_eB0.write_bytes(np.ascontiguousarray(out_b[out_names[0]]).astype(np.int8).tobytes())
        p_eB1.write_bytes(np.ascontiguousarray(out_b[out_names[1]]).astype(np.int8).tobytes())

        kv = self._run_cmd(
            [
                str(self.asan_probe), "fault_recovery", "xcku5p_128k",
                str(p_pkg), str(p_inA), str(p_eA0), str(p_eA1),
                str(p_inB), str(p_eB0), str(p_eB1),
            ],
            label="t06_fault_recovery",
        )
        self.assertEqual(int(kv["recovery_cases"]), 5)
        self.assertGreaterEqual(int(kv["watchdog_resets"]), 4)
        self.metrics["recovery_matrix"] = {
            "passed": int(kv["recovery_cases"]),
            "total": 5,
            "watchdog_resets_verified": int(kv["watchdog_resets"]),
            "post_fault_0ulp": True,
            "zero_leaks": True,
            "zero_deadlocks": True,
        }

    # 7. Static Guards (0 diff on layout & frozen CPU fallback) + Deterministic Metrics JSON -------

    def test_07_static_guards_and_deterministic_metrics_json(self) -> None:
        # 7A: Assert 0 diff on layout files and frozen CPU fallback files.
        frozen_layout_files, frozen_cpu_files = _resolve_frozen_guard_files()
        layout_proc = subprocess.run(
            ["git", "diff", "--", *frozen_layout_files],
            cwd=str(_REPO_ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(layout_proc.returncode, 0)
        self.assertEqual(
            layout_proc.stdout.strip(), "",
            f"Forbidden diff on driver/common/litenpu_layout*.c:\n{layout_proc.stdout}",
        )
        cpu_proc = subprocess.run(
            ["git", "diff", "--", *frozen_cpu_files],
            cwd=str(_REPO_ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(cpu_proc.returncode, 0)
        self.assertEqual(
            cpu_proc.stdout.strip(), "",
            f"Forbidden diff on frozen CPU fallback files:\n{cpu_proc.stdout}",
        )

        # 7B: Record static guards and emit deterministic JSON metrics.
        self.metrics["static_guards"] = {
            "layout_files_diff_lines": 0,
            "frozen_cpu_fallback_diff_lines": 0,
            "hardcoded_abs_paths": 0,
        }
        _METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.metrics, indent=2, sort_keys=True) + "\n"
        _METRICS_JSON.write_text(payload, encoding="utf-8")

        # 7C: Assert zero hardcoded absolute paths in metrics JSON AND in this test file.
        abs_re = re.compile(r"(?:/root/|/home/|/opt/|/Users/|[A-Za-z]:\\\\)")
        self.assertIsNone(abs_re.search(payload), f"Hardcoded absolute path in {_METRICS_JSON}")
        self_text = Path(__file__).read_text(encoding="utf-8")
        # Exclude the regex pattern line itself from self-scan.
        filtered = "\n".join(
            ln for ln in self_text.splitlines() if "abs_re = re.compile" not in ln
        )
        self.assertIsNone(abs_re.search(filtered), "Hardcoded absolute path in test file")


if __name__ == "__main__":
    unittest.main()
