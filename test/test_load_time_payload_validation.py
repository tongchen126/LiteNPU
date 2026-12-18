#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P2.S3 load-time payload validation through the production mock model loader.

Builds the production driver with the opt-in mock backend, compiles a small
host probe around ``litenpu_model_load_buffer()``, and feeds every malformed
LCP2 CONSTANTS / OpRecord / ComputePayload / GemmParams / V6IoRecord negative
package from :mod:`test.test_validator_diag_parity` through the full model-load
path twice.  Each package must be rejected deterministically with the exact
validator/loader error code, return a NULL model, and never crash or read out
of bounds.
"""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest

from litenpu.common import get_build_dir, get_tool_env
from litenpu.driver import get_driver_include_dir
from test.test_validator_diag_parity import _build_corpus, payload_negative_codes

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_DIR = Path(get_build_dir(
    "refactor", "swstack2", "P2", "S3", "test_model_load",
))
_PROBE_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "litenpu.h"

static uint8_t *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    long  sz;
    uint8_t *buf;

    *len_out = 0u;
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0L || fseek(fp, 0L, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0L && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)sz;
    return buf;
}

int main(int argc, char **argv)
{
    litenpu_device_t *dev = NULL;
    litenpu_model_cfg_t mcfg;
    char line[1024];
    int failures = 0;
    FILE *manifest;

    if (argc != 2) {
        return 2;
    }
    manifest = fopen(argv[1], "r");
    if (manifest == NULL) {
        return 2;
    }
    if (litenpu_open_uri("mock://?cores=1&features=0xf&onchip_kb=0",
                         NULL, &dev) != LITENPU_OK || dev == NULL) {
        fclose(manifest);
        return 3;
    }
    litenpu_model_cfg_init_default(&mcfg);
    mcfg.copy_pkg_blob = false;
    while (fgets(line, sizeof(line), manifest) != NULL) {
        char name[128];
        char path[640];
        int expect_rc;
        uint8_t *blob;
        size_t blob_len = 0u;
        int pass;

        if (sscanf(line, "%127s %639s %d", name, path, &expect_rc) != 3) {
            continue;
        }
        blob = read_file(path, &blob_len);
        if (blob == NULL) {
            printf("ERROR %s read\n", name);
            failures += 1;
            continue;
        }
        for (pass = 0; pass < 2; ++pass) {
            litenpu_model_t *model = NULL;
            int rc = litenpu_model_load_buffer(dev, blob, blob_len, &mcfg,
                                               &model);
            if (rc != expect_rc ||
                (expect_rc == LITENPU_OK) != (model != NULL)) {
                printf("FAIL %s pass=%d rc=%d expect=%d model=%p\n",
                       name, pass, rc, expect_rc, (void *)model);
                failures += 1;
            }
            if (model != NULL) {
                litenpu_model_destroy(model);
            }
        }
        if (expect_rc != LITENPU_OK) {
            printf("REJECT %s rc=%d\n", name, expect_rc);
        } else {
            printf("ACCEPT %s\n", name);
        }
        free(blob);
    }
    fclose(manifest);
    litenpu_close(dev);
    printf("failures=%d\n", failures);
    return (failures == 0) ? 0 : 1;
}
"""


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        argv = shlex.split(cc)
        if shutil.which(argv[0]) is None:
            raise AssertionError(f"configured CC {cc!r} not found (no silent skip)")
        return cc
    gcc = shutil.which("gcc")
    if not gcc:
        raise AssertionError("host gcc is required (no silent skip)")
    return gcc


class TestLoadTimePayloadValidation(unittest.TestCase):
    probe: Path
    cases: dict[str, bytes]

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        env = get_tool_env(include_vivado=False)
        cc = _find_cc()
        drv_dir = _WORK_DIR / "driver_mock"
        proc = subprocess.run(
            [
                "make", "-C", str(_REPO_ROOT / "driver"), "all",
                f"CC={cc}",
                f"OUT_DIR={drv_dir}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"-j{os.cpu_count() or 4}",
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"mock driver build failed:\n{proc.stdout}\n{proc.stderr}"
            )
        lib = drv_dir / "liblitenpu.a"
        probe_src = _WORK_DIR / "load_time_payload_probe.c"
        probe_bin = _WORK_DIR / "load_time_payload_probe"
        probe_src.write_text(_PROBE_C, encoding="utf-8")
        comp = subprocess.run(
            [
                cc, "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                f"-I{get_driver_include_dir()}",
                str(probe_src), str(lib),
                "-pthread", "-lm", "-o", str(probe_bin),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if comp.returncode != 0:
            raise AssertionError(
                f"probe compile failed:\n{comp.stdout}\n{comp.stderr}"
            )
        cls.probe = probe_bin
        cases, _info = _build_corpus()
        cls.cases = {name: pkg for name, pkg, *_rest in cases}

    def test_01_model_load_rejects_all_payload_negatives_deterministically(self) -> None:
        manifest_lines: list[str] = []
        case_dir = _WORK_DIR / "pkgs"
        case_dir.mkdir(parents=True, exist_ok=True)
        # Positive control: the unmodified compiled package must load cleanly.
        r1_pkg = self.cases["valid_ctx"]
        r1_path = case_dir / "valid_ctx.bin"
        r1_path.write_bytes(r1_pkg)
        manifest_lines.append(f"valid_ctx {r1_path} 0\n")
        for name, code in payload_negative_codes().items():
            pkg = self.cases[name]
            path = case_dir / f"{name}.bin"
            path.write_bytes(pkg)
            manifest_lines.append(f"{name} {path} {int(code)}\n")
        manifest = _WORK_DIR / "manifest.txt"
        manifest.write_text("".join(manifest_lines), encoding="utf-8")
        proc = subprocess.run(
            [str(self.probe), str(manifest)],
            cwd=str(_REPO_ROOT),
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"probe failed rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}",
        )
        self.assertIn("ACCEPT valid_ctx", proc.stdout)
        self.assertIn("failures=0", proc.stdout)
        for name in payload_negative_codes():
            self.assertIn(f"REJECT {name} rc=", proc.stdout)


if __name__ == "__main__":
    unittest.main()
