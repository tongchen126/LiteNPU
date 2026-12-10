#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical v4 Step 2 unit tests: freestanding C99 driver, >4GB multi-core mock & bare-metal demos."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

from litexnn.driver import (
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORK_ROOT = Path("/tmp/opencode/litexnn/test_step2_unit")
_PREBUILT_SOC_2C = Path("/tmp/opencode/litexnn/step2_t24a_2c")

_ALLOWED_FREESTANDING_SYSTEM_HEADERS = frozenset({
    "float.h",
    "iso646.h",
    "limits.h",
    "stdalign.h",
    "stdarg.h",
    "stdatomic.h",
    "stdbool.h",
    "stddef.h",
    "stdint.h",
})

_FORBIDDEN_HEAP_IDENT_RE = re.compile(
    r"\b(?:malloc|free|calloc|realloc|aligned_alloc|posix_memalign|valloc|pvalloc|sbrk|_sbrk)\b"
)

_FORBIDDEN_NM_SYMBOLS = frozenset({
    "malloc",
    "free",
    "calloc",
    "realloc",
    "aligned_alloc",
    "posix_memalign",
    "sbrk",
    "_sbrk",
    "_malloc_r",
    "_free_r",
    "_calloc_r",
    "_realloc_r",
    "_sbrk_r",
    "printf",
    "fprintf",
    "snprintf",
    "vsnprintf",
    "fopen",
    "fclose",
    "open",
    "close",
    "read",
    "write",
    "mmap",
    "munmap",
    "ioctl",
    "pthread_create",
    "pthread_mutex_lock",
})


def _strip_c_comments_and_strings(src: str) -> str:
    """Replace C block/line comments and string/char literals with spaces."""
    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.DOTALL | re.MULTILINE,
    )
    return pattern.sub(" ", src)


def _tool_env() -> dict[str, str]:
    env = os.environ.copy()
    conda_bin = "/root/conda_envs/litexR1/bin"
    if os.path.isdir(conda_bin):
        env["PATH"] = f"{conda_bin}:{env.get('PATH', '')}"
    return env


_MOCK_HARNESS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litexnn_driver.h"
#include "litexnn_cmd_builder.h"
#include "litexnn_scheduler.h"
#include "litexnn_internal.h"
#include "litexnn_demo_suite.h"

static void harness_log(void *ctx, const char *msg)
{
    uint32_t *line_count = (uint32_t *)ctx;
    if (line_count != NULL && msg != NULL) {
        *line_count += 1u;
    }
}

int main(void)
{
    const char *uri = "mock://?cores=2&base=0x200000000&device_local=1&features=0x1f";
    litexnn_device_t *dev = NULL;
    litexnn_bo_t *probe_bo = NULL;
    litexnn_bo_t *fault_bo = NULL;
    litexnn_demo_summary_t summary;
    litexnn_sched_stats_t stats_before;
    litexnn_sched_stats_t stats_after;
    litexnn_hw_tile_desc_t descs[64] __attribute__((aligned(64)));
    litexnn_cmd_graph_t graph;
    litexnn_cmd_builder_t bld;
    litexnn_core_caps_t caps0;
    litexnn_dma_2d_params_t copy_p;
    litexnn_binding_table_t bt;
    litexnn_submit_opts_t opts;
    litexnn_fence_t fence;
    uint32_t log_lines = 0u;
    int rc;

    rc = litexnn_open_uri(uri, NULL, &dev);
    if (rc != LITEXNN_OK || dev == NULL) {
        fprintf(stderr, "FAIL: litexnn_open_uri rc=%d\n", rc);
        return 10;
    }

    if (litexnn_get_num_cores(dev) != 2u) {
        fprintf(stderr, "FAIL: expected 2 cores, got %u\n", litexnn_get_num_cores(dev));
        litexnn_close(dev);
        return 11;
    }

    /* Verify >4GB device-local allocation (`base >= 0x200000000`) requiring 64-bit OP_SET_BASE. */
    rc = litexnn_bo_alloc(dev, LITEXNN_BO_WEIGHTS, 4096u, &probe_bo);
    if (rc != LITEXNN_OK || probe_bo == NULL) {
        fprintf(stderr, "FAIL: litexnn_bo_alloc rc=%d\n", rc);
        litexnn_close(dev);
        return 12;
    }
    if (litexnn_bo_dev_addr(probe_bo) < 0x200000000ULL) {
        fprintf(stderr, "FAIL: expected >4GB dev_addr, got 0x%llx\n",
                (unsigned long long)litexnn_bo_dev_addr(probe_bo));
        litexnn_bo_free(dev, probe_bo);
        litexnn_close(dev);
        return 13;
    }
    rc = litexnn_bo_free(dev, probe_bo);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: litexnn_bo_free rc=%d\n", rc);
        litexnn_close(dev);
        return 14;
    }

    /* Execute all 4 cross-platform workloads at >4GB base across 2 parallel cores. */
    memset(&summary, 0, sizeof(summary));
    rc = litexnn_demo_run_all(dev, harness_log, &log_lines, &summary);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: litexnn_demo_run_all rc=%d failed=%u\n", rc, summary.workloads_failed);
        litexnn_close(dev);
        return 20;
    }
    if (summary.num_cores != 2u ||
        summary.workloads_hw_passed != 4u ||
        summary.workloads_failed != 0u ||
        summary.max_ulp_diff != 0u ||
        summary.checked_bytes == 0ULL ||
        log_lines == 0u) {
        fprintf(stderr,
                "FAIL: summary mismatch cores=%u passed=%u failed=%u ulp=%u bytes=%llu logs=%u\n",
                summary.num_cores, summary.workloads_hw_passed, summary.workloads_failed,
                summary.max_ulp_diff, (unsigned long long)summary.checked_bytes, log_lines);
        litexnn_close(dev);
        return 21;
    }
    if (summary.per_core_completed[0] == 0ULL || summary.per_core_completed[1] == 0ULL) {
        fprintf(stderr, "FAIL: expected 2-core load distribution, got core0=%llu core1=%llu\n",
                (unsigned long long)summary.per_core_completed[0],
                (unsigned long long)summary.per_core_completed[1]);
        litexnn_close(dev);
        return 22;
    }

    /* Fault-inject DMA watchdog timeout on Core 1 and verify isolated soft_reset recovery. */
    rc = litexnn_get_core_caps(dev, 0u, &caps0);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: litexnn_get_core_caps rc=%d\n", rc);
        litexnn_close(dev);
        return 29;
    }
    rc = litexnn_bo_alloc(dev, LITEXNN_BO_ARENA, 4096u, &fault_bo);
    if (rc != LITEXNN_OK || fault_bo == NULL) {
        fprintf(stderr, "FAIL: fault_bo alloc rc=%d\n", rc);
        litexnn_close(dev);
        return 29;
    }
    rc = litexnn_cmd_graph_init(&graph, descs, 64u, NULL, 0u);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: litexnn_cmd_graph_init rc=%d\n", rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 29;
    }
    rc = litexnn_cmd_builder_init_graph(&bld, &caps0, &graph);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: litexnn_cmd_builder_init_graph rc=%d\n", rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 29;
    }
    memset(&copy_p, 0, sizeof(copy_p));
    copy_p.submode        = LITEXNN_DMA_OP_COPY_2D;
    copy_p.src            = litexnn_ptr_bo(fault_bo, 0u);
    copy_p.dst            = litexnn_ptr_bo(fault_bo, 256u);
    copy_p.num_rows       = 4u;
    copy_p.row_bytes      = 16u;
    copy_p.src_row_stride = 16u;
    copy_p.dst_row_stride = 16u;
    rc = litexnn_emit_dma_2d(&bld, &copy_p);
    if (rc == LITEXNN_OK) {
        rc = litexnn_cmd_graph_finalize(&graph, true);
    }
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: build dma_2d graph rc=%d\n", rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 29;
    }
    litexnn_binding_init(&bt);
    litexnn_binding_set_bo(&bt, LITEXNN_SPACE_ARENA, fault_bo);

    rc = litexnn_get_sched_stats(dev, &stats_before);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: litexnn_get_sched_stats before rc=%d\n", rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 30;
    }

    rc = litexnn_mock_inject_error(dev, 1u, LITEXNN_STATUS_DMA_TIMEOUT, 0u);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: litexnn_mock_inject_error rc=%d\n", rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 31;
    }

    litexnn_submit_opts_init_default(&opts);
    opts.preferred_core = 1u;
    rc = litexnn_submit_graph(dev, &graph, &bt, &opts, &fence);
    if (rc == LITEXNN_OK) {
        rc = litexnn_wait(dev, fence, 500u);
    }
    if (rc != LITEXNN_ERR_HAL_TIMEOUT) {
        fprintf(stderr, "FAIL: expected LITEXNN_ERR_HAL_TIMEOUT (%d), got %d\n",
                LITEXNN_ERR_HAL_TIMEOUT, rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 32;
    }

    rc = litexnn_get_sched_stats(dev, &stats_after);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: litexnn_get_sched_stats after rc=%d\n", rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 33;
    }
    if (stats_after.cores[1].watchdog_resets <= stats_before.cores[1].watchdog_resets ||
        stats_after.cores[0].watchdog_resets != stats_before.cores[0].watchdog_resets) {
        fprintf(stderr, "FAIL: watchdog isolation mismatch c0=%u->%u c1=%u->%u\n",
                stats_before.cores[0].watchdog_resets, stats_after.cores[0].watchdog_resets,
                stats_before.cores[1].watchdog_resets, stats_after.cores[1].watchdog_resets);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 34;
    }

    /* Post-recovery dispatch on Core 1 + full 0-ULP re-verification. */
    rc = litexnn_submit_graph(dev, &graph, &bt, &opts, &fence);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: post-reset submit on core 1 rc=%d\n", rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 35;
    }
    rc = litexnn_wait(dev, fence, 500u);
    if (rc != LITEXNN_OK) {
        fprintf(stderr, "FAIL: post-reset wait on core 1 rc=%d\n", rc);
        litexnn_bo_free(dev, fault_bo);
        litexnn_close(dev);
        return 36;
    }
    litexnn_bo_free(dev, fault_bo);

    memset(&summary, 0, sizeof(summary));
    rc = litexnn_demo_run_all(dev, NULL, NULL, &summary);
    if (rc != LITEXNN_OK || summary.workloads_hw_passed != 4u || summary.max_ulp_diff != 0u) {
        fprintf(stderr, "FAIL: post-reset demo suite rc=%d passed=%u ulp=%u\n",
                rc, summary.workloads_hw_passed, summary.max_ulp_diff);
        litexnn_close(dev);
        return 37;
    }

    printf("PASS cores=%u passed=%u bytes=%llu c0=%llu c1=%llu resets=%u\n",
           summary.num_cores,
           summary.workloads_hw_passed,
           (unsigned long long)summary.checked_bytes,
           (unsigned long long)summary.per_core_completed[0],
           (unsigned long long)summary.per_core_completed[1],
           stats_after.cores[1].watchdog_resets);

    litexnn_close(dev);
    return 0;
}
"""


class TestV4Step2DriverBaremetal(unittest.TestCase):
    """Fast (< 15s) canonical Step 2 verification for freestanding C99 driver & bare-metal demos."""

    @classmethod
    def setUpClass(cls) -> None:
        if _WORK_ROOT.exists():
            shutil.rmtree(_WORK_ROOT)
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)

    def test_freestanding_headers_and_zero_malloc_rv32_audit(self) -> None:
        inc_dir = Path(get_driver_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())

        scan_files = sorted(inc_dir.glob("*.h")) + sorted(com_dir.glob("*.h")) + sorted(com_dir.glob("*.c"))
        self.assertGreaterEqual(len(scan_files), 10)

        sys_inc_re = re.compile(r"^\s*#\s*include\s*<([^>]+)>", re.MULTILINE)
        loc_inc_re = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)

        for path in scan_files:
            raw = path.read_text(encoding="utf-8")
            stripped = _strip_c_comments_and_strings(raw)

            for hdr in sys_inc_re.findall(stripped):
                self.assertIn(
                    hdr.strip(),
                    _ALLOWED_FREESTANDING_SYSTEM_HEADERS,
                    f"Non-freestanding system header <{hdr}> found in {path}",
                )

            for loc in loc_inc_re.findall(stripped):
                self.assertTrue(
                    loc.startswith("litexnn_"),
                    f"Unexpected local #include \"{loc}\" in {path}",
                )

            heap_hits = _FORBIDDEN_HEAP_IDENT_RE.findall(stripped)
            self.assertEqual(
                heap_hits,
                [],
                f"Forbidden heap allocator symbol(s) {heap_hits} found in {path}",
            )

        rv_gcc = shutil.which("riscv64-unknown-elf-gcc")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        self.assertIsNotNone(rv_gcc, "riscv64-unknown-elf-gcc must be installed")
        self.assertIsNotNone(rv_nm, "riscv64-unknown-elf-nm must be installed")

        obj_dir = _WORK_ROOT / "rv32_audit_objs"
        obj_dir.mkdir(parents=True, exist_ok=True)

        c_sources = sorted(com_dir.glob("*.c")) + [bak_dir / "backend_baremetal.c"]

        def _compile_rv32(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
            obj = obj_dir / f"{src.stem}.o"
            cmd = [
                rv_gcc,
                "-std=c99",
                "-ffreestanding",
                "-march=rv32im",
                "-mabi=ilp32",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{com_dir}",
                "-c",
                str(src),
                "-o",
                str(obj),
            ]
            return obj, subprocess.run(cmd, capture_output=True, text=True, check=False)

        obj_files: list[Path] = []
        with ThreadPoolExecutor(max_workers=len(c_sources)) as pool:
            for src, (obj, proc) in zip(c_sources, pool.map(_compile_rv32, c_sources)):
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"RV32 freestanding compile failed for {src.name}:\n{proc.stderr}",
                )
                obj_files.append(obj)

        nm_proc = subprocess.run(
            [rv_nm, "-u", *[str(o) for o in obj_files]],
            capture_output=True,
            text=True,
            check=True,
        )
        undef_syms: set[str] = set()
        for line in nm_proc.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == "U":
                undef_syms.add(parts[1])

        bad_syms = sorted(undef_syms & _FORBIDDEN_NM_SYMBOLS)
        self.assertEqual(
            bad_syms,
            [],
            f"Forbidden heap/libc/64-bit-div undefined symbols in RV32 freestanding objects: {bad_syms}",
        )

    def test_mock_multicore_4gb_and_demo_suite_0ulp(self) -> None:
        host_gcc = shutil.which("gcc")
        self.assertIsNotNone(host_gcc, "Host gcc must be installed")

        inc_dir = Path(get_driver_include_dir())
        com_dir = Path(get_driver_common_dir())
        bak_dir = Path(get_driver_backends_dir())
        suite_dir = _REPO_ROOT / "demo" / "app_common"

        mock_dir = _WORK_ROOT / "mock_harness"
        mock_dir.mkdir(parents=True, exist_ok=True)
        harness_c = mock_dir / "harness_main.c"
        harness_bin = mock_dir / "harness_main"
        harness_c.write_text(_MOCK_HARNESS_C, encoding="utf-8")

        sources = (
            [harness_c]
            + sorted(com_dir.glob("*.c"))
            + [
                bak_dir / "mock_tile_exec.c",
                bak_dir / "backend_mock.c",
                suite_dir / "litexnn_demo_suite.c",
            ]
        )

        def _compile_host(src: Path) -> tuple[Path, subprocess.CompletedProcess[str]]:
            obj = mock_dir / f"{src.stem}.o"
            cmd = [
                host_gcc,
                "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                f"-I{inc_dir}",
                f"-I{com_dir}",
                f"-I{bak_dir}",
                f"-I{suite_dir}",
                "-c",
                str(src),
                "-o",
                str(obj),
            ]
            return obj, subprocess.run(cmd, capture_output=True, text=True, check=False)

        host_objs: list[Path] = []
        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            for src, (obj, proc) in zip(sources, pool.map(_compile_host, sources)):
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Host mock harness compile failed for {src.name}:\n{proc.stderr}",
                )
                host_objs.append(obj)

        comp = subprocess.run(
            [host_gcc, "-pthread", *[str(o) for o in host_objs], "-o", str(harness_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"Host mock harness link failed:\n{comp.stderr}")

        run = subprocess.run([str(harness_bin)], capture_output=True, text=True, timeout=15, check=False)
        self.assertEqual(
            run.returncode,
            0,
            f"Mock 2-core >4GB + fault-recovery harness failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS cores=2 passed=4", run.stdout)

    def test_baremetal_demo_build_and_cpuless_wishbone_doorbell(self) -> None:
        env = _tool_env()

        # 1) Run Mode 3b CPU-less Wishbone Master doorbell --sim (< 600 cycles, 0-ULP)
        # and bare-metal 2-core demo bundle build concurrently.
        doorbell_py = _REPO_ROOT / "demo" / "baremetal" / "hw_wishbone_doorbell_demo.py"
        if (_PREBUILT_SOC_2C / "software" / "include" / "generated" / "variables.mak").is_file():
            soc_dir = _PREBUILT_SOC_2C
        else:
            soc_dir = _WORK_ROOT / "soc_2c"
            target_py = _REPO_ROOT / "targets" / "xc7k70t_litexnn_baremetal.py"
            elab_proc = subprocess.run(
                [
                    sys.executable,
                    str(target_py),
                    "--build",
                    "--no-compile-gateware",
                    "--num-cores",
                    "2",
                    "--features",
                    "CORE_BASE",
                    "--output-dir",
                    str(soc_dir),
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                elab_proc.returncode,
                0,
                f"Fast 2-core bare-metal SoC elaboration failed:\n{elab_proc.stdout}\n{elab_proc.stderr}",
            )

        bundle_dir = _WORK_ROOT / "bm_bundle"
        build_sh = _REPO_ROOT / "demo" / "baremetal" / "build.sh"
        bm_env = dict(env)
        bm_env.setdefault("MAKEFLAGS", f"-j{os.cpu_count() or 4}")

        with ThreadPoolExecutor(max_workers=2) as pool:
            sim_fut = pool.submit(
                subprocess.run,
                [sys.executable, str(doorbell_py), "--sim", "--max-cycles", "600"],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            bm_fut = pool.submit(
                subprocess.run,
                [
                    "bash",
                    str(build_sh),
                    "--reuse-soc-dir",
                    str(soc_dir),
                    "--output-dir",
                    str(bundle_dir),
                ],
                cwd=str(_REPO_ROOT),
                env=bm_env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            sim_proc = sim_fut.result()
            bm_proc = bm_fut.result()

        self.assertEqual(
            sim_proc.returncode,
            0,
            f"hw_wishbone_doorbell_demo.py --sim failed:\nSTDOUT:\n{sim_proc.stdout}\nSTDERR:\n{sim_proc.stderr}",
        )
        cyc_match = re.search(r"cycles=(\d+)|(\d+)\s*cycles", sim_proc.stdout, re.IGNORECASE)
        self.assertIsNotNone(cyc_match, f"Missing cycle count in output:\n{sim_proc.stdout}")
        sim_cycles = int(cyc_match.group(1) or cyc_match.group(2))
        self.assertLess(sim_cycles, 600)
        self.assertIn("0-ULP", sim_proc.stdout)

        self.assertEqual(
            bm_proc.returncode,
            0,
            f"demo/baremetal/build.sh failed:\nSTDOUT:\n{bm_proc.stdout}\nSTDERR:\n{bm_proc.stderr}",
        )

        demo_bin = bundle_dir / "demo_baremetal.bin"
        demo_elf = bundle_dir / "demo_baremetal.elf"
        boot_json = bundle_dir / "boot.json"

        self.assertTrue(demo_bin.is_file() and demo_bin.stat().st_size > 0, "demo_baremetal.bin missing/empty")
        self.assertTrue(demo_elf.is_file() and demo_elf.stat().st_size > 0, "demo_baremetal.elf missing/empty")
        self.assertTrue(boot_json.is_file() and boot_json.stat().st_size > 0, "boot.json missing/empty")

        boot_map = json.loads(boot_json.read_text(encoding="utf-8"))
        self.assertIsInstance(boot_map, dict)
        self.assertGreaterEqual(len(boot_map), 1)

        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        self.assertIsNotNone(rv_nm)
        elf_nm = subprocess.run([rv_nm, str(demo_elf)], capture_output=True, text=True, check=True)
        elf_syms = {
            line.strip().split()[-1]
            for line in elf_nm.stdout.splitlines()
            if line.strip()
        }
        forbidden_elf_heap = {"malloc", "free", "calloc", "realloc", "sbrk", "_sbrk", "_malloc_r", "_sbrk_r"}
        leaked_heap = sorted(elf_syms & forbidden_elf_heap)
        self.assertEqual(
            leaked_heap,
            [],
            f"demo_baremetal.elf must contain 0 malloc/sbrk symbols, found: {leaked_heap}",
        )


if __name__ == "__main__":
    unittest.main()
