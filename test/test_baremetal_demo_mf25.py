#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""MF-25 bare-metal demo main bridge fixes: 64B stride/BO sizing, POST gate, multi-IO ranges, CRC."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from litenpu.common import get_build_dir, get_tool_env

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MAIN_C = _REPO_ROOT / "demo" / "baremetal" / "main.c"
_BUILD_SH = _REPO_ROOT / "demo" / "baremetal" / "build.sh"

_STUB_CSR_H = r"""#ifndef STUB_CSR_H
#define STUB_CSR_H
#include <stdint.h>
#ifndef STUB_NO_BRIDGE
#define CSR_NPU_BRIDGE_BASE 0x82000000u
#define CSR_NPU_BRIDGE_EV_PENDING_ADDR 0x82000014u
#define CSR_NPU_BRIDGE_EV_ENABLE_ADDR 0x82000018u
#define CSR_NPU_BRIDGE_DOORBELL_SEQ_ADDR 0x8200000Cu
static inline uint32_t npu_bridge_ev_pending_read(void) { return 0u; }
static inline void npu_bridge_ev_pending_write(uint32_t v) { (void)v; }
static inline void npu_bridge_ev_enable_write(uint32_t v) { (void)v; }
static inline uint32_t npu_bridge_batch_size_read(void) { return 0u; }
static inline void npu_bridge_batch_size_write(uint32_t v) { (void)v; }
static inline void npu_bridge_svc_ctrl_write(uint32_t v) { (void)v; }
static inline void npu_bridge_done_seq_write(uint32_t v) { (void)v; }
static inline uint32_t npu_bridge_doorbell_seq_read(void) { return 0u; }
static inline void npu_bridge_doorbell_seq_write(uint32_t v) { (void)v; }
static inline void npu_bridge_in_buf_addr_write(uint32_t v) { (void)v; }
static inline void npu_bridge_out_buf_addr_write(uint32_t v) { (void)v; }
static inline void npu_bridge_doorbell_wb_addr_write(uint32_t v) { (void)v; }
static inline void npu_bridge_sample_in_bytes_write(uint32_t v) { (void)v; }
static inline void npu_bridge_sample_out_bytes_write(uint32_t v) { (void)v; }
static inline uint32_t npu_bridge_period_cycles_read(void) { return 0u; }
static inline uint32_t npu_bridge_batches_completed_read(void) { return 0u; }
static inline uint32_t npu_bridge_last_result_checksum_read(void) { return 0u; }
static inline uint32_t npu_bridge_last_batch_lat_cycles_read(void) { return 0u; }
#ifdef STUB_PINGPONG
#define CSR_NPU_BRIDGE_IN_BUF_ADDR1_ADDR 0x8200003Cu
#define CSR_NPU_BRIDGE_OUT_BUF_ADDR1_ADDR 0x82000040u
#define CSR_NPU_BRIDGE_FEEDER_STATE_ADDR 0x82000028u
static inline void npu_bridge_in_buf_addr1_write(uint32_t v) { (void)v; }
static inline void npu_bridge_out_buf_addr1_write(uint32_t v) { (void)v; }
static inline uint32_t npu_bridge_feeder_state_read(void) { return 0u; }
#endif
#endif
#endif
"""

_STUB_MEM_H = r"""#ifndef STUB_MEM_H
#define STUB_MEM_H
#define MAIN_RAM_BASE 0x40000000u
#define MAIN_RAM_SIZE 0x10000000u
#endif
"""

_STUB_SOC_H = r"""#ifndef STUB_SOC_H
#define STUB_SOC_H
#define CONFIG_CLOCK_FREQUENCY 100000000u
#endif
"""

_STUB_DEFAULT_PKG_H = r"""#ifndef GENERATED_DEFAULT_PKG_H
#define GENERATED_DEFAULT_PKG_H
#include <stdint.h>
#define DEMO_DEFAULT_MODEL_NAME "stub_model"
#define DEMO_DEFAULT_PKG_BYTES 64u
#define DEMO_DEFAULT_GOLDEN_IN_BYTES 4u
#define DEMO_DEFAULT_GOLDEN_OUT_BYTES 4u
#define DEMO_DEFAULT_NUM_INPUTS 1u
#define DEMO_DEFAULT_NUM_OUTPUTS 1u
static const uint32_t g_demo_model_num_inputs = 1u;
static const uint32_t g_demo_model_num_outputs = 1u;
static const uint32_t g_demo_model_in_offsets[] = {0u};
static const uint32_t g_demo_model_in_sizes[] = {4u};
static const uint32_t g_demo_model_out_offsets[] = {0u};
static const uint32_t g_demo_model_out_sizes[] = {4u};
static const uint8_t g_default_model_pkg[64] = {0u};
static const uint8_t g_default_golden_in[4] = {0u};
static const uint8_t g_default_golden_out[4] = {0u};
#endif
"""

_PROBE_TAIL = r"""
#undef main
#include <stdio.h>
#include <string.h>

char _ebss[64];

static int g_fail = 0;

static void expect_bool(const char *tag, int got, int exp)
{
    printf("%s=%d\n", tag, got);
    if (got != exp) {
        printf("FAIL %s got=%d exp=%d\n", tag, got, exp);
        g_fail += 1;
    }
}

static void expect_u32(const char *tag, uint32_t got, uint32_t exp)
{
    printf("%s=%u\n", tag, got);
    if (got != exp) {
        printf("FAIL %s got=%u exp=%u\n", tag, got, exp);
        g_fail += 1;
    }
}

int main(void)
{
    demo_bridge_batch_plan_t p;
    uint32_t off[16];
    uint32_t sz[16];
    uint8_t buf[3u * 64u];
    uint8_t buf2[3u * 64u];
    uint32_t f;
    uint32_t j;
    uint32_t up;

    printf("DEMO_ENABLE_POST=%u\n", (unsigned)DEMO_ENABLE_POST);

    /* 64B-aligned stride / BO sizing / total output words. */
    expect_bool("plan_928x4_ok", demo_bridge_batch_plan_compute(4u, 928u, 928u, &p), 1);
    expect_u32("plan_928x4_in_stride", p.in_frame_stride, 960u);
    expect_u32("plan_928x4_out_stride", p.out_frame_stride, 960u);
    expect_u32("plan_928x4_in_total", p.in_total_bytes, 3840u);
    expect_u32("plan_928x4_out_total", p.out_total_bytes, 3840u);
    expect_u32("plan_928x4_in_bo", p.in_bo_bytes, 3840u);
    expect_u32("plan_928x4_out_bo", p.out_bo_bytes, 3840u);
    expect_u32("plan_928x4_out_words", p.total_out_words, 960u);

    expect_bool("plan_28_168_ok", demo_bridge_batch_plan_compute(4u, 28u, 168u, &p), 1);
    expect_u32("plan_28_in_stride", p.in_frame_stride, 64u);
    expect_u32("plan_168_out_stride", p.out_frame_stride, 192u);
    expect_u32("plan_168_out_total", p.out_total_bytes, 768u);
    expect_u32("plan_168_out_words", p.total_out_words, 192u);

    expect_bool("plan_1x1_ok", demo_bridge_batch_plan_compute(1u, 1u, 1u, &p), 1);
    expect_u32("plan_1x1_in_bo", p.in_bo_bytes, 64u);
    expect_u32("plan_1x1_out_bo", p.out_bo_bytes, 64u);
    expect_u32("plan_1x1_out_words", p.total_out_words, 16u);

    expect_bool("plan_64_exact_ok", demo_bridge_batch_plan_compute(2u, 64u, 128u, &p), 1);
    expect_u32("plan_64_in_stride", p.in_frame_stride, 64u);
    expect_u32("plan_128_out_stride", p.out_frame_stride, 128u);

    /* Negative / overflow checks. */
    expect_bool("plan_zero_batch", demo_bridge_batch_plan_compute(0u, 64u, 64u, &p), 0);
    expect_bool("plan_batch_gt_u16", demo_bridge_batch_plan_compute(0x10000u, 64u, 64u, &p), 0);
    expect_bool("plan_zero_in", demo_bridge_batch_plan_compute(1u, 0u, 64u, &p), 0);
    expect_bool("plan_zero_out", demo_bridge_batch_plan_compute(1u, 64u, 0u, &p), 0);
    expect_bool("plan_null_out", demo_bridge_batch_plan_compute(1u, 64u, 64u, NULL), 0);
    expect_bool("plan_sample_24b_overflow",
                demo_bridge_batch_plan_compute(1u, 0xFFFFFFu, 64u, &p), 0);
    expect_bool("plan_product_u32_overflow",
                demo_bridge_batch_plan_compute(300u, 0xFFFFC0u, 64u, &p), 0);
    expect_bool("plan_out_product_u32_overflow",
                demo_bridge_batch_plan_compute(300u, 64u, 0xFFFFC0u, &p), 0);

    /* Multi-IO metadata range bounds / overlap validation. */
    memset(off, 0, sizeof(off));
    memset(sz, 0, sizeof(sz));
    off[0] = 0u;   sz[0] = 16u;
    off[1] = 16u;  sz[1] = 32u;
    expect_bool("io_valid_2in", demo_io_ranges_valid(2u, off, sz, 48u), 1);
    off[0] = 0u;   sz[0] = 64u;
    off[1] = 64u;  sz[1] = 16u;
    expect_bool("io_valid_2out", demo_io_ranges_valid(2u, off, sz, 80u), 1);
    off[1] = 40u;  sz[1] = 16u;
    expect_bool("io_oob_tail", demo_io_ranges_valid(2u, off, sz, 48u), 0);
    off[1] = 49u;  sz[1] = 1u;
    expect_bool("io_oob_offset", demo_io_ranges_valid(2u, off, sz, 48u), 0);
    off[0] = 0u;   sz[0] = 16u;
    off[1] = 8u;   sz[1] = 16u;
    expect_bool("io_overlap", demo_io_ranges_valid(2u, off, sz, 32u), 0);
    off[0] = 0xFFFFFFF0u; sz[0] = 32u;
    off[1] = 0u;          sz[1] = 0u;
    expect_bool("io_u32_overflow_bounds",
                demo_io_ranges_valid(2u, off, sz, 0xFFFFFFFFu), 0);
    off[0] = 0u; sz[0] = 16u; off[1] = 16u; sz[1] = 16u;
    expect_bool("io_count_over_max",
                demo_io_ranges_valid(17u, off, sz, 32u), 0);
    expect_bool("io_null_offsets", demo_io_ranges_valid(1u, NULL, sz, 32u), 0);
    expect_bool("io_zero_count", demo_io_ranges_valid(0u, NULL, NULL, 0u), 1);

    /* CRC protocol: padded stride output frames (logical 10B payload + zero padding). */
    memset(buf, 0, sizeof(buf));
    for (f = 0u; f < 3u; ++f) {
        for (j = 0u; j < 10u; ++j) {
            buf[f * 64u + j] = (uint8_t)(f * 37u + j * 11u + 1u);
        }
    }
    memcpy(buf2, buf, sizeof(buf));
    buf2[63] = 0x5Au; /* non-zero frame-0 padding must change the stride checksum */
    expect_u32("crc_words", (3u * 64u + 3u) >> 2, 48u);
    up = demo_compute_wb_checksum(buf, 48u);
    printf("crc_padded=%08x\n", up);
    printf("crc_nonzero_pad=%08x\n", demo_compute_wb_checksum(buf2, 48u));
    expect_bool("crc_padding_sensitive",
                demo_compute_wb_checksum(buf, 48u) != demo_compute_wb_checksum(buf2, 48u), 1);

    printf("PROBE_RESULT=%s\n", (g_fail == 0) ? "PASS" : "FAIL");
    return (g_fail == 0) ? 0 : 1;
}
"""


def _rtl_batch_checksum(words: list[int]) -> int:
    h = 0x811C9DC5
    for w in words:
        rot = ((h << 5) | (h >> 27)) & 0xFFFFFFFF
        h = ((rot ^ (w & 0xFFFFFFFF)) + 0x9E3779B9) & 0xFFFFFFFF
    return h


def _write_stub_headers(root: Path) -> None:
    (root / "generated").mkdir(parents=True, exist_ok=True)
    (root / "libbase").mkdir(parents=True, exist_ok=True)
    (root / "generated" / "csr.h").write_text(_STUB_CSR_H, encoding="utf-8")
    (root / "generated" / "mem.h").write_text(_STUB_MEM_H, encoding="utf-8")
    (root / "generated" / "soc.h").write_text(_STUB_SOC_H, encoding="utf-8")
    (root / "generated_default_pkg.h").write_text(_STUB_DEFAULT_PKG_H, encoding="utf-8")
    (root / "irq.h").write_text("#ifndef STUB_IRQ_H\n#define STUB_IRQ_H\n#endif\n", encoding="utf-8")
    (root / "libbase" / "uart.h").write_text(
        "#ifndef STUB_UART_H\n#define STUB_UART_H\n#endif\n", encoding="utf-8"
    )


def _include_flags(stub_dir: Path) -> list[str]:
    return [
        "-I", str(stub_dir),
        "-I", str(_REPO_ROOT),
        "-I", str(_REPO_ROOT / "driver" / "include"),
        "-I", str(_REPO_ROOT / "driver" / "include" / "internal"),
        "-I", str(_REPO_ROOT / "driver" / "common"),
        "-I", str(_REPO_ROOT / "demo" / "app_common"),
    ]


class TestBaremetalDemoMf25(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._env = get_tool_env(include_vivado=False)
        cls._cc = shutil.which("gcc", path=cls._env.get("PATH")) or shutil.which(
            "cc", path=cls._env.get("PATH")
        )
        if cls._cc is None:
            raise AssertionError("Host C compiler (gcc/cc) is required for MF-25 tests")
        base = get_build_dir("refactor", "P7", "W5d", "test_baremetal_demo_mf25")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=str(base), prefix="run_")
        cls._work = Path(cls._tmp.name)
        cls._stub_dir = cls._work / "stubs"
        _write_stub_headers(cls._stub_dir)
        cls._main_text = _MAIN_C.read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def _compile_probe(self, name: str, extra_defs: list[str] | None = None) -> subprocess.CompletedProcess:
        probe_c = self._work / f"{name}.c"
        probe_bin = self._work / name
        probe_c.write_text(
            '#define main demo_firmware_main\n#include "demo/baremetal/main.c"\n'
            + _PROBE_TAIL,
            encoding="utf-8",
        )
        cmd = [
            self._cc,
            "-std=gnu99",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffunction-sections",
            "-fdata-sections",
            "-DLITENPU_PROFILE_BAREMETAL=1",
            *(_include_flags(self._stub_dir)),
            *(extra_defs or []),
            str(probe_c),
            "-Wl,--gc-sections",
            "-o",
            str(probe_bin),
        ]
        return subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def _run_probe(self, name: str, extra_defs: list[str] | None = None) -> subprocess.CompletedProcess:
        comp = self._compile_probe(name, extra_defs)
        self.assertEqual(
            comp.returncode,
            0,
            f"Host probe compile failed ({name}):\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        run = subprocess.run(
            [str(self._work / name)],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return run

    def test_01_post_gate_default_and_configurable_override(self) -> None:
        default_run = self._run_probe("probe_post_default")
        self.assertEqual(
            default_run.returncode,
            0,
            f"Probe failed (default):\nSTDOUT:\n{default_run.stdout}\nSTDERR:\n{default_run.stderr}",
        )
        self.assertIn("DEMO_ENABLE_POST=1", default_run.stdout)
        self.assertIn("PROBE_RESULT=PASS", default_run.stdout)

        skip_run = self._run_probe("probe_post_skip", ["-DDEMO_ENABLE_POST=0"])
        self.assertEqual(
            skip_run.returncode,
            0,
            f"Probe failed (DEMO_ENABLE_POST=0):\nSTDOUT:\n{skip_run.stdout}\nSTDERR:\n{skip_run.stderr}",
        )
        self.assertIn("DEMO_ENABLE_POST=0", skip_run.stdout)
        self.assertIn("PROBE_RESULT=PASS", skip_run.stdout)

        text = self._main_text
        self.assertRegex(text, r"#ifndef DEMO_ENABLE_POST\s*\n#define DEMO_ENABLE_POST 1u")
        m = re.search(
            r"#if DEMO_ENABLE_POST(?P<on>.*?)#else(?P<off>.*?)#endif",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "Main must guard Phase 1 POST with `#if DEMO_ENABLE_POST`/`#else`")
        assert m is not None
        self.assertIn("litenpu_demo_run_all", m.group("on"))
        self.assertNotIn("litenpu_demo_run_all", m.group("off"))
        self.assertIn("Phase 1 POST skipped", m.group("off"))
        self.assertIn("MODEL-SELFTEST", text)
        self.assertIn("[WB-BRIDGE] ready", text)

        build_text = _BUILD_SH.read_text(encoding="utf-8")
        self.assertIn("--without-post", build_text)
        self.assertIn("ENABLE_POST=0", build_text)
        self.assertIn("-DDEMO_ENABLE_POST=0", build_text)
        syntax = subprocess.run(
            ["bash", "-n", str(_BUILD_SH)],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, f"bash -n build.sh failed:\n{syntax.stderr}")

    def test_02_stride_alignment_bo_sizing_and_wiring(self) -> None:
        run = self._run_probe("probe_plan")
        self.assertEqual(
            run.returncode,
            0,
            f"Probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PROBE_RESULT=PASS", run.stdout)

        text = self._main_text
        self.assertIn("demo_bridge_batch_plan_compute(batch_size, sample_in_bytes", text)
        self.assertRegex(text, r"npu_bridge_sample_in_bytes_write\(\s*in_frame_stride\s*\)\s*;")
        self.assertRegex(text, r"npu_bridge_sample_out_bytes_write\(\s*out_frame_stride\s*\)\s*;")

        batch_calls = re.findall(
            r"litenpu_runner_run_batch_bo\((.*?)\);", text, re.DOTALL
        )
        self.assertEqual(len(batch_calls), 2, "Expected zero-copy and staged batch call sites")
        for call in batch_calls:
            self.assertIn("in_frame_stride", call)
            self.assertIn("out_frame_stride", call)
            self.assertNotIn("sample_in_bytes", call)
            self.assertNotIn("sample_out_bytes", call)

        self.assertRegex(
            text,
            r"npu_bridge_sample_in_bytes_write\(\s*in_frame_stride\s*\)\s*;\s*"
            r"npu_bridge_sample_out_bytes_write\(\s*out_frame_stride\s*\)\s*;",
        )

    def test_03_multi_io_ranges_validation_and_bridge_scope(self) -> None:
        run = self._run_probe("probe_ranges")
        self.assertEqual(
            run.returncode,
            0,
            f"Probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("io_valid_2in=1", run.stdout)
        self.assertIn("io_valid_2out=1", run.stdout)
        self.assertIn("io_oob_tail=0", run.stdout)
        self.assertIn("io_oob_offset=0", run.stdout)
        self.assertIn("io_overlap=0", run.stdout)
        self.assertIn("io_u32_overflow_bounds=0", run.stdout)
        self.assertIn("io_count_over_max=0", run.stdout)
        self.assertIn("io_null_offsets=0", run.stdout)
        self.assertIn("PROBE_RESULT=PASS", run.stdout)

        text = self._main_text
        self.assertGreaterEqual(
            len(re.findall(r"demo_io_ranges_valid\(", text)),
            4,
            "Main must validate computed and default-model multi-IO ranges",
        )
        self.assertRegex(
            text,
            r"if \(model_io_meta_ok &&\s*n_in == 1u && n_out == 1u",
        )
        self.assertIn("multi-IO uses self-test path", text)
        self.assertIn("meta_ok=", text)

    def test_04_crc_padded_stride_protocol_parity(self) -> None:
        run = self._run_probe("probe_crc")
        self.assertEqual(
            run.returncode,
            0,
            f"Probe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PROBE_RESULT=PASS", run.stdout)
        m = re.search(r"crc_padded=([0-9a-f]{8})", run.stdout)
        self.assertIsNotNone(m, run.stdout)
        assert m is not None
        got = int(m.group(1), 16)

        buf = bytearray(3 * 64)
        for f in range(3):
            for j in range(10):
                buf[f * 64 + j] = (f * 37 + j * 11 + 1) & 0xFF
        words = [
            int.from_bytes(buf[o:o + 4], "little") for o in range(0, len(buf), 4)
        ]
        self.assertEqual(len(words), 48)
        self.assertEqual(got, _rtl_batch_checksum(words))
        self.assertIn("crc_padding_sensitive=1", run.stdout)

        text = self._main_text
        self.assertIn("demo_compute_wb_checksum(out_base, total_out_words)", text)
        self.assertIn("total_out_words  = (out_total + 3u) >> 2;", text)

    def test_05_zero_copy_l2_policy_and_range_sync(self) -> None:
        text = self._main_text
        self.assertNotRegex(
            text,
            r"#\s*if\s+defined\(CONFIG_L2_SIZE\).*?zero_copy_coherent\s*=\s*false",
        )
        m = re.search(
            r"zero_copy_coherent\s*=\s*litenpu_runner_is_pure_hw_single_seg\(runner\)(.*?);",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "Missing zero_copy_coherent eligibility expression")
        assert m is not None
        expr = m.group(1)
        self.assertIn("litenpu_io_requires_prepack(&in_info)", expr)
        self.assertIn("in_frame_stride & 63u", expr)
        self.assertIn("out_frame_stride & 63u", expr)

        self.assertNotRegex(text, r"\blitenpu_bo_sync\s*\(")
        sync_ranges = re.findall(r"litenpu_bo_sync_range\s*\(", text)
        self.assertGreaterEqual(len(sync_ranges), 8)
        self.assertIn("LITENPU_SYNC_FROM_DEV", text)
        self.assertIn("LITENPU_SYNC_TO_DEV", text)

        # L2-enabled build must compile cleanly with stubbed generated headers.
        obj = self._work / "main_l2.o"
        comp = subprocess.run(
            [
                self._cc,
                "-std=gnu99",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                "-DCONFIG_L2_SIZE=65536",
                *(_include_flags(self._stub_dir)),
                "-c",
                str(_MAIN_C),
                "-o",
                str(obj),
            ],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"L2 main.c compile failed:\n{comp.stderr}")

        # No-bridge SoC configuration (`--without-wb-feeder`) must also compile warning-free.
        obj_nb = self._work / "main_nobridge.o"
        comp_nb = subprocess.run(
            [
                self._cc,
                "-std=gnu99",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                "-DSTUB_NO_BRIDGE=1",
                *(_include_flags(self._stub_dir)),
                "-c",
                str(_MAIN_C),
                "-o",
                str(obj_nb),
            ],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            comp_nb.returncode, 0, f"No-bridge main.c compile failed:\n{comp_nb.stderr}"
        )

        # L2 + ping-pong (Slot 0/1) bridge configuration compile check.
        obj_pp = self._work / "main_l2_pingpong.o"
        comp_pp = subprocess.run(
            [
                self._cc,
                "-std=gnu99",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DLITENPU_PROFILE_BAREMETAL=1",
                "-DCONFIG_L2_SIZE=65536",
                "-DSTUB_PINGPONG=1",
                *(_include_flags(self._stub_dir)),
                "-c",
                str(_MAIN_C),
                "-o",
                str(obj_pp),
            ],
            cwd=str(_REPO_ROOT),
            env=self._env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            comp_pp.returncode, 0,
            f"L2+pingpong main.c compile failed:\n{comp_pp.stderr}",
        )

    def test_06_freestanding_and_rv32_compile(self) -> None:
        text = self._main_text
        for header in ("stdlib.h", "stdio.h", "unistd.h", "pthread.h", "fcntl.h"):
            self.assertNotIn(f"#include <{header}>", text)
        self.assertNotRegex(
            text,
            r"\b(?:malloc|calloc|realloc|free|printf|fprintf|sprintf|snprintf)\s*\(",
        )
        self.assertNotIn("LXSL", text)

        rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=self._env.get("PATH"))
        if rv_gcc is None:
            self.skipTest("riscv64-unknown-elf-gcc unavailable for RV32 compile check")
        for tag, extra in (("default", []), ("nopost", ["-DDEMO_ENABLE_POST=0"])):
            obj = self._work / f"main_rv32_{tag}.o"
            comp = subprocess.run(
                [
                    rv_gcc,
                    "-march=rv32im",
                    "-mabi=ilp32",
                    "-ffreestanding",
                    "-fno-builtin",
                    "-std=gnu99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DLITENPU_PROFILE_BAREMETAL=1",
                    *(_include_flags(self._stub_dir)),
                    *extra,
                    "-c",
                    str(_MAIN_C),
                    "-o",
                    str(obj),
                ],
                cwd=str(_REPO_ROOT),
                env=self._env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"RV32 main.c compile failed ({tag}):\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
