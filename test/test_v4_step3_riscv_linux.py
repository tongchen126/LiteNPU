#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3 verification: RISC-V Linux DTS, model bundle, ASAN/UBSAN C apps, and build.sh smoke tests.

Phase 5 runs the host ``mock://`` applications end-to-end with 0-ULP verification against the
generated LNSM golden samples, while retaining clean-reject checks for incompatible packages.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402

_RISCV_LINUX_DIR = _REPO_ROOT / "deploy" / "riscv_linux"
_SOFTWARE_DIR    = _REPO_ROOT / "software"
_DRIVER_DIR      = _REPO_ROOT / "driver"


def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which(default_bin)


_TOOL_ENV       = get_tool_env(include_vivado=False)
_HAS_LITEX_DTS  = importlib.util.find_spec("litex.tools.litex_json2dts_linux") is not None
_HAS_DTC        = shutil.which("dtc", path=_TOOL_ENV.get("PATH")) is not None


def _load_gen_dts():
    spec = importlib.util.spec_from_file_location("gen_dts_mod", _RISCV_LINUX_DIR / "gen_dts.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_prepare_model_bundle():
    spec = importlib.util.spec_from_file_location(
        "prepare_model_bundle_mod", _RISCV_LINUX_DIR / "prepare_model_bundle.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_prepare_post_packages():
    spec = importlib.util.spec_from_file_location(
        "prepare_post_packages_mod", _RISCV_LINUX_DIR / "prepare_post_packages.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_base_dts() -> str:
    return """
/dts-v1/;

/ {
\tcompatible = "litex,xc7k70t_hyvision_pcie_opt01", "litex,soc";
\t#address-cells = <1>;
\t#size-cells    = <1>;

\tchosen {
\t\tbootargs = "console=liteuart earlycon=liteuart,0xf0001000";
\t};

\tmemory: memory@40000000 {
\t\tdevice_type = "memory";
\t\treg = <0x40000000 0x10000000>;
\t};

\treserved-memory {
\t\t#address-cells = <1>;
\t\t#size-cells    = <1>;
\t\tranges;

\t\topensbi@40f00000 {
\t\t\treg = <0x40f00000 0x80000>;
\t\t};
\t};

\tsoc {
\t\t#address-cells = <1>;
\t\t#size-cells    = <1>;
\t\tcompatible = "simple-bus";
\t\tinterrupt-parent = <&intc0>;
\t\tranges;

\t\tintc0: interrupt-controller@f0c00000 {
\t\t\tcompatible = "sifive,fu540-c000-plic", "sifive,plic-1.0.0";
\t\t\treg = <0xf0c00000 0x400000>;
\t\t\t#address-cells = <0>;
\t\t\t#interrupt-cells = <1>;
\t\t\tinterrupt-controller;
\t\t};

\t\tliteuart0: serial@f0001000 {
\t\t\tcompatible = "litex,liteuart";
\t\t\treg = <0xf0001000 0x100>;
\t\t\tinterrupts = <1>;
\t\t};
\t};
};
"""


def _sample_soc_dict(num_cores: int = 1) -> dict:
    csr_bases = {
        "ctrl": 0xF0000000,
        "uart": 0xF0001000,
        "timer0": 0xF0001800,
        "litenpu": 0xF0003000,
    }
    constants = {
        "config_platform_name": "xc7k70t_hyvision_pcie_opt01",
        "config_clock_frequency": 100000000,
        "config_cpu_count": 1,
        "config_cpu_isa": "rv32i2p0_ma",
        "config_cpu_mmu": "sv32",
        "config_cpu_dcache_size": 4096,
        "config_cpu_dcache_ways": 1,
        "config_cpu_dcache_block_size": 64,
        "config_cpu_icache_size": 4096,
        "config_cpu_icache_ways": 1,
        "config_cpu_icache_block_size": 64,
        "config_cpu_dtlb_size": 4,
        "config_cpu_dtlb_ways": 4,
        "config_cpu_itlb_size": 4,
        "config_cpu_itlb_ways": 4,
        "config_cpu_family": "riscv",
        "config_cpu_name": "vexriscv",
        "config_cpu_human_name": "VexRiscv SMP-LINUX",
        "config_csr_data_width": 32,
        "config_csr_ordering_little": None,
        "uart_interrupt": 1,
        "timer0_interrupt": 2,
        "litenpu_interrupt": 2,
        "litenpu_dma_phys_offset_lo": 0x40000000,
        "litenpu_dma_phys_offset_hi": 0,
    }
    if num_cores >= 2:
        csr_bases["litenpu1"] = 0xF0003800
        constants["litenpu1_interrupt"] = 3
    return {
        "memories": {
            "opensbi": {"base": 0x40F00000, "size": 0x80000, "type": "cached+linker"},
            "plic": {"base": 0xF0C00000, "size": 0x400000, "type": "io"},
            "clint": {"base": 0xF0010000, "size": 0x10000, "type": "io"},
            "main_ram": {"base": 0x40000000, "size": 0x10000000, "type": "cached"},
        },
        "csr_bases": csr_bases,
        "constants": constants,
    }


def _write_target_csr(path: Path, features_mask: int) -> None:
    path.write_text(
        "constant,litenpu_tile_m,16,,\n"
        "constant,litenpu_tile_n,16,,\n"
        "constant,litenpu_tile_k,16,,\n"
        "constant,litenpu_simd_k,8,,\n"
        "constant,litenpu_lanes_n,8,,\n"
        "constant,litenpu_dma_bus_width,128,,\n"
        f"constant,litenpu_feature_mask,{features_mask},,\n"
        "constant,litenpu_onchip_arena_bytes,65536,,\n",
        encoding="utf-8",
    )


def _build_v6_gemm_pkg_and_samples(out_dir: Path, num_samples: int = 4) -> tuple[Path, Path]:
    """Build a valid v6 compiler package + `"LNSM"` samples via `prepare_model_bundle`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csr = out_dir / "csr.csv"
    _write_target_csr(csr, 0x01)  # CORE_BASE MLP bundle
    prep = _load_prepare_model_bundle()
    info = prep.prepare_model_bundle(csr, out_dir, num_samples=num_samples)
    assert info["num_layers"] >= 1
    pkg_path = out_dir / "model.pkg.bin"
    samples_path = out_dir / "samples.bin"
    assert pkg_path.is_file() and samples_path.is_file()
    return pkg_path, samples_path

def _sanitizer_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    if extra:
        env.update(extra)
    return env


_LNSM_MAGIC       = 0x4D534E4C
_LNSM_VERSION     = 1
_LNSM_HEADER_SIZE = 16 * 4
_LNSM_DESC_SIZE   = 16


def _lnsm_io_bytes(samples_path: Path) -> tuple[int, int, int, int, int]:
    """Return ``(num_samples, num_inputs, num_outputs, input_bytes, output_bytes)`` per sample."""
    raw = samples_path.read_bytes()
    if len(raw) < _LNSM_HEADER_SIZE:
        raise AssertionError(f"truncated LNSM header: {samples_path}")
    magic, version, num_samples, num_inputs, num_outputs = struct.unpack_from("<5I", raw, 0)
    if magic != _LNSM_MAGIC or version != _LNSM_VERSION:
        raise AssertionError(
            f"invalid LNSM header in {samples_path}: magic=0x{magic:08X} version={version}"
        )
    desc_end = _LNSM_HEADER_SIZE + (num_inputs + num_outputs) * _LNSM_DESC_SIZE
    if len(raw) < desc_end:
        raise AssertionError(f"truncated LNSM descriptors in {samples_path}")
    in_bytes = 0
    out_bytes = 0
    for idx in range(num_inputs + num_outputs):
        byte_size, _dtype, _zp, _reserved = struct.unpack_from(
            "<IIiI", raw, _LNSM_HEADER_SIZE + idx * _LNSM_DESC_SIZE
        )
        if idx < num_inputs:
            in_bytes += int(byte_size)
        else:
            out_bytes += int(byte_size)
    return int(num_samples), int(num_inputs), int(num_outputs), in_bytes, out_bytes


class TestStep3RISCVLinux(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("verify_step3_riscv_linux")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir   = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_01_gen_dts_1core_and_2core(self) -> None:
        gen_dts = _load_gen_dts()
        base_dts = _sample_base_dts()

        # 1) Default npu mode (1-core): single `npu` node with `litex,npu`, NO `generic-uio`
        dts_npu_1c = gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(1),
            dma_pool_mb=64,
            baudrate=115200,
            initrd_start=0x41000000,
            initrd_size=0x00400000,
        )
        self.assertIn("npu: npu@f0003000", dts_npu_1c)
        self.assertIn('compatible = "litex,npu";', dts_npu_1c)
        self.assertNotIn("generic-uio", dts_npu_1c)
        self.assertNotIn("litenpu0:", dts_npu_1c)
        self.assertIn("reg = <0xf0003000 0x00000800>;", dts_npu_1c)
        self.assertIn("interrupt-parent = <&intc0>;", dts_npu_1c)
        self.assertIn("interrupts = <2>;", dts_npu_1c)
        self.assertIn("memory-region = <&litenpu_dma>;", dts_npu_1c)
        self.assertIn("litex,dma-phys-offset = <0x0 0x40000000>;", dts_npu_1c)
        self.assertIn("dma-ranges = <0x00000000 0x40000000 0x10000000>;", dts_npu_1c)
        self.assertIn("litenpu_dma: buffer@4c000000", dts_npu_1c)
        self.assertIn('compatible = "litex,litenpu-dma";', dts_npu_1c)
        self.assertIn("no-map;", dts_npu_1c)
        self.assertIn("linux,initrd-start = <0x41000000>;", dts_npu_1c)
        self.assertIn("linux,initrd-end = <0x41400000>;", dts_npu_1c)
        self.assertIn("console=liteuart", dts_npu_1c)
        self.assertNotIn("uio_pdrv_genirq.of_id=generic-uio", dts_npu_1c)

        # 2) Default npu mode (2-core): single `npu` node with combined `reg` & `interrupts`
        dts_npu_2c = gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(2),
            dma_pool_mb=64,
            baudrate=115200,
            initrd_start=0x41000000,
            initrd_size=0x00400000,
        )
        self.assertIn("npu: npu@f0003000", dts_npu_2c)
        self.assertNotIn("litenpu0:", dts_npu_2c)
        self.assertNotIn("litenpu1:", dts_npu_2c)
        self.assertNotIn("generic-uio", dts_npu_2c)
        self.assertIn("reg = <0xf0003000 0x00000800 0xf0003800 0x00000800>;", dts_npu_2c)
        self.assertIn("interrupts = <2 3>;", dts_npu_2c)
        self.assertIn("memory-region = <&litenpu_dma>;", dts_npu_2c)
        self.assertIn("litex,dma-phys-offset = <0x0 0x40000000>;", dts_npu_2c)

        # Legacy `npu_driver="uio"` mode was removed; only the `npu` kernel binding mode remains.
        with self.assertRaises(ValueError):
            gen_dts.patch_dts(
                base_dts,
                _sample_soc_dict(1),
                dma_pool_mb=64,
                baudrate=115200,
                npu_driver="uio",
            )

        # Overlap guard: initrd colliding with reserved-memory DMA pool must raise ValueError
        with self.assertRaises(ValueError):
            gen_dts.patch_dts(
                base_dts,
                _sample_soc_dict(1),
                dma_pool_mb=64,
                initrd_start=0x4B800000,
                initrd_size=0x01000000,
            )

        # Full soc.json -> DTB -> decompile check (requires litex & dtc; no silent skip)
        self.assertTrue(_HAS_LITEX_DTS, "litex.tools.litex_json2dts_linux is required")
        self.assertTrue(_HAS_DTC, "dtc is required")
        out_dir = self._work_root / "dts_compile"
        out_dir.mkdir(parents=True, exist_ok=True)
        soc_json = out_dir / "soc_2c.json"
        soc_json.write_text(json.dumps(_sample_soc_dict(2), indent=2), encoding="utf-8")

        # Compile & decompile default `npu` mode (2-core)
        dts_npu_out = out_dir / "rv32_2c_npu.dts"
        dtb_npu_out = out_dir / "rv32_2c_npu.dtb"
        dtc_bin = shutil.which("dtc", path=get_tool_env(include_vivado=False).get("PATH")) or "dtc"
        gen_dts.generate_litenpu_dts(
            soc_json_path=soc_json,
            out_dts_path=dts_npu_out,
            out_dtb_path=dtb_npu_out,
            dma_pool_mb=64,
            baudrate=115200,
            initrd_start=0x41000000,
            initrd_size=0x00400000,
            npu_driver="npu",
        )
        self.assertTrue(dtb_npu_out.is_file() and dtb_npu_out.stat().st_size > 0)
        decompiled_npu = subprocess.run(
            [dtc_bin, "-I", "dtb", "-O", "dts", str(dtb_npu_out)],
            env=get_tool_env(include_vivado=False),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertIn("litex,npu", decompiled_npu)
        self.assertNotIn("generic-uio", decompiled_npu)
        self.assertIn("dma-ranges", decompiled_npu)
        self.assertIn("npu@f0003000", decompiled_npu)
        self.assertIn("memory-region", decompiled_npu)
        self.assertIn("litex,dma-phys-offset", decompiled_npu)

    def test_02_prepare_model_bundle_default_and_custom_onnx(self) -> None:
        from litenpu.common import load_hw_config_from_dir
        from litenpu.compiler.emulator import GoldenTileEmulator

        prep = _load_prepare_model_bundle()
        work = self._work_root / "model_bundles"
        work.mkdir(parents=True, exist_ok=True)

        def _write_csr(path: Path, features_mask: int) -> None:
            path.write_text(
                "constant,litenpu_tile_m,16,,\n"
                "constant,litenpu_tile_n,16,,\n"
                "constant,litenpu_tile_k,16,,\n"
                "constant,litenpu_simd_k,8,,\n"
                "constant,litenpu_lanes_n,8,,\n"
                "constant,litenpu_dma_bus_width,128,,\n"
                f"constant,litenpu_feature_mask,{features_mask},,\n"
                "constant,litenpu_onchip_arena_bytes,65536,,\n",
                encoding="utf-8",
            )

        # 1) Default CNN bundle
        cnn_dir = work / "cnn"
        cnn_dir.mkdir(parents=True, exist_ok=True)
        _write_csr(cnn_dir / "csr.csv", 0x07)  # CORE_BASE | POINTWISE | SPATIAL2D
        info_cnn = prep.prepare_model_bundle(cnn_dir / "csr.csv", cnn_dir, num_samples=4)
        self.assertEqual(info_cnn["model_name"], "litenpu_demo_cnn_int8")
        self.assertEqual(info_cnn["num_samples"], 4)
        self.assertTrue((cnn_dir / "model.pkg.bin").is_file())
        self.assertTrue((cnn_dir / "samples.bin").is_file())
        self.assertTrue((cnn_dir / "model_info.json").is_file())

        # Verify samples.bin header & magic
        raw_samples = (cnn_dir / "samples.bin").read_bytes()
        magic, ver, n_samp, n_in, n_out = struct.unpack("<5I", raw_samples[:20])
        self.assertEqual(magic, prep.LNSM_MAGIC)
        self.assertEqual(ver, 1)
        self.assertEqual(n_samp, 4)
        self.assertEqual(n_in, 1)
        self.assertEqual(n_out, 1)

        # 2) Default CORE_BASE MLP bundle + custom ONNX round-trip
        mlp_dir = work / "mlp"
        mlp_dir.mkdir(parents=True, exist_ok=True)
        _write_csr(mlp_dir / "csr.csv", 0x01)  # CORE_BASE
        info_mlp = prep.prepare_model_bundle(mlp_dir / "csr.csv", mlp_dir, num_samples=3)
        self.assertEqual(info_mlp["model_name"], "litenpu_demo_mlp_int8")
        self.assertEqual(info_mlp["num_samples"], 3)

        custom_dir = work / "custom"
        info_custom = prep.prepare_model_bundle(
            mlp_dir / "csr.csv",
            custom_dir,
            onnx_or_pkg=mlp_dir / "model.onnx",
            num_samples=2,
        )
        self.assertEqual(info_custom["num_samples"], 2)
        hw_cfg = load_hw_config_from_dir(mlp_dir / "csr.csv")
        hw_cfg_cnn = load_hw_config_from_dir(cnn_dir / "csr.csv")
        from litenpu.compiler import parse_package
        for bundle_dir, bcfg in ((cnn_dir, hw_cfg_cnn), (mlp_dir, hw_cfg), (custom_dir, hw_cfg)):
            raw_pkg = (bundle_dir / "model.pkg.bin").read_bytes()
            parsed = parse_package(raw_pkg, hw_config=bcfg)
            self.assertEqual(parsed.header.abi_version, 6)
            self.assertEqual(parsed.constants[:4], b"LCP2")
        emu = GoldenTileEmulator((custom_dir / "model.pkg.bin").read_bytes(), hw_config=hw_cfg)
        self.assertGreaterEqual(len(emu.layers), 1)
        self.assertEqual(emu.header.abi_version, 6)

    def test_03_host_asan_ubsan_demo_post_diag_and_riscv_linux_mock(self) -> None:
        cc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(cc, "CC / gcc is required for host ASAN+UBSAN verification")
        tool_env = get_tool_env(include_vivado=False)

        sw_dir = self._work_root / "asan_sw"
        sw_dir.mkdir(parents=True, exist_ok=True)

        san_cflags = "-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined"
        san_ldflags = "-fsanitize=address,undefined"

        subprocess.run(
            [
                "make",
                "-C",
                str(_DRIVER_DIR),
                f"OUT_DIR={sw_dir}",
                f"CC={cc}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                f"EXTRA_CFLAGS={san_cflags}",
                f"EXTRA_LDFLAGS={san_ldflags}",
                "clean",
                "all",
            ],
            env=tool_env,
            check=True,
            capture_output=True,
            text=True,
        )

        # Build litenpu_post from software/post_linux/post_linux_main.c using ONLY -I driver/include + -llitenpu
        post_bin = sw_dir / "litenpu_post"
        subprocess.run(
            [
                cc,
                "-std=c11",
                "-D_DEFAULT_SOURCE",
                "-D_POSIX_C_SOURCE=200809L",
                "-D_FILE_OFFSET_BITS=64",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_DRIVER_DIR / 'include'}",
                str(_SOFTWARE_DIR / "post_linux" / "post_linux_main.c"),
                f"-L{sw_dir}",
                "-Wl,-rpath,$ORIGIN",
                "-llitenpu",
                "-pthread",
                "-lm",
                "-o",
                str(post_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # Audit liblitenpu.so exported symbols: ONLY public APIs, zero leaked low-level symbols
        nm_bin = shutil.which("nm")
        self.assertIsNotNone(nm_bin, "nm is required to audit liblitenpu.so dynamic symbols")
        nm_proc = subprocess.run(
            [nm_bin, "-D", "--defined-only", str(sw_dir / "liblitenpu.so")],
            capture_output=True,
            text=True,
            check=True,
        )
        map_text = (_DRIVER_DIR / "liblitenpu.map").read_text(encoding="utf-8")
        allowed_public_syms = {
            m.group(1)
            for m in re.finditer(r"\b(litenpu_[A-Za-z0-9_]+)\s*;", map_text)
        }
        self.assertGreaterEqual(len(allowed_public_syms), 30)
        forbidden_prefixes = (
            "litenpu_reg_",
            "litenpu_sched_",
            "litenpu_runner_",
            "litenpu_cmd_",
            "litenpu_backend_",
            "litenpu_mock_",
            "litenpu_bo_dev_addr",
            "litenpu_get_core_caps",
            "litenpu_get_sched_stats",
            "litenpu_device_reset",
            "litenpu_core_reset",
            "litenpu_open_with_backend",
            "litenpu_register_backend",
        )
        exported_syms: set[str] = set()
        for line in nm_proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] in ("T", "D", "R", "B"):
                sym = parts[2].split("@@", 1)[0]
                for pref in forbidden_prefixes:
                    self.assertFalse(
                        sym.startswith(pref),
                        f"Leaked internal symbol '{sym}' in liblitenpu.so",
                    )
                if sym.startswith("litenpu_"):
                    self.assertIn(
                        sym,
                        allowed_public_syms,
                        f"Unexpected exported symbol '{sym}' in liblitenpu.so",
                    )
                    exported_syms.add(sym)
        self.assertTrue(
            allowed_public_syms.issubset(exported_syms),
            f"Missing public symbols in liblitenpu.so: {allowed_public_syms - exported_syms}",
        )

        # Assert litenpu_diag and litenpu_post are dynamically linked against liblitenpu.so
        readelf_bin = shutil.which("readelf")
        if readelf_bin is not None:
            for bin_check in (sw_dir / "litenpu_diag", post_bin):
                rd_proc = subprocess.run(
                    [readelf_bin, "-d", str(bin_check)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("liblitenpu.so", rd_proc.stdout, f"{bin_check.name} must link liblitenpu.so")
        else:
            ldd_proc = subprocess.run(
                ["ldd", str(sw_dir / "litenpu_diag")],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("liblitenpu.so", ldd_proc.stdout)

        # Build litenpu_demo, litenpu_post, and litenpu_monitor dynamically against liblitenpu.so
        subprocess.run(
            [
                "make",
                "-C",
                str(_RISCV_LINUX_DIR),
                f"CC={cc}",
                f"DRIVER_DIR={sw_dir}",
                f"OUT_DIR={sw_dir}",
                f"EXTRA_CFLAGS={san_cflags}",
                f"EXTRA_LDFLAGS={san_ldflags}",
                "clean",
                "all",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        env = _sanitizer_env()

        # Generate v6 POST packages + LNSM samples via prepare_post_packages.py.
        post_dir = self._work_root / "asan_post_pkgs"
        post_dir.mkdir(parents=True, exist_ok=True)
        post_csr = post_dir / "csr.csv"
        _write_target_csr(post_csr, 0x0F)
        prep_post = _load_prepare_post_packages()
        post_entries = prep_post.prepare_post_packages(post_dir, csr_csv=post_csr, num_samples=3)
        self.assertGreaterEqual(len(post_entries), 5)
        self.assertTrue((post_dir / "manifest.txt").is_file())

        # Phase 5 executes the v6 POST workloads on the mock backend: every functional workload
        # must pass 0-ULP against its LNSM golden samples, with exact checked-byte accounting.
        func_entries = [ent for ent in post_entries if ent["role"] in ("func", "both")]
        self.assertGreaterEqual(len(func_entries), 5)
        expected_post_checked = 0
        per_workload_checked: dict[str, int] = {}
        for ent in func_entries:
            meta = _lnsm_io_bytes(post_dir / ent["samples_file"])
            num_samples, _num_in, _num_out, _in_bytes, out_bytes = meta
            self.assertEqual(num_samples, 3, f"{ent['name']} sample count mismatch")
            checked = num_samples * out_bytes
            per_workload_checked[ent["name"]] = checked
            expected_post_checked += checked

        for uri, expected_cores in (("mock://", 1), ("mock://?cores=2", 2)):
            proc = subprocess.run(
                [str(post_bin), "--uri", uri, "--post-dir", str(post_dir), "--perf", "off"],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            combined = proc.stdout + "\n" + proc.stderr
            self.assertEqual(
                proc.returncode,
                0,
                f"litenpu_post uri={uri} failed (rc={proc.returncode}):\n{combined}",
            )
            self.assertIn(f"[POST] device mock uri={uri} cores={expected_cores}", combined)
            for name, expected_checked in per_workload_checked.items():
                match = re.search(
                    rf"\[POST-FUNC\] {re.escape(name)}: PASS \(samples=3 layers=\d+ "
                    rf"hw_layers=\d+ cpu_fb=\d+ max_ulp=0 checked=(\d+)B\)",
                    combined,
                )
                self.assertIsNotNone(
                    match,
                    f"litenpu_post uri={uri} missing 0-ULP PASS line for {name}:\n{combined}",
                )
                assert match is not None
                self.assertEqual(
                    int(match.group(1)),
                    expected_checked,
                    f"litenpu_post uri={uri} checked bytes mismatch for {name}",
                )
            self.assertIn(
                f"[POST] summary passed={len(func_entries)} skipped=0 failed=0 "
                f"checked_bytes={expected_post_checked} max_ulp=0 RESULT: PASS (0-ULP)",
                combined,
            )
            self.assertIn("[POST] PASS (0-ULP)", combined)
            self.assertNotIn("Phase 5", combined)
            self.assertNotIn("AddressSanitizer", combined)
            self.assertNotIn("UndefinedBehaviorSanitizer", combined)

        # Run litenpu_diag on 2-core mock:// (driver-level, no model execution)
        diag_proc = subprocess.run(
            [str(sw_dir / "litenpu_diag"), "--uri", "mock://?cores=2", "--memtest-kb", "16"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(diag_proc.returncode, 0, f"litenpu_diag failed:\n{diag_proc.stdout}\n{diag_proc.stderr}")
        self.assertIn("cores=2", diag_proc.stdout)
        self.assertIn("[MEMTEST] PASS:", diag_proc.stdout)

        # Run litenpu_demo on a v6 model bundle (--zero-copy, --user-buf, --batch, --async).
        pkg_path, samples_path = _build_v6_gemm_pkg_and_samples(
            self._work_root / "v6_demo_bundle", num_samples=4
        )
        demo_bin = sw_dir / "litenpu_demo"
        gemm_num_samples, _g_in, _g_out, _g_in_bytes, gemm_out_bytes = _lnsm_io_bytes(samples_path)
        batch_n = 4
        iters_n = 4

        def _assert_demo_pass(
            proc: subprocess.CompletedProcess[str],
            label: str,
            expected_samples: int,
            expected_checked_bytes: int,
        ) -> None:
            combined = proc.stdout + "\n" + proc.stderr
            self.assertEqual(
                proc.returncode,
                0,
                f"{label} failed (rc={proc.returncode}):\n{combined}",
            )
            self.assertIn("[RISCV-LINUX-DEMO] Model", combined, f"{label} missing Model line")
            summary = re.search(
                r"\[RISCV-LINUX-DEMO\] SUMMARY[^\n]*\bsamples=(\d+)\s+checked_bytes=(\d+)\s+"
                r"max_ulp=(\d+)\b[^\n]*\bRESULT: ([^\n]+)",
                combined,
            )
            self.assertIsNotNone(summary, f"{label} missing SUMMARY line:\n{combined}")
            assert summary is not None
            self.assertEqual(int(summary.group(1)), expected_samples, f"{label} sample count mismatch")
            self.assertEqual(
                int(summary.group(2)),
                expected_checked_bytes,
                f"{label} checked-byte count mismatch",
            )
            self.assertEqual(int(summary.group(3)), 0, f"{label} max_ulp must be 0")
            self.assertEqual(summary.group(4).strip(), "PASS (0-ULP)", f"{label} result mismatch")
            hw_match = re.search(r"\[NPU-PERF\][^\n]*\bhw_cyc=(\d+)", combined)
            self.assertIsNotNone(hw_match, f"{label} missing hw_cyc telemetry:\n{combined}")
            assert hw_match is not None
            self.assertGreater(int(hw_match.group(1)), 0, f"{label} must execute on mock HW path")
            self.assertIn("RESULT=PASS (0-ULP)", combined)
            self.assertNotIn("Phase 5", combined)
            self.assertNotIn("AddressSanitizer", combined)
            self.assertNotIn("UndefinedBehaviorSanitizer", combined)

        for extra_args, expected_samples in (
            (["--uri", "mock://", "--zero-copy"], gemm_num_samples),
            (["--uri", "mock://", "--user-buf"], gemm_num_samples),
            (["--uri", "mock://?cores=2", "--no-irq"], gemm_num_samples),
            (
                [
                    "--uri",
                    "mock://?cores=2",
                    "--batch",
                    str(batch_n),
                    "--iters",
                    str(iters_n),
                    "--warmup",
                    "1",
                ],
                batch_n * iters_n,
            ),
            (["--uri", "mock://", "--async"], gemm_num_samples),
        ):
            dproc = subprocess.run(
                [
                    str(demo_bin),
                    *extra_args,
                    "--pkg",
                    str(pkg_path),
                    "--samples",
                    str(samples_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            _assert_demo_pass(
                dproc,
                f"litenpu_demo {' '.join(extra_args)}",
                expected_samples,
                expected_samples * gemm_out_bytes,
            )

        # --cpu-only forces LITENPU_FALLBACK_FORCE_CPU: 0-ULP result with zero hardware jobs/cycles.
        cpu_proc = subprocess.run(
            [
                str(demo_bin),
                "--uri",
                "mock://",
                "--cpu-only",
                "--verify-only",
                "--pkg",
                str(pkg_path),
                "--samples",
                str(samples_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        cpu_combined = cpu_proc.stdout + "\n" + cpu_proc.stderr
        self.assertEqual(
            cpu_proc.returncode,
            0,
            f"litenpu_demo --cpu-only failed (rc={cpu_proc.returncode}):\n{cpu_combined}",
        )
        self.assertIn("cpu_only=on", cpu_combined)
        self.assertIn("RESULT: PASS (0-ULP)", cpu_combined)
        self.assertIn("VERDICT=CPU_FALLBACK", cpu_combined)
        cpu_hw = re.search(r"\[NPU-PERF\][^\n]*\bhw_cyc=(\d+)", cpu_combined)
        self.assertIsNotNone(cpu_hw, f"--cpu-only missing hw_cyc telemetry:\n{cpu_combined}")
        assert cpu_hw is not None
        self.assertEqual(int(cpu_hw.group(1)), 0, "--cpu-only must execute zero hardware cycles")

        conflict_proc = subprocess.run(
            [str(demo_bin), "--strict-hw", "--cpu-only", "--uri", "mock://"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertNotEqual(conflict_proc.returncode, 0)
        self.assertIn("mutually exclusive", conflict_proc.stderr)

        # Also run litenpu_demo against a prepare_model_bundle CNN v6 package.
        prep = _load_prepare_model_bundle()
        cnn_dir = self._work_root / "asan_cnn_bundle"
        cnn_dir.mkdir(parents=True, exist_ok=True)
        _write_target_csr(cnn_dir / "csr.csv", 0x07)
        prep.prepare_model_bundle(cnn_dir / "csr.csv", cnn_dir, num_samples=2)
        from litenpu.compiler import parse_package
        from litenpu.compiler import plan_schema as ps
        parsed_cnn = parse_package(
            (cnn_dir / "model.pkg.bin").read_bytes(),
            hw_config=__import__("litenpu.common", fromlist=["load_hw_config_from_dir"]).load_hw_config_from_dir(
                cnn_dir / "csr.csv"
            ),
        )
        self.assertEqual(parsed_cnn.header.abi_version, 6)
        cnn_num_samples, _c_in, _c_out, _c_in_bytes, cnn_out_bytes = _lnsm_io_bytes(
            cnn_dir / "samples.bin"
        )
        cproc = subprocess.run(
            [
                str(demo_bin),
                "--uri",
                "mock://?cores=2",
                "--pkg",
                str(cnn_dir / "model.pkg.bin"),
                "--samples",
                str(cnn_dir / "samples.bin"),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        _assert_demo_pass(
            cproc,
            "CNN litenpu_demo",
            cnn_num_samples,
            cnn_num_samples * cnn_out_bytes,
        )

        # Negative validation: an incompatible ABI package must be rejected cleanly (non-zero,
        # deterministic error, no sanitizer report), never treated as Phase 5 deferral.
        bad_pkg = self._work_root / "v6_demo_bundle" / "bad_abi_v5.pkg.bin"
        raw_pkg = bytearray(pkg_path.read_bytes())
        struct.pack_into("<I", raw_pkg, int(ps.LP_PKG_V6_HEADER_OFFSET_ABI_VERSION), 5)
        bad_pkg.write_bytes(bytes(raw_pkg))
        reject_proc = subprocess.run(
            [
                str(demo_bin),
                "--uri",
                "mock://",
                "--pkg",
                str(bad_pkg),
                "--samples",
                str(samples_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        reject_out = reject_proc.stdout + "\n" + reject_proc.stderr
        self.assertNotEqual(reject_proc.returncode, 0, "bad ABI package unexpectedly succeeded")
        self.assertIn("litenpu_model_load_file", reject_out)
        self.assertIn("Incompatible ABI version", reject_out)
        self.assertNotIn("Phase 5", reject_out)
        self.assertNotIn("AddressSanitizer", reject_out)
        self.assertNotIn("UndefinedBehaviorSanitizer", reject_out)

    def test_05_build_sh_help_skip_linux_smoke_and_no_hardcoded_paths(self) -> None:
        build_sh = _RISCV_LINUX_DIR / "build.sh"
        sys_sh   = _RISCV_LINUX_DIR / "build_system_images.sh"
        self.assertTrue(os.access(build_sh, os.X_OK), "deploy/riscv_linux/build.sh must be +x")
        self.assertTrue(os.access(sys_sh, os.X_OK), "deploy/riscv_linux/build_system_images.sh must be +x")
        self.assertTrue(
            os.access(_RISCV_LINUX_DIR / "prepare_post_packages.py", os.X_OK),
            "deploy/riscv_linux/prepare_post_packages.py must be +x",
        )
        self.assertTrue(
            os.access(_RISCV_LINUX_DIR / "rootfs_overlay" / "init", os.X_OK),
            "deploy/riscv_linux/rootfs_overlay/init must be +x",
        )

        tool_env = get_tool_env(include_vivado=False)
        for sh in (build_sh, sys_sh):
            help_proc = subprocess.run(
                ["bash", str(sh), "--help"],
                env=tool_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(help_proc.returncode, 0, f"{sh.name} --help failed:\n{help_proc.stderr}")
            self.assertNotIn("command not found", help_proc.stderr)

        # Smoke test build.sh --skip-linux-image --no-compile-gateware using a staged soc dir
        soc_dir = self._work_root / "smoke_soc"
        out_dir = self._work_root / "smoke_out"
        soc_dir.mkdir(parents=True, exist_ok=True)
        (soc_dir / "soc.json").write_text(json.dumps(_sample_soc_dict(1), indent=2), encoding="utf-8")
        (soc_dir / "csr.csv").write_text(
            "constant,litenpu_tile_m,16,,\n"
            "constant,litenpu_tile_n,16,,\n"
            "constant,litenpu_tile_k,16,,\n"
            "constant,litenpu_simd_k,8,,\n"
            "constant,litenpu_lanes_n,8,,\n"
            "constant,litenpu_dma_bus_width,128,,\n"
            "constant,litenpu_feature_mask,7,,\n"
            "constant,litenpu_onchip_arena_bytes,65536,,\n",
            encoding="utf-8",
        )

        smoke_proc = subprocess.run(
            [
                "bash",
                str(build_sh),
                "--reuse-soc-dir",
                str(soc_dir),
                "--output-dir",
                str(out_dir),
                "--skip-linux-image",
                "--no-compile-gateware",
            ],
            cwd=str(_REPO_ROOT),
            env=tool_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            smoke_proc.returncode,
            0,
            f"build.sh --skip-linux-image smoke failed:\n{smoke_proc.stdout}\n{smoke_proc.stderr}",
        )
        for name in ("liblitenpu.so", "liblitenpu.a", "litenpu_diag", "litenpu_post", "litenpu_demo", "litenpu_monitor"):
            self.assertTrue((out_dir / name).is_file(), f"Missing {name} in {out_dir}")
        self.assertTrue((out_dir / "post" / "manifest.txt").is_file(), f"Missing post/manifest.txt in {out_dir}")

        # Verify build.sh installs only public litenpu.h into rootfs /usr/include/litenpu/
        build_sh_text = build_sh.read_text(encoding="utf-8")
        self.assertIn('cp -f "${REPO_ROOT}/driver/include/litenpu.h" "${ROOTFS_DIR}/usr/include/litenpu/"', build_sh_text)
        self.assertIn("${ROOTFS_DIR}/usr/share/litenpu/post", build_sh_text)

        # Zero hardcoded host paths across deploy/riscv_linux/ and shared software/ userspace apps
        host_files = [
            _RISCV_LINUX_DIR / "build.sh",
            _RISCV_LINUX_DIR / "build_system_images.sh",
            _RISCV_LINUX_DIR / "gen_dts.py",
            _RISCV_LINUX_DIR / "prepare_model_bundle.py",
            _RISCV_LINUX_DIR / "prepare_post_packages.py",
            _SOFTWARE_DIR / "demo_linux" / "demo_linux_main.c",
            _SOFTWARE_DIR / "post_linux" / "post_linux_main.c",
            _SOFTWARE_DIR / "post_host" / "post_host_main.c",
            _RISCV_LINUX_DIR / "Makefile",
            _RISCV_LINUX_DIR / "README.md",
            _RISCV_LINUX_DIR / "configs" / "linux_rv32_litex.config",
            _RISCV_LINUX_DIR / "rootfs_overlay" / "init",
        ]
        forbidden_patterns = [
            ("host /root/", re.compile(r"(?<![A-Za-z0-9_}${])/root/")),
            ("host /tmp/", re.compile(r"(?<![A-Za-z0-9_}${])/tmp/")),
            (
                "host /usr/bin/",
                re.compile(r"(?<![A-Za-z0-9_}${])/usr/bin/(?!env\b|litenpu_post\b|litenpu_diag\b|litenpu_demo\b|litenpu_monitor\b)"),
            ),
        ]
        for fpath in host_files:
            text = fpath.read_text(encoding="utf-8")
            for label, pat in forbidden_patterns:
                m = pat.search(text)
                self.assertIsNone(
                    m,
                    f"Hardcoded {label} path '{m.group(0) if m else ''}' found in {fpath.relative_to(_REPO_ROOT)}",
                )
        # Platform directories keep only build assets/docs; all userspace program sources live in software/.
        self.assertTrue((_REPO_ROOT / "deploy" / "pcie_linux" / "README.md").exists())
        self.assertTrue((_REPO_ROOT / "deploy" / "zynq_linux" / "README.md").exists())
        self.assertFalse((_RISCV_LINUX_DIR / "demo_riscv_linux.c").exists())
        self.assertFalse((_RISCV_LINUX_DIR / "post_linux_main.c").exists())
        self.assertTrue((_SOFTWARE_DIR / "demo_linux" / "demo_linux_main.c").is_file())
        self.assertTrue((_SOFTWARE_DIR / "post_linux" / "post_linux_main.c").is_file())
        self.assertTrue((_SOFTWARE_DIR / "post_host" / "post_host_main.c").is_file())


if __name__ == "__main__":
    unittest.main()
