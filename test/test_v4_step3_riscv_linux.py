#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3 verification: RISC-V Linux DTS, model bundle, ASAN/UBSAN C apps, UIO map0/offset & W1C IRQ, and build.sh smoke tests."""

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

_RISCV_LINUX_DIR = _REPO_ROOT / "demo" / "riscv_linux"
_DRIVER_DIR      = _REPO_ROOT / "driver"
_APP_COMMON_DIR  = _REPO_ROOT / "demo" / "app_common"


def _find_compiler(env_var: str = "CC", default_bin: str = "gcc") -> str | None:
    cand = os.environ.get(env_var, "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which(default_bin)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


_TOOL_ENV       = get_tool_env(include_vivado=False)
_HAS_ONNX_NUMPY = _has_module("onnx") and _has_module("numpy")
_HAS_LITEX_DTS  = _has_module("litex.tools.litex_json2dts_linux")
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


def _build_stdlib_gemm_pkg_and_samples(out_dir: Path, num_samples: int = 4) -> tuple[Path, Path]:
    """Assemble a valid 1-layer 16x16x16 INT8 GEMM `.pkg.bin` + `"LNSM"` `samples.bin` using stdlib only."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # PackageHeader (64B)
    magic = 0x4E4E584C  # "LXNN"
    abi_version = 4     # legacy v4 package ABI (still accepted; current is v5)
    flags = 0x0001  # CORE_BASE (bit 0)
    num_layers = 1
    in_bytes = 16 * 16
    out_bytes = 16 * 16
    in_off = 0
    out_off = 256
    arena_bytes = 512

    weights_blob = b"\x01" * (16 * 16)  # 256B, all 1s -> uniform across any tile packing
    # 16 channels * 12B ChannelEpilogue (<iiBbBB) = 192B -> pad to 256B
    epi_raw = b"".join(struct.pack("<iiBbBB", 0, 1 << 30, 30, 0, 0, 0) for _ in range(16))
    epi_blob = epi_raw + b"\x00" * (256 - len(epi_raw))

    weights_offset = 64 + 64
    epilogue_offset = weights_offset + len(weights_blob)

    # LayerDesc (64B): <BBBBHHHHHHHHHHHHIIIIIIhhbbBBBBBB
    layer_bytes = struct.pack(
        "<BBBBHHHHHHHHHHHHIIIIIIhhbbBBBBBB",
        1,       # op_type = OpType.GEMM
        0,       # act_type = ActType.NONE
        1,       # in_dtype = DType.INT8
        1,       # w_dtype = DType.INT8
        0x0301,  # out_dtype = INT8 | (PER_CHANNEL_SYM << 8)
        0x0003,  # flags = HW_ACCELERATED | PER_CHANNEL_REQ
        16, 1, 16,  # in_h, in_w, in_c
        16, 1, 16,  # out_h, out_w, out_c
        16, 16, 16, # m_padded, n_padded, k_padded
        0,       # kernel_packed
        in_off, 0, out_off, 0, 0, 0,
        -128, 127, 0, 0,
        0, 0, 0, 0, 0, 0,
    )
    payload_after_hdr = layer_bytes + weights_blob + epi_blob
    crc = zlib.crc32(payload_after_hdr) & 0xFFFFFFFF

    hdr_bytes = struct.pack(
        "<IIIIIIIIIbbbbBBBBIIIII",
        magic, abi_version, flags, num_layers,
        arena_bytes, in_off, in_bytes, out_off, out_bytes,
        16, 16, 16, 0,
        1, 1, 0, 0,
        weights_offset, len(weights_blob),
        epilogue_offset, len(epi_blob),
        crc,
    )
    pkg_path = out_dir / "stdlib_gemm.pkg.bin"
    pkg_path.write_bytes(hdr_bytes + payload_after_hdr)

    # Build "LNSM" v1 samples.bin
    buf = bytearray()
    buf += struct.pack("<16I", 0x4D534E4C, 1, num_samples, 1, 1, *([0] * 11))
    buf += struct.pack("<IIiI", in_bytes, 1, 0, 0)
    buf += struct.pack("<IIiI", out_bytes, 1, 0, 0)
    for s in range(num_samples):
        x_rows = []
        y_rows = []
        for r in range(16):
            row_vals = [((s * 7 + r + k) % 13) - 6 for k in range(16)]
            row_sum = max(-128, min(127, sum(row_vals)))
            x_rows.extend(row_vals)
            y_rows.extend([row_sum] * 16)
        buf += struct.pack("<256b", *x_rows)
        buf += struct.pack("<256b", *y_rows)

    samples_path = out_dir / "stdlib_samples.bin"
    samples_path.write_bytes(bytes(buf))
    return pkg_path, samples_path


def _sanitizer_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = get_tool_env(include_vivado=False)
    env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    if extra:
        env.update(extra)
    return env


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

        # 3) Explicit legacy `npu_driver="uio"` mode (1-core and 2-core)
        dts_uio_1c = gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(1),
            dma_pool_mb=64,
            baudrate=115200,
            initrd_start=0x41000000,
            initrd_size=0x00400000,
            npu_driver="uio",
        )
        self.assertIn("litenpu0: litenpu@f0003000", dts_uio_1c)
        self.assertNotIn("litenpu1:", dts_uio_1c)
        self.assertIn('compatible = "litex,litenpu", "generic-uio";', dts_uio_1c)
        self.assertIn("interrupts = <2>;", dts_uio_1c)
        self.assertIn("uio_pdrv_genirq.of_id=generic-uio", dts_uio_1c)

        dts_uio_2c = gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(2),
            dma_pool_mb=64,
            baudrate=115200,
            initrd_start=0x41000000,
            initrd_size=0x00400000,
            npu_driver="uio",
        )
        self.assertIn("litenpu0: litenpu@f0003000", dts_uio_2c)
        self.assertIn("litenpu1: litenpu@f0003800", dts_uio_2c)
        self.assertIn("interrupts = <3>;", dts_uio_2c)
        self.assertIn("uio_pdrv_genirq.of_id=generic-uio", dts_uio_2c)

        # Overlap guard: initrd colliding with reserved-memory DMA pool must raise ValueError
        with self.assertRaises(ValueError):
            gen_dts.patch_dts(
                base_dts,
                _sample_soc_dict(1),
                dma_pool_mb=64,
                initrd_start=0x4B800000,
                initrd_size=0x01000000,
            )

        # Full soc.json -> DTB -> decompile check when litex & dtc are available
        if _HAS_LITEX_DTS and _HAS_DTC:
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

            # Compile & decompile legacy `uio` mode (2-core)
            dts_uio_out = out_dir / "rv32_2c_uio.dts"
            dtb_uio_out = out_dir / "rv32_2c_uio.dtb"
            gen_dts.generate_litenpu_dts(
                soc_json_path=soc_json,
                out_dts_path=dts_uio_out,
                out_dtb_path=dtb_uio_out,
                dma_pool_mb=64,
                baudrate=115200,
                initrd_start=0x41000000,
                initrd_size=0x00400000,
                npu_driver="uio",
            )
            self.assertTrue(dtb_uio_out.is_file() and dtb_uio_out.stat().st_size > 0)
            decompiled_uio = subprocess.run(
                [dtc_bin, "-I", "dtb", "-O", "dts", str(dtb_uio_out)],
                env=get_tool_env(include_vivado=False),
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertIn("generic-uio", decompiled_uio)
            self.assertIn("dma-ranges", decompiled_uio)
            self.assertIn("litenpu@f0003800", decompiled_uio)

    @unittest.skipUnless(_HAS_ONNX_NUMPY, "onnx/numpy not installed in current Python environment")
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
        emu = GoldenTileEmulator((custom_dir / "model.pkg.bin").read_bytes(), hw_config=hw_cfg)
        self.assertGreaterEqual(len(emu.layers), 1)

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

        # Build demo_post from demo/riscv_linux/post_linux_main.c using ONLY -I driver/include + -llitenpu
        demo_post_bin = sw_dir / "demo_post"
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
                str(_RISCV_LINUX_DIR / "post_linux_main.c"),
                f"-L{sw_dir}",
                "-Wl,-rpath,$ORIGIN",
                "-llitenpu",
                "-pthread",
                "-lm",
                "-o",
                str(demo_post_bin),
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

        # Assert litenpu_diag and demo_post are dynamically linked against liblitenpu.so
        readelf_bin = shutil.which("readelf")
        if readelf_bin is not None:
            for bin_check in (sw_dir / "litenpu_diag", demo_post_bin):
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

        # Build demo_riscv_linux dynamically against liblitenpu.so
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

        # Generate POST package directory via prepare_post_packages.py (or stdlib fallback if no onnx/numpy)
        post_dir = self._work_root / "asan_post_pkgs"
        if _HAS_ONNX_NUMPY:
            prep_post = _load_prepare_post_packages()
            post_entries = prep_post.prepare_post_packages(post_dir, num_samples=3)
            self.assertGreaterEqual(len(post_entries), 5)
            self.assertTrue((post_dir / "manifest.txt").is_file())
        else:
            spkg, ssmp = _build_stdlib_gemm_pkg_and_samples(post_dir, num_samples=3)
            (post_dir / "manifest.txt").write_text(
                f"core_base_gemm both 0x00 {spkg.name} {ssmp.name}\n",
                encoding="utf-8",
            )

        # Run demo_post on 1-core and 2-core mock:// + multiprocess/kill9 check
        for post_args, expected in [
            (
                ["--uri", "mock://", "--post-dir", str(post_dir), "--perf", "short", "--iters", "4"],
                ["POST-FUNC", "[NPU-PERF]", "PASS", "RESULT: PASS (0-ULP)"],
            ),
            (
                ["--uri", "mock://?cores=2", "--post-dir", str(post_dir), "--perf", "short", "--iters", "4"],
                ["POST-FUNC", "[NPU-PERF]", "PASS", "RESULT: PASS (0-ULP)"],
            ),
            (
                [
                    "--uri",
                    "mock://?cores=2",
                    "--post-dir",
                    str(post_dir),
                    "--perf",
                    "off",
                    "--multiprocess",
                    "2",
                    "--iters",
                    "4",
                    "--test-kill9",
                ],
                ["POST-FUNC", "[POST-MP]", "[POST-KILL9]", "PASS", "RESULT: PASS (0-ULP)"],
            ),
        ]:
            proc = subprocess.run(
                [str(demo_post_bin), *post_args],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"demo_post {post_args} failed:\n{proc.stdout}\n{proc.stderr}")
            for tok in expected:
                self.assertIn(tok, proc.stdout)

        # Run litenpu_diag on 2-core mock://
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

        # Run demo_riscv_linux on stdlib GEMM bundle (--zero-copy, --user-buf, --batch, --async)
        pkg_path, samples_path = _build_stdlib_gemm_pkg_and_samples(self._work_root / "stdlib_bundle", num_samples=4)
        demo_bin = sw_dir / "demo_riscv_linux"
        for extra_args, extra_tokens in [
            (["--uri", "mock://", "--zero-copy"], ["RESULT: PASS (0-ULP)", "max_ulp=0"]),
            (["--uri", "mock://", "--user-buf"], ["RESULT: PASS (0-ULP)", "max_ulp=0"]),
            (["--uri", "mock://?cores=2", "--no-irq"], ["RESULT: PASS (0-ULP)", "max_ulp=0"]),
            (
                ["--uri", "mock://?cores=2", "--batch", "4", "--iters", "4", "--warmup", "1", "--group-wait"],
                ["RESULT: PASS (0-ULP)", "[NPU-PERF]"],
            ),
            (["--uri", "mock://", "--async"], ["RESULT: PASS (0-ULP)", "max_ulp=0"]),
        ]:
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
                check=False,
            )
            self.assertEqual(
                dproc.returncode,
                0,
                f"demo_riscv_linux {extra_args} failed:\n{dproc.stdout}\n{dproc.stderr}",
            )
            for tok in extra_tokens:
                self.assertIn(tok, dproc.stdout)

        # Also run demo_riscv_linux against prepare_model_bundle CNN package if onnx/numpy installed
        if _HAS_ONNX_NUMPY:
            prep = _load_prepare_model_bundle()
            cnn_dir = self._work_root / "asan_cnn_bundle"
            cnn_dir.mkdir(parents=True, exist_ok=True)
            (cnn_dir / "csr.csv").write_text(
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
            prep.prepare_model_bundle(cnn_dir / "csr.csv", cnn_dir, num_samples=2)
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
                check=False,
            )
            self.assertEqual(cproc.returncode, 0, f"CNN demo_riscv_linux failed:\n{cproc.stdout}\n{cproc.stderr}")
            self.assertIn("RESULT: PASS (0-ULP)", cproc.stdout)

    def test_04_backend_linux_uio_map0_offset_and_w1c_irq(self) -> None:
        cc = _find_compiler("CC", "gcc")
        self.assertIsNotNone(cc)

        work = self._work_root / "uio_unit"
        work.mkdir(parents=True, exist_ok=True)
        harness_c = work / "test_uio_unit.c"
        bin_path = work / "test_uio_unit"

        harness_c.write_text(
            r"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_internal.h"

static uint8_t g_csr_page[4096];
static uint8_t g_dma_pool[65536];

enum {
    FD_UIO_DEV = 900,
    FD_SYS_NAME,
    FD_SYS_M0_ADDR,
    FD_SYS_M0_OFF,
    FD_SYS_M0_SIZE,
    FD_SYS_M1_ADDR,
    FD_SYS_M1_OFF,
    FD_SYS_M1_SIZE
};

static const char *g_sys_payload = NULL;
static size_t      g_sys_len     = 0u;
static size_t      g_sys_pos     = 0u;
static uint32_t    g_irq_pending = 1u;
static uint32_t    g_hw_irq_status = 0u;
static uint32_t    g_irq_enable_writes = 0u;
static uint32_t    g_irq_read_count = 0u;

static int mock_open(const char *path, int flags, ...)
{
    (void)flags;
    if (strcmp(path, "/dev/uio0") == 0) {
        return FD_UIO_DEV;
    }
    if (strcmp(path, "/sys/class/uio/uio0/name") == 0) {
        g_sys_payload = "litenpu0\n"; g_sys_len = strlen(g_sys_payload); g_sys_pos = 0u;
        return FD_SYS_NAME;
    }
    if (strcmp(path, "/sys/class/uio/uio0/maps/map0/addr") == 0) {
        g_sys_payload = "0xf0003000\n"; g_sys_len = strlen(g_sys_payload); g_sys_pos = 0u;
        return FD_SYS_M0_ADDR;
    }
    if (strcmp(path, "/sys/class/uio/uio0/maps/map0/offset") == 0) {
        g_sys_payload = "0x800\n"; g_sys_len = strlen(g_sys_payload); g_sys_pos = 0u;
        return FD_SYS_M0_OFF;
    }
    if (strcmp(path, "/sys/class/uio/uio0/maps/map0/size") == 0) {
        g_sys_payload = "0x800\n"; g_sys_len = strlen(g_sys_payload); g_sys_pos = 0u;
        return FD_SYS_M0_SIZE;
    }
    if (strcmp(path, "/sys/class/uio/uio0/maps/map1/addr") == 0) {
        g_sys_payload = "0x4c000000\n"; g_sys_len = strlen(g_sys_payload); g_sys_pos = 0u;
        return FD_SYS_M1_ADDR;
    }
    if (strcmp(path, "/sys/class/uio/uio0/maps/map1/offset") == 0) {
        g_sys_payload = "0x0\n"; g_sys_len = strlen(g_sys_payload); g_sys_pos = 0u;
        return FD_SYS_M1_OFF;
    }
    if (strcmp(path, "/sys/class/uio/uio0/maps/map1/size") == 0) {
        g_sys_payload = "0x10000\n"; g_sys_len = strlen(g_sys_payload); g_sys_pos = 0u;
        return FD_SYS_M1_SIZE;
    }
    errno = ENOENT;
    return -1;
}

static int mock_close(int fd)
{
    (void)fd;
    return 0;
}

static ssize_t mock_read(int fd, void *buf, size_t count)
{
    if (fd >= FD_SYS_NAME && fd <= FD_SYS_M1_SIZE) {
        size_t rem = (g_sys_pos < g_sys_len) ? (g_sys_len - g_sys_pos) : 0u;
        size_t n = (rem < count) ? rem : count;
        if (n > 0u) {
            memcpy(buf, g_sys_payload + g_sys_pos, n);
            g_sys_pos += n;
        }
        return (ssize_t)n;
    }
    if (fd == FD_UIO_DEV) {
        if (g_irq_pending > 0u && count >= sizeof(uint32_t)) {
            uint32_t val = g_irq_pending;
            memcpy(buf, &val, sizeof(val));
            g_irq_pending = 0u;
            g_irq_read_count += 1u;
            return (ssize_t)sizeof(val);
        }
        errno = EAGAIN;
        return -1;
    }
    errno = EBADF;
    return -1;
}

static ssize_t mock_write(int fd, const void *buf, size_t count)
{
    if (fd == FD_UIO_DEV && count == sizeof(uint32_t)) {
        uint32_t en = 0u;
        memcpy(&en, buf, sizeof(en));
        if (en == 1u) {
            g_irq_enable_writes += 1u;
            /* Simulate IRQ arriving right after re-arm */
            g_hw_irq_status |= LITENPU_IRQ_FENCE_DONE;
            *(volatile uint32_t *)(g_csr_page + 0x800u + LITENPU_REG_IRQ_STATUS) = g_hw_irq_status;
            g_irq_pending = 1u;
        }
        return (ssize_t)count;
    }
    errno = EBADF;
    return -1;
}

static int mock_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
    (void)timeout;
    if (nfds == 1u && fds[0].fd == FD_UIO_DEV && g_irq_pending > 0u) {
        fds[0].revents = POLLIN;
        return 1;
    }
    return 0;
}

static void *mock_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
    (void)addr; (void)length; (void)prot; (void)flags;
    if (fd == FD_UIO_DEV && offset == 0) {
        return g_csr_page;
    }
    if (fd == FD_UIO_DEV && offset > 0) {
        return g_dma_pool;
    }
    return MAP_FAILED;
}

static int mock_munmap(void *addr, size_t length)
{
    (void)addr; (void)length;
    return 0;
}

#define open   mock_open
#define close  mock_close
#define read   mock_read
#define write  mock_write
#define poll   mock_poll
#define mmap   mock_mmap
#define munmap mock_munmap

#include "backend_linux_uio.c"

#undef open
#undef close
#undef read
#undef write
#undef poll
#undef mmap
#undef munmap

static void write_csr32(uint8_t *base, uint32_t off, uint32_t val)
{
    memcpy(base + off, &val, sizeof(val));
}

static void sim_w1c_reg_write_irq(const litenpu_backend_ops_t *ops, void *bctx, uint32_t core_id, uint32_t val)
{
    volatile uint32_t *mmio_reg = (volatile uint32_t *)(g_csr_page + 0x800u + LITENPU_REG_IRQ_STATUS);
    ops->reg_write32(bctx, core_id, LITENPU_REG_IRQ_STATUS, val);
    /* Verify backend_linux_uio wrote `val` to map0/offset 0x800 + IRQ_STATUS, then model LiteX W1C clear. */
    assert(*mmio_reg == val);
    g_hw_irq_status &= ~val;
    *mmio_reg = g_hw_irq_status;
}

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_linux_uio_ops();
    void *bctx = NULL;
    litenpu_core_caps_t caps;
    litenpu_dev_addr_t dev_addr = 0ULL;
    void *host_ptr = NULL;
    uint32_t ready_mask = 0u;
    int rc;

    memset(g_csr_page, 0, sizeof(g_csr_page));
    memset(g_dma_pool, 0, sizeof(g_dma_pool));

    /* Populate CSR bank ONLY at map0/offset = 0x800 (offset 0 remains zeros!) */
    uint8_t *csr = g_csr_page + 0x800u;
    write_csr32(csr, LITENPU_REG_CAPS0,
                (LITENPU_ABI_VERSION << 24) | (8u << 16) | (8u << 8) | 16u);
    write_csr32(csr, LITENPU_REG_CAPS1,
                (16u << 24) | (16u << 16) | (16u << 8) | 1u);
    write_csr32(csr, LITENPU_REG_DTYPE_MASK, 0x00000076u);
    write_csr32(csr, LITENPU_REG_FEATURE_MASK, LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D);
    write_csr32(csr, LITENPU_REG_TOPOLOGY_INFO, 0x00010000u);
    write_csr32(csr, LITENPU_REG_CMDQ_STATUS, (16u << 16) | (32u << 8) | 0u);
    write_csr32(csr, LITENPU_REG_VRAM_BYTES_LO, 0x10000u);

    rc = ops->open("uio://", NULL, &bctx);
    assert(rc == LITENPU_OK && bctx != NULL);
    assert(ops->get_num_cores(bctx) == 1u);

    memset(&caps, 0, sizeof(caps));
    rc = ops->get_core_topology(bctx, 0u, &caps);
    assert(rc == LITENPU_OK);
    assert(caps.tile_m == 16u && caps.tile_n == 16u && caps.tile_k == 16u);
    assert(caps.dma_phys_offset == 0x40000000ULL);
    assert((caps.feature_mask & LITENPU_FEAT_SPATIAL2D) != 0u);

    rc = ops->mem_alloc64(bctx, 4096ULL, 64ULL, &dev_addr, &host_ptr);
    assert(rc == LITENPU_OK);
    assert(dev_addr == 0x0C000000ULL);
    assert(host_ptr == g_dma_pool);

    /* Exercise UIO poll() + write(1) + read() + W1C IRQ status clear */
    rc = ops->wait_irq(bctx, 0x1u, &ready_mask, 100u);
    assert(rc == LITENPU_OK);
    assert(ready_mask == 0x1u);
    assert(g_irq_enable_writes == 1u);
    assert(g_irq_read_count >= 1u);

    uint32_t irq_st = ops->reg_read32(bctx, 0u, LITENPU_REG_IRQ_STATUS);
    assert((irq_st & LITENPU_IRQ_FENCE_DONE) != 0u);
    /* Model actual LiteX W1C hardware: writing 0 clears nothing; writing 1-bit clears only that bit. */
    g_hw_irq_status |= LITENPU_IRQ_ERR_HALT;
    write_csr32(csr, LITENPU_REG_IRQ_STATUS, g_hw_irq_status);
    sim_w1c_reg_write_irq(ops, bctx, 0u, 0u);
    assert(ops->reg_read32(bctx, 0u, LITENPU_REG_IRQ_STATUS) == (LITENPU_IRQ_FENCE_DONE | LITENPU_IRQ_ERR_HALT));
    sim_w1c_reg_write_irq(ops, bctx, 0u, LITENPU_IRQ_FENCE_DONE);
    assert(ops->reg_read32(bctx, 0u, LITENPU_REG_IRQ_STATUS) == LITENPU_IRQ_ERR_HALT);
    sim_w1c_reg_write_irq(ops, bctx, 0u, LITENPU_IRQ_ERR_HALT);
    assert(ops->reg_read32(bctx, 0u, LITENPU_REG_IRQ_STATUS) == 0u);

    ops->mem_free64(bctx, dev_addr, host_ptr, 4096ULL);
    ops->close(bctx);
    printf("UIO_MAP0_OFFSET_AND_W1C_PASS\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        subprocess.run(
            [
                cc,
                "-std=gnu99",
                "-O1",
                "-g",
                "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_DRIVER_DIR / 'include'}",
                f"-I{_DRIVER_DIR / 'include' / 'internal'}",
                f"-I{_DRIVER_DIR / 'common'}",
                f"-I{_DRIVER_DIR / 'backends'}",
                str(harness_c),
                str(_DRIVER_DIR / "common" / "litenpu_diag_core.c"),
                "-pthread",
                "-o",
                str(bin_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        proc = subprocess.run(
            [str(bin_path)],
            env=_sanitizer_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"test_uio_unit failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("UIO_MAP0_OFFSET_AND_W1C_PASS", proc.stdout)

    def test_05_build_sh_help_skip_linux_smoke_and_no_hardcoded_paths(self) -> None:
        build_sh = _RISCV_LINUX_DIR / "build.sh"
        sys_sh   = _RISCV_LINUX_DIR / "build_system_images.sh"
        self.assertTrue(os.access(build_sh, os.X_OK), "demo/riscv_linux/build.sh must be +x")
        self.assertTrue(os.access(sys_sh, os.X_OK), "demo/riscv_linux/build_system_images.sh must be +x")
        self.assertTrue(
            os.access(_RISCV_LINUX_DIR / "prepare_post_packages.py", os.X_OK),
            "demo/riscv_linux/prepare_post_packages.py must be +x",
        )
        self.assertTrue(
            os.access(_RISCV_LINUX_DIR / "rootfs_overlay" / "init", os.X_OK),
            "demo/riscv_linux/rootfs_overlay/init must be +x",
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
        for name in ("liblitenpu.so", "liblitenpu.a", "litenpu_diag", "demo_post", "demo_riscv_linux"):
            self.assertTrue((out_dir / name).is_file(), f"Missing {name} in {out_dir}")
        if _HAS_ONNX_NUMPY:
            self.assertTrue((out_dir / "post" / "manifest.txt").is_file(), f"Missing post/manifest.txt in {out_dir}")

        # Verify build.sh installs only public litenpu.h into rootfs /usr/include/litenpu/
        build_sh_text = build_sh.read_text(encoding="utf-8")
        self.assertIn('cp -f "${REPO_ROOT}/driver/include/litenpu.h" "${ROOTFS_DIR}/usr/include/litenpu/"', build_sh_text)
        self.assertIn("${ROOTFS_DIR}/usr/share/litenpu/post", build_sh_text)

        # Zero hardcoded host paths across demo/riscv_linux/
        host_files = [
            _RISCV_LINUX_DIR / "build.sh",
            _RISCV_LINUX_DIR / "build_system_images.sh",
            _RISCV_LINUX_DIR / "gen_dts.py",
            _RISCV_LINUX_DIR / "prepare_model_bundle.py",
            _RISCV_LINUX_DIR / "prepare_post_packages.py",
            _RISCV_LINUX_DIR / "post_linux_main.c",
            _RISCV_LINUX_DIR / "demo_riscv_linux.c",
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
                re.compile(r"(?<![A-Za-z0-9_}${])/usr/bin/(?!env\b|demo_post\b|litenpu_diag\b|demo_riscv_linux\b)"),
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
        # Ensure README does not leak other platforms' non-requested docs
        self.assertTrue((_REPO_ROOT / "demo" / "pcie_linux" / "README.md").exists())
        self.assertFalse((_REPO_ROOT / "demo" / "zynq_linux" / "README.md").exists())


if __name__ == "__main__":
    unittest.main()
