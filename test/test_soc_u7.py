#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit U7 Verification Suite: SoC Integration (`soc/`), Target Decoupling & Deployment Pipeline (`deploy/`, `bench/`)."""

import ast
import csv
import dataclasses
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from migen import *

from litex.build.generic_platform import GenericPlatform
from litex.soc.interconnect import wishbone
from litex.soc.integration.export import get_csr_csv, get_csr_header, get_soc_header
from litex.soc.integration.soc_core import SoCMini

from litenpu.common import (
    DType,
    HardwareConfig,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.compiler import compile_onnx_to_package
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.core.csr_defs import (
    INFO_ABI_VERSION,
    INFO_HW_INFO_ABI_VERSION_SHIFT,
    INFO_HW_INFO_CLOCK_DOMAIN_ASYNC,
    INFO_HW_INFO_CLOCKS_VALID,
    INFO_HW_INFO_CONFIG_ID_VALID,
    INFO_HW_INFO_MONOTONIC_TELEMETRY,
    compute_hw_config_id,
)
from litenpu.soc import LiteNPUCore, add_litenpu
from test.harness import OnnxQDQGraphBuilder


_LITENPU_DIR = Path(__file__).resolve().parent.parent
_TARGET_PATH = _LITENPU_DIR / "targets" / "xc7k70t_litenpu_baremetal.py"
_LITEX_BOARDS_SPEC = importlib.util.find_spec("litex_boards")
_SCRIPTS_DIR = (
    Path(_LITEX_BOARDS_SPEC.origin).resolve().parent.parent / ".github" / "scripts"
    if _LITEX_BOARDS_SPEC and _LITEX_BOARDS_SPEC.origin
    else None
)


def _target_module_stems() -> set[str]:
    """Module names of all board target scripts (`targets/*.py`, excluding private helpers)."""
    return {p.stem for p in (_LITENPU_DIR / "targets").glob("*.py") if not p.name.startswith("_")}


def _strings_in(node: ast.AST) -> list[str]:
    """All string constants below `node` (including f-string literal parts)."""
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _refers_to_target(token: str, stems: set[str]) -> bool:
    """True if a dotted module path / file path names the `targets` package or a target module."""
    for part in re.split(r"[./\\\s]+", token):
        if part == "targets" or (part in stems):
            return True
    return False


def _find_targets_coupling(source: str, stems: set[str], filename: str = "<string>") -> list[str]:
    """Return all Python-level couplings of `source` to board targets (`targets/`).

    Flags every `import` / `from ... import` whose module path has a `targets` component, whose last
    component is the stem of a target script (absolute or relative form), or which imports such a name
    from a package, plus string constants passed to `importlib.import_module`, `__import__` or
    `spec_from_file_location` that reference `targets` or a target module. Running target scripts
    by path in a `subprocess` is not an import and is not flagged.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _refers_to_target(alias.name, stems):
                    found.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if _refers_to_target(module, stems):
                found.append(f"line {node.lineno}: from {'.' * node.level}{module} import ...")
            else:
                for alias in node.names:
                    if alias.name == "targets" or alias.name in stems:
                        found.append(f"line {node.lineno}: from {'.' * node.level}{module} import {alias.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in ("import_module", "__import__", "spec_from_file_location"):
                for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                    for text in _strings_in(arg):
                        if _refers_to_target(text, stems):
                            found.append(f"line {node.lineno}: {name}(... {text!r} ...)")
    return found


class _SimPlatform(GenericPlatform):
    def __init__(self):
        GenericPlatform.__init__(self, "sim", [], [])


class _WishboneSimSoC(SoCMini):
    """Minimal Wishbone SoC with 64 KiB SRAM at `0x40000000` and `add_litenpu(mode='auto')`."""
    def __init__(self):
        platform = _SimPlatform()
        self.cd_sys = ClockDomain()
        SoCMini.__init__(
            self,
            platform,
            clk_freq       = int(100e6),
            bus_data_width = 32,
            ident          = "LiteNPU Wishbone Sim SoC",
        )
        self.add_ram("main_ram", origin=0x40000000, size=0x10000)
        self.host_wb = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        self.bus.add_master(name="host", master=self.host_wb)
        add_litenpu(
            self,
            name       = "litenpu",
            mode       = "auto",
            tile_m     = 8,
            tile_n     = 8,
            tile_k     = 8,
            simd_k     = 8,  # Auto-clamped to 4 on 32-bit Wishbone (`dma_bus_width == 32`).
            lanes_n    = 4,
            fifo_depth = 16,
            with_irq   = True,
        )


def _build_small_gemm_pkg(hw_cfg: HardwareConfig, seed: int = 707) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Compile a 16x16x16 INT8 QDQ GEMM+ReLU v6 package for Wishbone / bundle tests."""
    rng = np.random.default_rng(seed)
    b = OnnxQDQGraphBuilder(f"small_gemm_{hw_cfg.tile_m}x{hw_cfg.tile_n}", act_dtype=DType.INT8)
    x_dq = b.qdq("X", "in", 0.03, -3)
    y_dq = b.linear(rng, x_dq, "fc", 16, 16, act="relu")
    model = b.finalize("X", (16, 16), y_dq, (16, 16))
    compiled = compile_onnx_to_package(model, hw_config=hw_cfg)
    pkg_bytes = compiled.pkg_bytes
    x_i8 = rng.integers(-64, 64, size=(16, 16), dtype=np.int8)
    golden_out = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg).run(x_i8).reshape(16, 16)
    return pkg_bytes, x_i8, golden_out


class TestSoCU7(unittest.TestCase):
    def test_00_target_parser_style_alignment_and_strict_decoupling(self):
        """Verify `targets/xc7k70t_litenpu_baremetal.py` style & ensure zero downstream imports of `targets`."""
        self.assertTrue(_TARGET_PATH.is_file(), f"Missing target script: {_TARGET_PATH}")
        if _SCRIPTS_DIR is None or not _SCRIPTS_DIR.is_dir():
            self.skipTest("litex-boards .github/scripts directory not found.")

        for script_name, fn_name in [
            ("check_target_parser_style.py", "check_target"),
            ("check_target_parser_alignment.py", "check_file"),
        ]:
            spec = importlib.util.spec_from_file_location(
                script_name[:-3], _SCRIPTS_DIR / script_name
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            issues = getattr(mod, fn_name)(_TARGET_PATH)
            self.assertEqual(issues, [], f"{script_name} reported issues: {issues}")

        # Enforce zero Python `import` coupling to `targets/` across all library/deploy/bench/test modules.
        scan_dirs   = ("adapters", "compiler", "core", "frontend", "soc", "software", "driver", "demo", "deploy", "bench", "test")
        target_stems = _target_module_stems()
        self.assertIn("xc7k70t_litenpu_baremetal", target_stems)
        self.assertIn("rk_xcku5p_litenpu_baremetal", target_stems)
        py_files = [_LITENPU_DIR / "common.py", _LITENPU_DIR / "__init__.py"]
        for sub in scan_dirs:
            sub_dir = _LITENPU_DIR / sub
            if sub_dir.is_dir():
                py_files.extend(sub_dir.rglob("*.py"))
        for py_file in py_files:
            if not py_file.is_file():
                continue
            violations = _find_targets_coupling(py_file.read_text(encoding="utf-8"), target_stems, str(py_file))
            self.assertEqual(violations, [], f"{py_file} couples to board targets: {violations}")

    def test_00b_decoupling_guard_detects_all_coupling_forms(self):
        """Self-test of the `targets/` decoupling guard (every import / dynamic-import form must be caught)."""
        stems = {"xc7k70t_litenpu_baremetal", "rk_xcku5p_litenpu_pcie", "zynq_litenpu_axi"}
        bad_sources = (
            "from litenpu.targets.rk_xcku5p_litenpu_pcie import LiteNPUPCIeSoC",
            "from targets.rk_xcku5p_litenpu_pcie import LiteNPUPCIeSoC",
            "from litenpu.targets import xc7k70t_litenpu_baremetal",
            "from litenpu import targets",
            "import litenpu.targets.xc7k70t_litenpu_baremetal as t",
            "import targets",
            "import rk_xcku5p_litenpu_pcie",
            "import zynq_litenpu_axi as z",
            "from rk_xcku5p_litenpu_pcie import LiteNPUPCIeSoC",
            "from . import zynq_litenpu_axi",
            "from .xc7k70t_litenpu_baremetal import LiteNPUSoC",
            "from ..targets import something",
            "import importlib\nimportlib.import_module('litenpu.targets.rk_xcku5p_litenpu_pcie')",
            "import importlib\nimportlib.import_module('rk_xcku5p_litenpu_pcie')",
            "import importlib.util\nimportlib.util.spec_from_file_location('t', 'targets/zynq_litenpu_axi.py')",
            "import importlib.util, os\nimportlib.util.spec_from_file_location('t', os.path.join(root, 'targets', 'x.py'))",
            "from importlib import import_module\nimport_module(f'litenpu.targets.{name}')",
            "__import__('litenpu.targets.xc7k70t_litenpu_baremetal')",
        )
        for src in bad_sources:
            with self.subTest(src=src):
                self.assertNotEqual(_find_targets_coupling(src, stems), [], f"guard missed: {src!r}")
        good_sources = (
            "from litenpu.soc import add_litenpu",
            "from litex_boards.platforms import aliexpress_rk_xcku5p",
            "import subprocess\nsubprocess.run(['python3', 'targets/xc7k70t_litenpu_baremetal.py'])",
            "import importlib.util\nimportlib.util.spec_from_file_location('litenpu', root / '__init__.py')",
            "import importlib\nimportlib.import_module('litenpu.soc.board')",
            "from litenpu.soc import board",
            "from . import board",
        )
        for src in good_sources:
            with self.subTest(src=src):
                self.assertEqual(_find_targets_coupling(src, stems), [], f"guard false positive: {src!r}")

    def test_01_wishbone_soc_auto_mode_and_bit_exact(self):
        """Verify `add_litenpu(mode='auto')` self-describing constants + Wishbone simulation."""
        soc = _WishboneSimSoC()
        self.assertIsInstance(soc.litenpu, LiteNPUCore)
        self.assertEqual(soc.litenpu.cfg.dma_bus_width, 32)
        self.assertEqual(soc.litenpu.cfg.simd_k, 4)
        self.assertIn("litenpu_rd", soc.bus.masters)
        self.assertIn("litenpu_wr", soc.bus.masters)
        self.assertIn("LITENPU_DMA_WISHBONE", soc.constants)
        self.assertEqual(soc.constants["LITENPU_TILE_M"], 8)
        self.assertEqual(soc.constants["LITENPU_SIMD_K"], 4)
        self.assertEqual(soc.constants["LITENPU_DMA_BUS_WIDTH"], 32)
        self.assertEqual(soc.constants["LITENPU_FEATURE_MASK"], 0x03)
        self.assertEqual(soc.constants["LITENPU_FEATURES_EXPR"], "CNN")
        self.assertEqual(soc.constants["LITENPU_DMA_PHYS_OFFSET_LO"], 0)
        self.assertEqual(soc.constants["LITENPU_DMA_PHYS_OFFSET_HI"], 0)
        self.assertEqual(soc.litenpu.cfg.dma_phys_offset, 0)
        self.assertFalse(hasattr(soc.litenpu, "ev"))
        self.assertFalse(hasattr(soc.litenpu, "sched"))

        soc.finalize()
        soc_hdr = get_soc_header(soc.constants, with_access_functions=False)
        csr_hdr = get_csr_header(soc.csr.regions, soc.constants, with_access_functions=True)
        self.assertIn("#define LITENPU_DMA_WISHBONE", soc_hdr)
        self.assertIn("#define LITENPU_TILE_M 8", soc_hdr)
        self.assertIn("#define LITENPU_DMA_BUS_WIDTH 32", soc_hdr)
        self.assertIn("#define LITENPU_FEATURE_MASK 3", soc_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_CAPS0_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_FEATURE_MASK_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_ADDR_SPACE_CFG_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_BASE_REG0_LO_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_DMA_TIMEOUT_CYCLES_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_IRQ_STATUS_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_IRQ_ENABLE_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_TOPOLOGY_INFO_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_ENGINE_VRAM_BYTES_LO_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_CMDQ_RING_BASE_LO_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_CMDQ_WPTR_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_CMDQ_RPTR_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_CMDQ_COMPLETED_SEQ_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_INFO_HW_INFO_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_INFO_NPU_CLK_HZ_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_INFO_SYS_CLK_HZ_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_INFO_HW_CONFIG_ID_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_INFO_TOTAL_BUSY_CYCLES_LO_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_INFO_TOTAL_BUSY_CYCLES_HI_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_INFO_TOTAL_STALL_CYCLES_LO_ADDR", csr_hdr)
        self.assertIn("CSR_LITENPU_INFO_TOTAL_STALL_CYCLES_HI_ADDR", csr_hdr)
        self.assertNotIn("CSR_LITENPU_EV_PENDING_ADDR", csr_hdr)
        self.assertNotIn("CSR_LITENPU_SCHED_PENDING_ADDR", csr_hdr)
        self.assertIn("litenpu_engine_caps0_read", csr_hdr)

        hw_cfg = soc.litenpu.cfg
        pkg_bytes, x_i8, golden_out = _build_small_gemm_pkg(hw_cfg, seed=707)
        emu     = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
        hdr     = emu.header
        layer   = emu.layers[0]
        out_zp  = layer.out_zp

        sram_img = bytearray(0x4000)
        pkg_off  = 0x0000
        arn_off  = 0x2000
        sram_img[pkg_off : pkg_off + len(pkg_bytes)] = pkg_bytes
        sram_img[arn_off : arn_off + x_i8.nbytes]    = x_i8.tobytes()

        soc.main_ram.mem.init = [
            int.from_bytes(sram_img[i : i + 4], "little")
            for i in range(0, len(sram_img), 4)
        ]

        csr_base = soc.csr.regions["litenpu"].origin
        ram_base = 0x40000000
        wb       = soc.host_wb

        def csr_rd(byte_off: int):
            val = (yield from wb.read((csr_base + byte_off) >> 2))
            yield
            return val

        def csr_wr(byte_off: int, val: int):
            yield from wb.write((csr_base + byte_off) >> 2, val & 0xFFFFFFFF)
            yield

        def tb():
            expected_info_word = (
                INFO_HW_INFO_CLOCKS_VALID |
                INFO_HW_INFO_MONOTONIC_TELEMETRY |
                INFO_HW_INFO_CONFIG_ID_VALID |
                (INFO_ABI_VERSION << INFO_HW_INFO_ABI_VERSION_SHIFT)
            )
            expected_cfg_id = compute_hw_config_id(
                hw_cfg, sys_clk_hz=100_000_000, npu_clk_hz=100_000_000, async_cdc=False,
            )
            self.assertEqual((yield from csr_rd(0x00)), hw_cfg.hw_caps_word0)
            self.assertEqual((yield from csr_rd(0x04)), hw_cfg.hw_caps_word1)
            self.assertEqual((yield from csr_rd(0x08)), hw_cfg.dtype_mask)
            self.assertEqual((yield from csr_rd(0x40)), hw_cfg.feature_mask)
            # New info/telemetry CSR block (`0xDC..0xF8`): reset values, clocks & config ID.
            self.assertEqual((yield from csr_rd(0xDC)), expected_info_word)
            self.assertEqual((yield from csr_rd(0xE0)), 100_000_000)
            self.assertEqual((yield from csr_rd(0xE4)), 100_000_000)
            self.assertEqual((yield from csr_rd(0xE8)), expected_cfg_id)
            self.assertEqual((yield from csr_rd(0xEC)), 0)
            self.assertEqual((yield from csr_rd(0xF0)), 0)
            self.assertEqual((yield from csr_rd(0xF4)), 0)
            self.assertEqual((yield from csr_rd(0xF8)), 0)

            flags_val = (1 << 0) | (1 << 1) | (1 << 2) | (int(DType.INT8) << 8) | (int(DType.INT8) << 12)
            quant_val = (out_zp & 0xFF) | ((out_zp & 0xFF) << 8) | (127 << 16)
            yield from csr_wr(0x14, flags_val)
            yield from csr_wr(0x28, 16)
            yield from csr_wr(0x2C, 16)
            yield from csr_wr(0x30, 16)
            yield from csr_wr(0x34, quant_val)

            # ABI v3 Phase 1B CSR offsets (`0x00..0xD8`, identical regardless of `with_irq`):
            #   `irq_status = 0xA4`, `irq_enable = 0xA8`, `topology_info = 0xAC`, `vram_bytes = 0xB0/0xB4`.
            irq_status_off = 0xA4
            irq_enable_off = 0xA8
            topo_info_off  = 0xAC
            vram_lo_off    = 0xB0
            vram_hi_off    = 0xB4

            yield from csr_wr(irq_enable_off, 0x3)
            total_busy_prev = 0
            total_stall_prev = 0
            for nt in range(2):
                for mt in range(2):
                    yield from csr_wr(0x18, ram_base + arn_off + layer.in_arena_off + (mt * 8) * 16)
                    yield from csr_wr(0x1C, ram_base + pkg_off + hdr.weights_offset + nt * (8 * 16))
                    yield from csr_wr(0x20, ram_base + pkg_off + hdr.epilogue_offset + (nt * 8) * 12)
                    yield from csr_wr(0x24, ram_base + arn_off + layer.out_arena_off + (mt * 8) * 16 + nt * 8)
                    yield from csr_wr(0x0C, 1)

                    status = 0
                    for _ in range(400):
                        for _ in range(8):
                            yield
                        status = (yield from csr_rd(0x10))
                        if (status & 0x2) and not (status & 0x1):
                            break
                    self.assertEqual(status & 0x2, 0x2)
                    self.assertEqual(status & 0xC, 0x0)
                    self.assertGreater((yield from csr_rd(0x38)), 0)
                    # Lifetime total counters grow monotonically across single-tile activations.
                    total_busy_lo  = (yield from csr_rd(0xEC))
                    total_busy_hi  = (yield from csr_rd(0xF0))
                    total_stall_lo = (yield from csr_rd(0xF4))
                    total_stall_hi = (yield from csr_rd(0xF8))
                    self.assertGreater(total_busy_lo, total_busy_prev)
                    self.assertEqual(total_busy_hi, 0)
                    self.assertGreaterEqual(total_stall_lo, total_stall_prev)
                    self.assertEqual(total_stall_hi, 0)
                    total_busy_prev  = total_busy_lo
                    total_stall_prev = total_stall_lo
                    # Single-tile `done` never asserts `irq_status` (no single-tile interrupt storm).
                    self.assertEqual((yield from csr_rd(irq_status_off)), 0)

            out_bytes = bytearray()
            for w_idx in range(256 // 4):
                w_val = (yield from wb.read((ram_base + arn_off + layer.out_arena_off) // 4 + w_idx))
                out_bytes.extend(int(w_val).to_bytes(4, "little"))

            got_out = np.frombuffer(bytes(out_bytes), dtype=np.int8).reshape(16, 16)
            np.testing.assert_array_equal(got_out, golden_out)

            # Verify self-describing `topology_info` (`0xAC`) and 64-bit `vram_bytes` (`0xB0/0xB4`).
            self.assertEqual((yield from csr_rd(topo_info_off)), hw_cfg.topology_info_word)
            self.assertEqual((yield from csr_rd(vram_lo_off)), 0x10000)
            self.assertEqual((yield from csr_rd(vram_hi_off)), 0)

            # `soft_reset` clears old per-execution `perf_cycles`/`perf_stall_cycles` but must NOT
            # reset the monotonic lifetime total busy/stall counters.
            yield from csr_wr(0x0C, 1 << 1)
            yield
            yield
            self.assertEqual((yield from csr_rd(0x38)), 0)
            self.assertEqual((yield from csr_rd(0x3C)), 0)
            self.assertGreaterEqual((yield from csr_rd(0xEC)), total_busy_prev)
            self.assertEqual((yield from csr_rd(0xF0)), 0)
            self.assertGreaterEqual((yield from csr_rd(0xF4)), total_stall_prev)
            self.assertEqual((yield from csr_rd(0xF8)), 0)

        run_simulation(soc, tb())

    def test_02_decoupled_build_hw_bundle_and_bench_pipeline(self):
        """Verify File 1 (`build_hw.py`), File 2 (`bundle.py`), and File 3 bundle preflight helpers."""
        from litenpu.deploy.build_hw import build_board_hardware
        from litenpu.deploy.bundle import create_deployment_bundle

        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            hw_dir     = Path(tmp) / "hw_xc7k70t"
            bundle_dir = Path(tmp) / "bundle_gemm"

            # 1. File 1 (`deploy/build_hw.py`): elaborate XC7K70T SoC + LiteX BIOS artifacts.
            hw_manifest = build_board_hardware(
                output_dir       = hw_dir,
                target_script    = _TARGET_PATH,
                target_args      = ["--ddram-width=32"],
                compile_gateware = False,
                print_hints      = False,
            )
            self.assertTrue((hw_dir / "hw_manifest.json").is_file())
            self.assertTrue((hw_dir / "csr.csv").is_file())
            self.assertTrue((hw_dir / "bios.bin").is_file())
            expected_hw_fields = [f.name for f in dataclasses.fields(HardwareConfig)]
            self.assertEqual(list(hw_manifest["hw_config"]), expected_hw_fields)
            self.assertEqual(len(hw_manifest["hw_config"]), len(expected_hw_fields))
            for legacy_key in (
                "feature_mask", "dtype_mask", "onchip_arena_kb",
                "vram_bytes_lo", "vram_bytes_hi", "dma_phys_offset_lo", "dma_phys_offset_hi",
            ):
                self.assertNotIn(legacy_key, hw_manifest["hw_config"])
            self.assertEqual(hw_manifest["hw_config"]["dma_bus_width"], 128)
            self.assertEqual(hw_manifest["hw_config"]["tile_m"], 16)
            self.assertEqual(hw_manifest["dma_mode"], "native")
            self.assertEqual(hw_manifest["jtag_cable"], "digilent_hs2")  # `LITENPU_JTAG_CABLE` of the target.
            self.assertNotIn("sched_debug", hw_manifest)
            self.assertNotIn("sched_debug_macro", hw_manifest)
            self.assertFalse((hw_dir / "litenpu_scheduler_fw.bin").exists())
            roundtrip_hw = load_hw_config_from_dir(hw_dir)
            self.assertEqual(load_hw_config_from_dir(hw_dir / "hw_manifest.json"), roundtrip_hw)
            self.assertEqual(load_hw_config_from_dir(hw_dir / "csr.csv"), roundtrip_hw)

            # Verify `--soc-dir` packaging without deprecated scheduler debug options.
            from litenpu.deploy import build_hw as build_hw_cli
            hw_dir_cli = Path(tmp) / "hw_xc7k70t_cli"
            self.assertEqual(
                build_hw_cli.main([
                    "--soc-dir", str(hw_manifest["soc_dir"]),
                    "--output-dir", str(hw_dir_cli),
                    "--quiet",
                ]),
                0,
            )
            cli_manifest = json.loads((hw_dir_cli / "hw_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue((hw_dir_cli / "csr.csv").is_file())
            self.assertEqual(list(cli_manifest["hw_config"]), expected_hw_fields)
            self.assertEqual(cli_manifest["hw_config"]["tile_m"], 16)
            self.assertNotIn("feature_mask", cli_manifest["hw_config"])
            self.assertNotIn("sched_debug", cli_manifest)
            self.assertFalse((hw_dir_cli / "litenpu_scheduler_fw.bin").exists())

            # 2. File 2 (`deploy/bundle.py`): assemble a board-ready deployment bundle.
            hw_cfg = HardwareConfig(**{
                k: hw_manifest["hw_config"][k]
                for k in (
                    "tile_m", "tile_n", "tile_k", "simd_k", "lanes_n",
                    "dma_bus_width", "num_engines", "features", "onchip_arena_bytes",
                )
            })
            pkg_bytes, x_i8, golden_out = _build_small_gemm_pkg(hw_cfg, seed=909)
            bundle_manifest = create_deployment_bundle(
                output_dir  = bundle_dir,
                hw_dir      = hw_dir,
                models      = [{"name": "gemm_demo", "pkg_bytes": pkg_bytes}],
                jobs        = [
                    {"model": "gemm_demo", "input": x_i8.reshape(-1).tobytes(), "run_name": "gemm_demo", "label": int(golden_out.reshape(-1).argmax())},
                    {"model": "gemm_demo", "input": x_i8.reshape(-1).tobytes(), "run_name": "gemm_demo_k16", "max_k_chunk": 16},
                ],
                print_hints = False,
            )
            self.assertTrue((bundle_dir / "bios.bin").is_file())
            self.assertTrue((bundle_dir / "csr.csv").is_file())
            self.assertTrue((bundle_dir / "payload.bin").is_file())
            self.assertTrue((bundle_dir / "bundle_manifest.json").is_file())
            self.assertTrue((bundle_dir / "models" / "gemm_demo.pkg.bin").is_file())
            for legacy_name in ("boot.bin", "job_table.bin", "boot.json", "litenpu_scheduler_fw.bin"):
                self.assertFalse((bundle_dir / legacy_name).exists(), legacy_name)
            self.assertEqual(bundle_manifest["files"]["payload"], "payload.bin")
            self.assertEqual(bundle_manifest["files"]["bios"], "bios.bin")
            self.assertNotIn("firmware", bundle_manifest["files"])
            self.assertNotIn("job_table", bundle_manifest["files"])
            self.assertNotIn("boot_json", bundle_manifest["files"])
            self.assertEqual(list(bundle_manifest["hw_config"]), expected_hw_fields)
            self.assertEqual(len(bundle_manifest["hw_config"]), len(expected_hw_fields))
            for legacy_key in ("feature_mask", "dtype_mask", "onchip_arena_kb"):
                self.assertNotIn(legacy_key, bundle_manifest["hw_config"])
            self.assertEqual(load_hw_config_from_dir(bundle_dir), roundtrip_hw)
            # Input deduplication: both jobs share the exact same input_addr in payload.bin.
            self.assertEqual(bundle_manifest["jobs"][0]["input_addr"], bundle_manifest["jobs"][1]["input_addr"])
            self.assertNotEqual(bundle_manifest["jobs"][0]["output_addr"], bundle_manifest["jobs"][1]["output_addr"])

            # 3. File 3 (`bench/run_hw_test.py`): verify golden reconstruction, caps validation & summary formatting.
            from litenpu.bench.run_hw_test import (
                build_golden_records_from_bundle,
                format_perf_summary_table,
                verify_hw_caps_against_manifest,
            )
            models_meta, exp_records = build_golden_records_from_bundle(bundle_dir, bundle_manifest)
            self.assertEqual(len(exp_records), 2)
            np.testing.assert_array_equal(exp_records[0]["expected_i8"], golden_out.reshape(-1))

            fake_hw_caps = {
                "rc": 0,
                "tile_m": 16, "tile_n": 16, "tile_k": 16,
                "simd_k": 8, "lanes_n": 8, "dma_bytes": 16,
            }
            self.assertEqual(verify_hw_caps_against_manifest(fake_hw_caps, bundle_manifest), [])
            self.assertTrue(
                verify_hw_caps_against_manifest(dict(fake_hw_caps, tile_m=8), bundle_manifest)
            )
            full_hw_caps = {
                **fake_hw_caps,
                "feature_mask":      int(roundtrip_hw.feature_mask),
                "dtype_mask":        int(roundtrip_hw.dtype_mask),
                "onchip_arena_bytes": int(roundtrip_hw.onchip_arena_bytes),
            }
            self.assertEqual(verify_hw_caps_against_manifest(full_hw_caps, bundle_manifest), [])
            feature_issues = verify_hw_caps_against_manifest(
                dict(full_hw_caps, feature_mask=int(roundtrip_hw.feature_mask) ^ 1), bundle_manifest
            )
            self.assertTrue(any("feature_mask" in m for m in feature_issues), feature_issues)
            dtype_issues = verify_hw_caps_against_manifest(
                dict(full_hw_caps, dtype_mask=int(roundtrip_hw.dtype_mask) ^ 1), bundle_manifest
            )
            self.assertTrue(any("dtype_mask" in m for m in dtype_issues), dtype_issues)
            # Legacy capability manifests with `feature_mask`/`dtype_mask` remain supported.
            legacy_caps_manifest = {
                "hw_config": {
                    "feature_mask": int(roundtrip_hw.feature_mask),
                    "dtype_mask":   int(roundtrip_hw.dtype_mask),
                }
            }
            self.assertEqual(verify_hw_caps_against_manifest(full_hw_caps, legacy_caps_manifest), [])
            self.assertTrue(any(
                "feature_mask" in m
                for m in verify_hw_caps_against_manifest(
                    dict(full_hw_caps, feature_mask=int(roundtrip_hw.feature_mask) ^ 1),
                    legacy_caps_manifest,
                )
            ))
            self.assertTrue(any(
                "dtype_mask" in m
                for m in verify_hw_caps_against_manifest(
                    dict(full_hw_caps, dtype_mask=int(roundtrip_hw.dtype_mask) ^ 1),
                    legacy_caps_manifest,
                )
            ))
            table_txt = format_perf_summary_table({
                "sys_clk_hz": 100_000_000,
                "model_runs": {
                    "gemm_demo": {
                        "samples": 1,
                        "mismatches": 0,
                        "checked_bytes": int(golden_out.size),
                        "e2e_latency_ms": 0.01,
                        "hw_tile_time_ms": 0.005,
                        "cpu_overhead_pct": 10.0,
                        "hw_stall_pct": 5.0,
                        "hw_padded_gops": 1.0,
                        "hw_logical_gops": 0.8,
                    }
                },
            })
            self.assertIn("gemm_demo", table_txt)

    def test_03_csr_data_width_guard_and_dma_phys_offset_export(self):
        """Verify 32-bit CSR data-width guard and `LITENPU_DMA_PHYS_OFFSET_LO/HI` export across modes."""
        from litedram.common import LiteDRAMNativePort

        # (a) 8-bit / non-32-bit CSR data width must be rejected at `add_litenpu()` entry.
        bad_soc = SoCMini(_SimPlatform(), clk_freq=int(100e6), bus_data_width=32, csr_data_width=8)
        bad_soc.cd_sys = ClockDomain("sys")
        bad_soc.add_ram("main_ram", origin=0x40000000, size=0x10000)
        with self.assertRaisesRegex(ValueError, r"csr\.data_width == 32.*wptr"):
            add_litenpu(bad_soc, mode="wishbone")

        # (b) NativePort sharing `main_ram` vs device-local VRAM vs >4 GiB offset vs explicit override.
        class _MockCrossbar:
            def get_port(self, mode="read", data_width=128, clock_domain="sys"):
                return LiteDRAMNativePort(
                    mode=mode, address_width=24, data_width=data_width, clock_domain=clock_domain,
                )

        class _MockSDRAM:
            def __init__(self):
                self.crossbar = _MockCrossbar()

        def _make_native_soc(main_ram_origin: int | None = 0x40000000, **kwargs):
            s = SoCMini(_SimPlatform(), clk_freq=int(100e6), bus_data_width=32, csr_data_width=32)
            s.cd_sys = ClockDomain("sys")
            if main_ram_origin is not None:
                s.mem_map["main_ram"] = main_ram_origin
            s.sdram = _MockSDRAM()
            add_litenpu(s, mode="native", **kwargs)
            s.finalize()
            return s

        # Shared `main_ram` at `0x40000000` -> `LO = 0x40000000 (1073741824)`, `HI = 0`.
        soc_shared = _make_native_soc(0x40000000, mem_is_device_local=False)
        self.assertEqual(soc_shared.constants["LITENPU_DMA_PHYS_OFFSET_LO"], 0x40000000)
        self.assertEqual(soc_shared.constants["LITENPU_DMA_PHYS_OFFSET_HI"], 0)
        self.assertEqual(soc_shared.litenpu.cfg.dma_phys_offset, 0x40000000)

        # Shared >4 GiB `main_ram` at `0x0000_0008_4000_0000` -> `LO = 0x40000000`, `HI = 8`, round-tripped via `csr.csv`.
        soc_hi = _make_native_soc(0x0000_0008_4000_0000, mem_is_device_local=False)
        self.assertEqual(soc_hi.constants["LITENPU_DMA_PHYS_OFFSET_LO"], 0x40000000)
        self.assertEqual(soc_hi.constants["LITENPU_DMA_PHYS_OFFSET_HI"], 8)

        # Device-local VRAM (`mem_is_device_local=True`) -> `LO = 0, HI = 0`.
        soc_local = _make_native_soc(0x40000000, mem_is_device_local=True)
        self.assertEqual(soc_local.constants["LITENPU_DMA_PHYS_OFFSET_LO"], 0)
        self.assertEqual(soc_local.constants["LITENPU_DMA_PHYS_OFFSET_HI"], 0)

        # Explicit `dma_phys_offset` override -> honored regardless of mode.
        soc_ovr = _make_native_soc(0x40000000, mem_is_device_local=True, dma_phys_offset=0x0000_0002_9000_0000)
        self.assertEqual(soc_ovr.constants["LITENPU_DMA_PHYS_OFFSET_LO"], 0x90000000)
        self.assertEqual(soc_ovr.constants["LITENPU_DMA_PHYS_OFFSET_HI"], 2)

        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            csv_hi = Path(tmp) / "hi_csr.csv"
            csv_hi.write_text(
                get_csr_csv(csr_regions=soc_hi.csr.regions, constants=soc_hi.constants, mem_regions=soc_hi.bus.regions),
                encoding="utf-8",
            )
            loaded_hi = load_hw_config_from_dir(csv_hi)
            self.assertEqual(loaded_hi.dma_phys_offset, 0x0000_0008_4000_0000)

            # Backward compatibility: legacy `csr.csv` without `litenpu_dma_phys_offset_*` defaults to `0`.
            legacy_lines = [
                ln for ln in csv_hi.read_text(encoding="utf-8").splitlines()
                if "dma_phys_offset" not in ln.lower()
            ]
            csv_legacy = Path(tmp) / "legacy_csr.csv"
            csv_legacy.write_text("\n".join(legacy_lines) + "\n", encoding="utf-8")
            self.assertEqual(load_hw_config_from_dir(csv_legacy).dma_phys_offset, 0)

    def test_03b_info_clock_config_id_and_clock_validation(self):
        """Verify info CSR reset values, direct-default clocks, async config ID & clock validation."""
        from litedram.common import LiteDRAMNativePort

        class _MockCrossbar:
            def get_port(self, mode="read", data_width=128, clock_domain="sys"):
                return LiteDRAMNativePort(
                    mode=mode, address_width=24, data_width=data_width, clock_domain=clock_domain,
                )

        class _MockSDRAM:
            def __init__(self):
                self.crossbar = _MockCrossbar()

        def make_soc(cd_name: str | None = None):
            s = SoCMini(_SimPlatform(), clk_freq=int(100e6), bus_data_width=32, csr_data_width=32)
            s.cd_sys = ClockDomain("sys")
            if cd_name is not None:
                s.clock_domains.cd_npu = ClockDomain(cd_name)
            s.sdram = _MockSDRAM()
            return s

        def csr_reset(csr) -> int:
            rv = csr.status.reset
            return int(getattr(rv, "value", rv))

        cfg_sync = HardwareConfig(features="CORE_BASE")
        wb_rd = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        wb_wr = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        direct = LiteNPUCore(cfg=cfg_sync, wb_rd=wb_rd, wb_wr=wb_wr)
        # Direct construction defaults to unknown clocks (`0` -> CLOCKS_VALID = 0), while the
        # deterministic config fingerprint and MONOTONIC_TELEMETRY flag remain valid.
        self.assertEqual(
            csr_reset(direct.info.hw_info),
            INFO_HW_INFO_MONOTONIC_TELEMETRY |
            INFO_HW_INFO_CONFIG_ID_VALID |
            (INFO_ABI_VERSION << INFO_HW_INFO_ABI_VERSION_SHIFT),
        )
        self.assertEqual(csr_reset(direct.info.sys_clk_hz), 0)
        self.assertEqual(csr_reset(direct.info.npu_clk_hz), 0)
        self.assertEqual(
            csr_reset(direct.info.hw_config_id),
            compute_hw_config_id(cfg_sync, sys_clk_hz=0, npu_clk_hz=0, async_cdc=False),
        )

        soc_async = make_soc("npu")
        core_async = add_litenpu(
            soc_async,
            mode="native",
            features="CORE_BASE",
            clock_domain="npu",
            npu_clk_freq=133_333_333,
        )
        self.assertEqual(
            csr_reset(core_async.info.hw_info),
            INFO_HW_INFO_CLOCKS_VALID |
            INFO_HW_INFO_MONOTONIC_TELEMETRY |
            INFO_HW_INFO_CLOCK_DOMAIN_ASYNC |
            INFO_HW_INFO_CONFIG_ID_VALID |
            (INFO_ABI_VERSION << INFO_HW_INFO_ABI_VERSION_SHIFT),
        )
        self.assertEqual(csr_reset(core_async.info.sys_clk_hz), 100_000_000)
        self.assertEqual(csr_reset(core_async.info.npu_clk_hz), 133_333_333)
        self.assertEqual(
            csr_reset(core_async.info.hw_config_id),
            compute_hw_config_id(
                core_async.cfg, sys_clk_hz=100_000_000, npu_clk_hz=133_333_333, async_cdc=True,
            ),
        )
        self.assertEqual(soc_async.constants["LITENPU_NPU_CLK_FREQ"], 133_333_333)
        self.assertEqual(csr_reset(core_async.info.total_busy_cycles_lo), 0)
        self.assertEqual(csr_reset(core_async.info.total_stall_cycles_hi), 0)

        def csr_roundtrip(soc, core, npu_hz: int) -> dict[str, str]:
            soc.finalize()
            tmp_root = get_build_dir("test_tmp")
            tmp_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=str(tmp_root)) as tmp:
                csv_path = Path(tmp) / "csr.csv"
                csv_text = get_csr_csv(
                    csr_regions = soc.csr.regions,
                    constants   = soc.constants,
                    mem_regions = soc.bus.regions,
                )
                csv_path.write_text(csv_text, encoding="utf-8")
                consts: dict[str, str] = {}
                for row in csv.reader(csv_text.splitlines()):
                    if len(row) >= 3 and row[0] == "constant":
                        consts[row[1].lower()] = row[2]
                self.assertIn("litenpu_w4_dsp_lanes", consts)
                self.assertIn("litenpu_small_ram_style", consts)
                loaded = load_hw_config_from_dir(csv_path)
                self.assertEqual(loaded, core.cfg)
                from litenpu.deploy.transport import parse_soc_metadata
                self.assertEqual(parse_soc_metadata(csv_path.parent)["hw_config"], core.cfg)
                loaded_id = compute_hw_config_id(
                    loaded, sys_clk_hz=100_000_000, npu_clk_hz=npu_hz, async_cdc=True,
                )
                self.assertEqual(
                    loaded_id,
                    compute_hw_config_id(
                        core.cfg, sys_clk_hz=100_000_000, npu_clk_hz=npu_hz, async_cdc=True,
                    ),
                )
                self.assertEqual(loaded_id, csr_reset(core.info.hw_config_id))
                return consts

        auto_consts = csr_roundtrip(soc_async, core_async, 133_333_333)
        self.assertEqual(auto_consts["litenpu_w4_dsp_lanes"], "auto")
        self.assertEqual(auto_consts["litenpu_small_ram_style"], "auto")

        # MIG-target metadata configuration (`w4_dsp_lanes=16`, `small_ram_style="block"`,
        # FULL, 32x32x32, async 200 MHz) must reproduce the silicon `hw_config_id`.
        from litex.soc.interconnect.axi.axi_full import AXIInterface
        soc_mig = make_soc("npu")
        core_mig = add_litenpu(
            soc_mig,
            mode                = "axi",
            m_axi               = AXIInterface(
                data_width=256, address_width=48, addressing="byte",
                id_width=1, version="axi4", clock_domain="npu",
            ),
            mem_is_device_local = True,
            vram_bytes          = 2 * 1024**3,
            phys_addr_width     = 48,
            dma_phys_offset     = 0,
            features            = "FULL",
            tile_m=32, tile_n=32, tile_k=32, simd_k=16, lanes_n=16,
            fifo_depth          = 64,
            onchip_arena_kb     = 128,
            clock_domain        = "npu",
            npu_clk_freq        = 200_000_000,
            w4_dsp_lanes        = 16,
            small_ram_style     = "block",
        )
        mig_consts = csr_roundtrip(soc_mig, core_mig, 200_000_000)
        self.assertEqual(mig_consts["litenpu_w4_dsp_lanes"], "16")
        self.assertEqual(mig_consts["litenpu_small_ram_style"], "block")
        self.assertEqual(soc_mig.constants["LITENPU_W4_DSP_LANES"], 16)
        self.assertEqual(soc_mig.constants["LITENPU_SMALL_RAM_STYLE"], "block")
        self.assertEqual(
            compute_hw_config_id(
                core_mig.cfg, sys_clk_hz=100_000_000, npu_clk_hz=200_000_000, async_cdc=True,
            ),
            0xA8404980,
        )

        # Clock/config validation: sync mismatch, async missing/non-positive/out-of-range, conflict.
        with self.assertRaises(ValueError):
            add_litenpu(make_soc(), mode="native", clock_domain="sys", npu_clk_freq=125e6)
        with self.assertRaises(ValueError):
            add_litenpu(make_soc(), mode="native", clock_domain="sys", sys_clk_hz=50e6)
        with self.assertRaises(ValueError):
            add_litenpu(make_soc("npu"), mode="native", clock_domain="npu")
        with self.assertRaises(ValueError):
            add_litenpu(make_soc("npu"), mode="native", clock_domain="npu", npu_clk_freq=0)
        with self.assertRaises(ValueError):
            add_litenpu(
                make_soc("npu"), mode="native", clock_domain="npu", npu_clk_freq=0x1_0000_0000,
            )
        with self.assertRaises(ValueError):
            add_litenpu(
                make_soc("npu"),
                mode="native",
                clock_domain="npu",
                npu_clk_freq=125e6,
                npu_clk_hz=133_333_333,
            )


if __name__ == "__main__":
    unittest.main()
