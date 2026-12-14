#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit U7 Verification Suite: SoC Integration (`soc/`), Target Decoupling & Deployment Pipeline (`deploy/`, `bench/`)."""

import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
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
    LITENPU_ALIGN_BYTES,
    ActType,
    ChannelEpilogue,
    DType,
    HardwareConfig,
    JobDesc,
    JobState,
    LayerDesc,
    LayerFlags,
    OpType,
    SchedDebugLevel,
    align_up,
    get_build_dir,
    load_hw_config_from_dir,
    quantize_multiplier,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.lowering import pack_weights_nhwc_to_tiles
from litenpu.soc import LiteNPUCore, add_litenpu
from test.test_runtime_u6 import _assemble_pkg


_LITENPU_DIR = Path(__file__).resolve().parent.parent
_TARGET_PATH = _LITENPU_DIR / "targets" / "xc7k70t_litenpu_baremetal.py"
_LITEX_BOARDS_SPEC = importlib.util.find_spec("litex_boards")
_SCRIPTS_DIR = (
    Path(_LITEX_BOARDS_SPEC.origin).resolve().parent.parent / ".github" / "scripts"
    if _LITEX_BOARDS_SPEC and _LITEX_BOARDS_SPEC.origin
    else None
)


def _target_module_stems() -> set[str]:
    """Module names of all board target scripts (`targets/*.py` without `__init__`)."""
    return {p.stem for p in (_LITENPU_DIR / "targets").glob("*.py") if p.name != "__init__.py"}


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
    rng    = np.random.default_rng(seed)
    in_zp  = -24
    out_zp = 7
    m, n, k = hw_cfg.tile_m * 2, hw_cfg.tile_n * 2, hw_cfg.tile_k * 2
    w_i8   = rng.integers(-64, 64, size=(n, k), dtype=np.int8)
    b_i32  = rng.integers(-2000, 2000, size=(n,), dtype=np.int32)
    w_packed, n_pad, k_pad = pack_weights_nhwc_to_tiles(w_i8, hw_cfg.tile_n, hw_cfg.tile_k, hw_cfg.simd_k)
    w_blob = w_packed.tobytes()
    w_blob += b"\x00" * (align_up(len(w_blob), LITENPU_ALIGN_BYTES) - len(w_blob))

    eff_b = b_i32 - in_zp * w_i8.astype(np.int32).sum(axis=1)
    mult_arr, rsh_arr = quantize_multiplier(rng.uniform(0.003, 0.03, size=(n,)))
    epi_blob = b"".join(
        ChannelEpilogue(int(eff_b[i]), int(mult_arr[i]), int(rsh_arr[i])).pack()
        for i in range(n)
    )
    epi_blob += b"\x00" * (align_up(len(epi_blob), LITENPU_ALIGN_BYTES) - len(epi_blob))

    in_bytes  = m * k
    out_bytes = m * n
    out_off   = align_up(in_bytes, LITENPU_ALIGN_BYTES)
    arena_sz  = align_up(out_off + out_bytes, LITENPU_ALIGN_BYTES)

    layer = LayerDesc(
        op_type          = int(OpType.GEMM),
        act_type         = int(ActType.RELU),
        flags            = int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
        in_h             = m, in_w=1, in_c=k,
        out_h            = m, out_w=1, out_c=n,
        m_padded         = m, n_padded=n_pad, k_padded=k_pad,
        in_arena_off     = 0,
        out_arena_off    = out_off,
        weight_pkg_off   = 0,
        epilogue_pkg_off = 0,
        clamp_min        = out_zp,
        clamp_max        = 127,
        in_zp            = in_zp,
        out_zp           = out_zp,
    )
    pkg_bytes = _assemble_pkg(
        layers        = [layer],
        weights_blob  = w_blob,
        epilogue_blob = epi_blob,
        arena_bytes   = arena_sz,
        input_offset  = 0,
        input_bytes   = in_bytes,
        output_offset = out_off,
        output_bytes  = out_bytes,
        input_zp      = in_zp,
        output_zp     = out_zp,
        hw_cfg        = hw_cfg,
    )
    x_i8       = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
    golden_out = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg).run(x_i8).reshape(m, n)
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

    def test_01_wishbone_soc_auto_mode_and_migen_sim_bit_exact(self):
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
            self.assertEqual((yield from csr_rd(0x00)), hw_cfg.hw_caps_word0)
            self.assertEqual((yield from csr_rd(0x04)), hw_cfg.hw_caps_word1)
            self.assertEqual((yield from csr_rd(0x08)), hw_cfg.dtype_mask)
            self.assertEqual((yield from csr_rd(0x40)), hw_cfg.feature_mask)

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

        run_simulation(soc, tb())

    def test_02_decoupled_build_hw_bundle_and_bench_pipeline(self):
        """Verify File 1 (`build_hw.py`) -> File 2 (`bundle.py`) -> File 3 (`run_hw_test.py`) pipeline."""
        from litenpu.bench.run_hw_test import (
            build_golden_records_from_bundle,
            format_perf_summary_table,
            summarize_batch_results,
            verify_hw_caps_against_manifest,
        )
        from litenpu.deploy.build_hw import build_board_hardware
        from litenpu.deploy.bundle import create_deployment_bundle
        from litenpu.deploy.transport import load_boot_json_segments, parse_scheduler_serial_log

        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            hw_dir     = Path(tmp) / "hw_xc7k70t"
            bundle_dir = Path(tmp) / "bundle_gemm"

            # 1. File 1 (`deploy/build_hw.py`): Elaborate XC7K70T SoC + BIOS + RV32 scheduler FW.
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
            self.assertTrue((hw_dir / "litenpu_scheduler_fw.bin").is_file())
            self.assertEqual(hw_manifest["hw_config"]["dma_bus_width"], 128)
            self.assertEqual(hw_manifest["hw_config"]["tile_m"], 16)
            self.assertEqual(hw_manifest["dma_mode"], "native")
            self.assertEqual(hw_manifest["jtag_cable"], "digilent_hs2")  # `LITENPU_JTAG_CABLE` of the target.
            self.assertEqual(hw_manifest["sched_debug"], int(SchedDebugLevel.INFO))
            self.assertEqual(hw_manifest["sched_debug_macro"], "LITENPU_SCHED_DEBUG_INFO")

            fw_d1_bytes = (hw_dir / "litenpu_scheduler_fw.bin").read_bytes()
            self.assertIn(b"[LITENPU_SCHED_BOOT]", fw_d1_bytes)
            self.assertIn(b"[SCHED] stage=", fw_d1_bytes)

            # Verify `--sched-debug 0` / `silent` and `--sched-debug profile` / `2` CLI builds via `--soc-dir`.
            from litenpu.deploy import build_hw as build_hw_cli
            hw_dir_d0 = Path(tmp) / "hw_xc7k70t_silent"
            hw_dir_d2 = Path(tmp) / "hw_xc7k70t_profile"
            self.assertEqual(
                build_hw_cli.main([
                    "--soc-dir", str(hw_manifest["soc_dir"]),
                    "--output-dir", str(hw_dir_d0),
                    "--sched-debug", "0",
                    "--quiet",
                ]),
                0,
            )
            self.assertEqual(
                build_hw_cli.main([
                    "--soc-dir", str(hw_manifest["soc_dir"]),
                    "--output-dir", str(hw_dir_d2),
                    "--sched-debug", "profile",
                    "--quiet",
                ]),
                0,
            )
            d0_manifest = json.loads((hw_dir_d0 / "hw_manifest.json").read_text(encoding="utf-8"))
            d2_manifest = json.loads((hw_dir_d2 / "hw_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(d0_manifest["sched_debug"], int(SchedDebugLevel.SILENT))
            self.assertEqual(d0_manifest["sched_debug_macro"], "LITENPU_SCHED_DEBUG_SILENT")
            self.assertEqual(d2_manifest["sched_debug"], int(SchedDebugLevel.PROFILE))
            self.assertEqual(d2_manifest["sched_debug_macro"], "LITENPU_SCHED_DEBUG_PROFILE")

            fw_d0_bytes = (hw_dir_d0 / "litenpu_scheduler_fw.bin").read_bytes()
            fw_d2_bytes = (hw_dir_d2 / "litenpu_scheduler_fw.bin").read_bytes()
            self.assertNotIn(b"[LITENPU_SCHED_BOOT]", fw_d0_bytes)
            self.assertNotIn(b"[SCHED]", fw_d0_bytes)
            self.assertLess(len(fw_d0_bytes), len(fw_d1_bytes))
            self.assertIn(b"layer[%u] op=%s", fw_d2_bytes)

            # Verify g_sched symbol in scheduler ELF sits in main_ram and is 64B-aligned.
            nm_bin = shutil.which("riscv64-unknown-elf-nm")
            if not nm_bin:
                self.skipTest("riscv64-unknown-elf-nm not found in PATH")
            nm_out = subprocess.check_output(
                [nm_bin, hw_manifest["files"]["scheduler_fw_elf"]],
                text=True,
            )
            g_sched_addr = None
            for line in nm_out.splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[2] == "g_sched":
                    g_sched_addr = int(parts[0], 16)
            self.assertIsNotNone(g_sched_addr)
            self.assertGreaterEqual(g_sched_addr, 0x40000000)
            self.assertEqual(g_sched_addr % 64, 0)

            # 2. File 2 (`deploy/bundle.py`): Assemble a board-ready deployment bundle.
            hw_cfg = HardwareConfig(**{
                k: hw_manifest["hw_config"][k]
                for k in ("tile_m", "tile_n", "tile_k", "simd_k", "lanes_n", "dma_bus_width", "num_engines")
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
            self.assertTrue((bundle_dir / "boot.bin").is_file())
            self.assertTrue((bundle_dir / "bios.bin").is_file())
            self.assertTrue((bundle_dir / "job_table.bin").is_file())
            self.assertTrue((bundle_dir / "payload.bin").is_file())
            self.assertTrue((bundle_dir / "models" / "gemm_demo.pkg.bin").is_file())

            boot_json_path = bundle_dir / "boot.json"
            self.assertLess(boot_json_path.stat().st_size, 1024)
            boot_json_obj = json.loads(boot_json_path.read_text(encoding="utf-8"))
            self.assertNotIn("addr", boot_json_obj)
            self.assertEqual(boot_json_obj["bootargs"]["addr"], "0x40000000")
            segs, boot_addr = load_boot_json_segments(boot_json_path)
            self.assertEqual(boot_addr, 0x40000000)
            self.assertEqual(len(segs), 3)  # job_table.bin, payload.bin, boot.bin
            # Input deduplication: both jobs share the exact same input_addr in payload.bin!
            self.assertEqual(bundle_manifest["jobs"][0]["input_addr"], bundle_manifest["jobs"][1]["input_addr"])
            self.assertNotEqual(bundle_manifest["jobs"][0]["output_addr"], bundle_manifest["jobs"][1]["output_addr"])

            # 3. File 3 (`bench/run_hw_test.py`): Verify golden reconstruction, serial log parser & telemetry.
            models_meta, exp_records = build_golden_records_from_bundle(bundle_dir, bundle_manifest)
            self.assertEqual(len(exp_records), 2)
            np.testing.assert_array_equal(exp_records[0]["expected_i8"], golden_out.reshape(-1))

            fake_serial = (
                "\x1b[0m[LITENPU_SCHED_BOOT]\r\n"
                '[HW_CAPS] {"rc":0,"tile_m":16,"tile_n":16,"tile_k":16,"simd_k":8,"lanes_n":8,"dma_bytes":16}\r\n'
                "[SCHED] stage=ATTACH table=0x40040000 cap=64 pending=2 done=0 fail=0 arena=0x40080000(524288B)\r\n"
                '[LITENPU_SCHED_READY] {"table_base":"0x40040000","capacity":64,"pending":2,"debug":1}\r\n'
                "[SCHED] stage=DISPATCH job=1 slot=0 prio=0 seq=0 pkg=0x40100000 pending=2\r\n"
                "[SCHED] stage=DONE job=1 slot=0 rc=0(OK) done=1/2 (total_ok=1 fail=0 cancel=0 rem=1) | cyc: e2e=1500 hw=1000(66.7%) | bound=HW_COMPUTE\r\n"
            )
            parsed = parse_scheduler_serial_log(fake_serial)
            self.assertTrue(parsed["boot_seen"])
            self.assertEqual(parsed["sched_stages"], ["ATTACH", "DISPATCH", "DONE"])
            self.assertEqual(verify_hw_caps_against_manifest(parsed["hw_caps"], bundle_manifest), [])

            fake_slots = [
                JobDesc(job_id=1, state=int(JobState.DONE), result_rc=0, cpu_cycles=1500, hw_cycles=1000, hw_stall_cycles=120),
                JobDesc(job_id=2, state=int(JobState.DONE), result_rc=0, cpu_cycles=1700, hw_cycles=1150, hw_stall_cycles=150),
            ]
            outputs_by_job = {
                1: exp_records[0]["expected_i8"].copy(),
                2: exp_records[1]["expected_i8"].copy(),
            }
            ok, checked, mism, runs = summarize_batch_results(
                fake_slots, outputs_by_job, exp_records, models_meta, 100_000_000
            )
            self.assertTrue(ok)
            self.assertEqual(mism, 0)
            self.assertEqual(checked, 2 * golden_out.size)
            table_txt = format_perf_summary_table({"sys_clk_hz": 100_000_000, "model_runs": runs})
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


if __name__ == "__main__":
    unittest.main()
