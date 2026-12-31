#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 2B (D2B.2a) verification: CMA DTS `--dma-pool-mode` & RISC-V Linux kconfig fragments."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from tools.check_layers import find_absolute_paths_in_text  # noqa: E402

_RISCV_LINUX_DIR = _REPO_ROOT / "deploy" / "riscv_linux"
_CONFIGS_DIR     = _RISCV_LINUX_DIR / "configs"
_GEN_DTS_PATH    = _RISCV_LINUX_DIR / "gen_dts.py"

_TOOL_ENV      = get_tool_env(include_vivado=False)
_HAS_LITEX_DTS = importlib.util.find_spec("litex.tools.litex_json2dts_linux") is not None
_HAS_DTC       = shutil.which("dtc", path=_TOOL_ENV.get("PATH")) is not None

_KCONFIG_SET_RE   = re.compile(r"^(CONFIG_[A-Za-z0-9_]+)=(.+)$")
_KCONFIG_UNSET_RE = re.compile(r"^#\s*(CONFIG_[A-Za-z0-9_]+)\s+is not set\s*$")


def _load_gen_dts():
    spec = importlib.util.spec_from_file_location("d2b_2a_gen_dts_mod", _GEN_DTS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_base_dts(*, extra_reserved_node: str = "") -> str:
    extra_block = f"\n{extra_reserved_node.rstrip()}\n" if extra_reserved_node else ""
    return f"""
/dts-v1/;

/ {{
\tcompatible = "litex,xc7k70t_hyvision_pcie_opt01", "litex,soc";
\t#address-cells = <1>;
\t#size-cells    = <1>;

\tchosen {{
\t\tbootargs = "console=liteuart earlycon=liteuart,0xf0001000";
\t}};

\tmemory: memory@40000000 {{
\t\tdevice_type = "memory";
\t\treg = <0x40000000 0x10000000>;
\t}};

\treserved-memory {{
\t\t#address-cells = <1>;
\t\t#size-cells    = <1>;
\t\tranges;

\t\topensbi@40f00000 {{
\t\t\treg = <0x40f00000 0x80000>;
\t\t}};{extra_block}
\t}};

\tsoc {{
\t\t#address-cells = <1>;
\t\t#size-cells    = <1>;
\t\tcompatible = "simple-bus";
\t\tinterrupt-parent = <&intc0>;
\t\tranges;

\t\tintc0: interrupt-controller@f0c00000 {{
\t\t\tcompatible = "sifive,fu540-c000-plic", "sifive,plic-1.0.0";
\t\t\treg = <0xf0c00000 0x400000>;
\t\t\t#address-cells = <0>;
\t\t\t#interrupt-cells = <1>;
\t\t\tinterrupt-controller;
\t\t}};

\t\tliteuart0: serial@f0001000 {{
\t\t\tcompatible = "litex,liteuart";
\t\t\treg = <0xf0001000 0x100>;
\t\t\tinterrupts = <1>;
\t\t}};
\t}};
}};
"""


def _sample_soc_dict(
    *,
    num_cores: int = 1,
    main_ram_base: int = 0x40000000,
    main_ram_size: int = 0x10000000,
) -> dict:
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
        "litenpu_dma_phys_offset_lo": main_ram_base & 0xFFFFFFFF,
        "litenpu_dma_phys_offset_hi": (main_ram_base >> 32) & 0xFFFFFFFF,
    }
    if num_cores >= 2:
        csr_bases["litenpu1"] = 0xF0003800
        constants["litenpu1_interrupt"] = 3
    return {
        "memories": {
            "opensbi": {"base": main_ram_base + 0x00F00000, "size": 0x80000, "type": "cached+linker"},
            "plic": {"base": 0xF0C00000, "size": 0x400000, "type": "io"},
            "clint": {"base": 0xF0010000, "size": 0x10000, "type": "io"},
            "main_ram": {"base": main_ram_base, "size": main_ram_size, "type": "cached"},
        },
        "csr_bases": csr_bases,
        "constants": constants,
    }


def _extract_litenpu_dma_node(dts: str) -> str:
    m = re.search(r"litenpu_dma:\s*buffer@[0-9a-fA-F]+\s*\{([^}]*)\};", dts, re.DOTALL)
    if m is None:
        raise AssertionError(f"litenpu_dma node not found in DTS:\n{dts}")
    return m.group(0)


def _parse_kconfig_fragment(path: Path) -> dict[str, str]:
    """Parse a Kconfig fragment into `{CONFIG_SYM: value_or_'n'}` while rejecting duplicates."""
    entries: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m_set = _KCONFIG_SET_RE.match(line)
        if m_set is not None:
            sym, val = m_set.group(1), m_set.group(2).strip()
            if sym in entries:
                raise AssertionError(f"Duplicate Kconfig symbol '{sym}' at {path.name}:{lineno}")
            entries[sym] = val
            continue
        m_unset = _KCONFIG_UNSET_RE.match(line)
        if m_unset is not None:
            sym = m_unset.group(1)
            if sym in entries:
                raise AssertionError(f"Duplicate Kconfig symbol '{sym}' at {path.name}:{lineno}")
            entries[sym] = "n"
    return entries


class TestD2B2ACmaDtsAndKconfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("verify_d2b_2a")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir   = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="run_")
        cls._work_root = Path(cls._tmp_dir.name)
        cls._gen_dts   = _load_gen_dts()

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_01_default_matches_carveout_byte_identical(self) -> None:
        base_dts = _sample_base_dts()
        for num_cores in (1, 2):
            for dma_pool_mb in (64, 32):
                soc = _sample_soc_dict(num_cores=num_cores)
                dts_default = self._gen_dts.patch_dts(
                    base_dts,
                    soc,
                    dma_pool_mb=dma_pool_mb,
                    baudrate=115200,
                    initrd_start=0x41000000,
                    initrd_size=0x00400000,
                )
                dts_carveout = self._gen_dts.patch_dts(
                    base_dts,
                    soc,
                    dma_pool_mb=dma_pool_mb,
                    dma_pool_mode="carveout",
                    baudrate=115200,
                    initrd_start=0x41000000,
                    initrd_size=0x00400000,
                )
                self.assertEqual(
                    dts_default.encode("utf-8"),
                    dts_carveout.encode("utf-8"),
                    f"default DTS must be byte-identical to carveout (cores={num_cores}, mb={dma_pool_mb})",
                )
                node = _extract_litenpu_dma_node(dts_default)
                self.assertIn('compatible = "litex,litenpu-dma";', node)
                self.assertIn("no-map;", node)
                self.assertNotIn("shared-dma-pool", node)
                self.assertNotIn("reusable;", node)

        # CLI default vs explicit `--dma-pool-mode carveout` byte-identical check
        self.assertTrue(_HAS_LITEX_DTS, "litex.tools.litex_json2dts_linux is required")
        cli_dir = self._work_root / "cli_carveout"
        cli_dir.mkdir(parents=True, exist_ok=True)
        soc_json = cli_dir / "soc.json"
        soc_json.write_text(json.dumps(_sample_soc_dict(num_cores=2), indent=2), encoding="utf-8")
        dts_def_path = cli_dir / "default.dts"
        dts_carv_path = cli_dir / "carveout.dts"

        subprocess.run(
            [
                sys.executable,
                str(_GEN_DTS_PATH),
                "--soc-json",
                str(soc_json),
                "--out-dts",
                str(dts_def_path),
                "--dma-pool-mb",
                "64",
                "--initrd-start",
                "0x41000000",
                "--initrd-size",
                "0x400000",
            ],
            env=_TOOL_ENV,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(_GEN_DTS_PATH),
                "--soc-json",
                str(soc_json),
                "--out-dts",
                str(dts_carv_path),
                "--dma-pool-mb",
                "64",
                "--dma-pool-mode",
                "carveout",
                "--initrd-start",
                "0x41000000",
                "--initrd-size",
                "0x400000",
            ],
            env=_TOOL_ENV,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(dts_def_path.read_bytes(), dts_carv_path.read_bytes())

    def test_02_cma_mode_emits_shared_dma_pool_reusable_without_no_map(self) -> None:
        base_dts = _sample_base_dts()
        for num_cores in (1, 2):
            soc = _sample_soc_dict(num_cores=num_cores)
            dts_cma = self._gen_dts.patch_dts(
                base_dts,
                soc,
                dma_pool_mb=64,
                dma_pool_mode="cma",
                baudrate=115200,
                initrd_start=0x41000000,
                initrd_size=0x00400000,
            )
            node = _extract_litenpu_dma_node(dts_cma)
            self.assertIn("litenpu_dma: buffer@4c000000", node)
            self.assertIn('compatible = "shared-dma-pool";', node)
            self.assertIn("reg = <0x4c000000 0x04000000>;", node)
            self.assertIn("reusable;", node)
            self.assertNotIn("no-map", node)
            self.assertNotIn("litex,litenpu-dma", node)
            self.assertNotIn("linux,cma-default", node)

            # Preserved NPU node, memory-region phandle, dma-ranges, offset & initrd properties
            self.assertIn("npu: npu@f0003000", dts_cma)
            self.assertIn('compatible = "litex,npu";', dts_cma)
            self.assertIn("memory-region = <&litenpu_dma>;", dts_cma)
            self.assertIn("dma-ranges = <0x00000000 0x40000000 0x10000000>;", dts_cma)
            self.assertIn("litex,dma-phys-offset = <0x0 0x40000000>;", dts_cma)
            self.assertIn("linux,initrd-start = <0x41000000>;", dts_cma)
            self.assertIn("linux,initrd-end = <0x41400000>;", dts_cma)
            if num_cores == 1:
                self.assertIn("interrupts = <2>;", dts_cma)
            else:
                self.assertIn("interrupts = <2 3>;", dts_cma)

        # Idempotent re-patching: cma -> cma, carveout -> cma, cma -> carveout
        soc1 = _sample_soc_dict(num_cores=1)
        dts_cma_1 = self._gen_dts.patch_dts(base_dts, soc1, dma_pool_mode="cma")
        dts_cma_2 = self._gen_dts.patch_dts(dts_cma_1, soc1, dma_pool_mode="cma")
        self.assertEqual(dts_cma_1, dts_cma_2)
        self.assertEqual(dts_cma_2.count("litenpu_dma:"), 1)

        dts_carv = self._gen_dts.patch_dts(base_dts, soc1, dma_pool_mode="carveout")
        dts_carv_to_cma = self._gen_dts.patch_dts(dts_carv, soc1, dma_pool_mode="cma")
        self.assertEqual(dts_carv_to_cma, dts_cma_1)

        dts_cma_to_carv = self._gen_dts.patch_dts(dts_cma_1, soc1, dma_pool_mode="carveout")
        self.assertEqual(dts_cma_to_carv, dts_carv)

    def test_03_cma_mode_cap_alignment_and_ram_variants(self) -> None:
        base_dts = _sample_base_dts()

        # Requesting 128 MiB on 256 MiB RAM clamps to main_ram / 4 (64 MiB)
        dts_clamped_256 = self._gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(main_ram_size=0x10000000),
            dma_pool_mb=128,
            dma_pool_mode="cma",
        )
        self.assertIn("litenpu_dma: buffer@4c000000", dts_clamped_256)
        self.assertIn("reg = <0x4c000000 0x04000000>;", _extract_litenpu_dma_node(dts_clamped_256))

        # 128 MiB RAM with default 64 MiB clamps to 32 MiB
        dts_clamped_128 = self._gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(main_ram_size=0x08000000),
            dma_pool_mb=64,
            dma_pool_mode="cma",
        )
        self.assertIn("litenpu_dma: buffer@46000000", dts_clamped_128)
        self.assertIn("reg = <0x46000000 0x02000000>;", _extract_litenpu_dma_node(dts_clamped_128))

        # 64 MiB RAM with default 64 MiB clamps to 16 MiB
        dts_clamped_64 = self._gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(main_ram_size=0x04000000),
            dma_pool_mb=64,
            dma_pool_mode="cma",
        )
        self.assertIn("litenpu_dma: buffer@43000000", dts_clamped_64)
        self.assertIn("reg = <0x43000000 0x01000000>;", _extract_litenpu_dma_node(dts_clamped_64))

        # 2 GiB RAM (RK-XCKU5P) with default 64 MiB places 64 MiB CMA pool at top (0xbc000000)
        dts_2g = self._gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(main_ram_size=0x80000000),
            dma_pool_mb=64,
            dma_pool_mode="cma",
        )
        self.assertIn("litenpu_dma: buffer@bc000000", dts_2g)
        self.assertIn("reg = <0xbc000000 0x04000000>;", _extract_litenpu_dma_node(dts_2g))

        # Non-4-MiB-multiple request aligns down to Linux 4 MiB CMA pageblock alignment
        dts_align_sz = self._gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(main_ram_size=0x10000000),
            dma_pool_mb=6,
            dma_pool_mode="cma",
        )
        self.assertIn("litenpu_dma: buffer@4fc00000", dts_align_sz)
        self.assertIn("reg = <0x4fc00000 0x00400000>;", _extract_litenpu_dma_node(dts_align_sz))

        # Unaligned main_ram end aligns CMA base down to 4 MiB while staying inside main_ram
        dts_align_base = self._gen_dts.patch_dts(
            base_dts,
            _sample_soc_dict(main_ram_size=0x10200000),
            dma_pool_mb=64,
            dma_pool_mode="cma",
        )
        self.assertIn("litenpu_dma: buffer@4c000000", dts_align_base)
        self.assertIn("reg = <0x4c000000 0x04000000>;", _extract_litenpu_dma_node(dts_align_base))

        # Negative sizing: < 4 MiB or <= 0 in CMA mode must raise ValueError cleanly
        for bad_mb, ram_sz in ((2, 0x10000000), (0, 0x10000000), (-8, 0x10000000), (64, 0x00800000)):
            with self.assertRaises(ValueError, msg=f"expected failure for mb={bad_mb}, ram=0x{ram_sz:x}"):
                self._gen_dts.patch_dts(
                    base_dts,
                    _sample_soc_dict(main_ram_size=ram_sz),
                    dma_pool_mb=bad_mb,
                    dma_pool_mode="cma",
                )

    def test_04_cma_mode_overlap_checks_negative(self) -> None:
        base_dts = _sample_base_dts()
        soc = _sample_soc_dict()

        # Initrd overlapping CMA pool [0x4c000000, 0x50000000) must raise ValueError
        with self.assertRaises(ValueError) as ctx_initrd:
            self._gen_dts.patch_dts(
                base_dts,
                soc,
                dma_pool_mb=64,
                dma_pool_mode="cma",
                initrd_start=0x4B800000,
                initrd_size=0x01000000,
            )
        self.assertIn("overlaps initrd", str(ctx_initrd.exception))

        # Unrelated reserved-memory region overlapping CMA pool must raise ValueError
        extra_rm = (
            "\t\tother_cma: cma@4e000000 {\n"
            '\t\t\tcompatible = "shared-dma-pool";\n'
            "\t\t\treg = <0x4e000000 0x01000000>;\n"
            "\t\t\treusable;\n"
            "\t\t};"
        )
        dts_with_conflict = _sample_base_dts(extra_reserved_node=extra_rm)
        with self.assertRaises(ValueError) as ctx_rm:
            self._gen_dts.patch_dts(
                dts_with_conflict,
                soc,
                dma_pool_mb=64,
                dma_pool_mode="cma",
            )
        self.assertIn("overlaps reserved-memory", str(ctx_rm.exception))

        # Initrd overlapping OpenSBI reserved-memory must still raise ValueError in CMA mode
        with self.assertRaises(ValueError) as ctx_sbi:
            self._gen_dts.patch_dts(
                base_dts,
                soc,
                dma_pool_mb=64,
                dma_pool_mode="cma",
                initrd_start=0x40F00000,
                initrd_size=0x00100000,
            )
        self.assertIn("overlaps reserved-memory", str(ctx_sbi.exception))

    def test_05_invalid_dma_pool_mode_rejected_cleanly(self) -> None:
        base_dts = _sample_base_dts()
        soc = _sample_soc_dict()

        for bad_mode in ("invalid", "", "CMA", "dma-pool", "coherent", "nomap"):
            with self.assertRaises(ValueError, msg=f"patch_dts must reject dma_pool_mode={bad_mode!r}"):
                self._gen_dts.patch_dts(base_dts, soc, dma_pool_mode=bad_mode)

        cli_dir = self._work_root / "cli_invalid"
        cli_dir.mkdir(parents=True, exist_ok=True)
        soc_json = cli_dir / "soc.json"
        soc_json.write_text(json.dumps(soc, indent=2), encoding="utf-8")

        with self.assertRaises(ValueError):
            self._gen_dts.generate_litenpu_dts(
                soc_json_path=soc_json,
                out_dts_path=cli_dir / "out.dts",
                dma_pool_mode="invalid",
            )

        proc = subprocess.run(
            [
                sys.executable,
                str(_GEN_DTS_PATH),
                "--soc-json",
                str(soc_json),
                "--out-dts",
                str(cli_dir / "out.dts"),
                "--dma-pool-mode",
                "invalid",
            ],
            env=_TOOL_ENV,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("invalid choice", proc.stderr)
        self.assertFalse((cli_dir / "out.dts").exists())

    def test_06_cma_cli_and_dtc_roundtrip(self) -> None:
        self.assertTrue(_HAS_LITEX_DTS, "litex.tools.litex_json2dts_linux is required")
        self.assertTrue(_HAS_DTC, "dtc is required")

        out_dir = self._work_root / "cma_dtc"
        out_dir.mkdir(parents=True, exist_ok=True)
        soc_json = out_dir / "soc_2c.json"
        soc_json.write_text(json.dumps(_sample_soc_dict(num_cores=2), indent=2), encoding="utf-8")
        dts_out = out_dir / "rv32_cma.dts"
        dtb_out = out_dir / "rv32_cma.dtb"

        proc = subprocess.run(
            [
                sys.executable,
                str(_GEN_DTS_PATH),
                "--soc-json",
                str(soc_json),
                "--out-dts",
                str(dts_out),
                "--out-dtb",
                str(dtb_out),
                "--dma-pool-mb",
                "64",
                "--dma-pool-mode",
                "cma",
                "--baudrate",
                "115200",
                "--initrd-start",
                "0x41000000",
                "--initrd-size",
                "0x400000",
            ],
            env=_TOOL_ENV,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"gen_dts.py --dma-pool-mode cma failed:\n{proc.stderr}")
        self.assertTrue(dtb_out.is_file() and dtb_out.stat().st_size > 0)

        dtc_bin = shutil.which("dtc", path=_TOOL_ENV.get("PATH")) or "dtc"
        decompiled = subprocess.run(
            [dtc_bin, "-I", "dtb", "-O", "dts", str(dtb_out)],
            env=_TOOL_ENV,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertIn('compatible = "shared-dma-pool";', decompiled)
        self.assertIn("reusable;", decompiled)
        self.assertNotIn("no-map", decompiled)
        self.assertNotIn("litex,litenpu-dma", decompiled)
        self.assertIn('compatible = "litex,npu";', decompiled)
        self.assertIn("memory-region", decompiled)
        self.assertIn("dma-ranges", decompiled)
        self.assertIn("litex,dma-phys-offset", decompiled)

    def test_07_kconfig_fragments_consistency_and_policy(self) -> None:
        base_cfg_path = _CONFIGS_DIR / "linux_rv32_litex.config"
        cma_cfg_path  = _CONFIGS_DIR / "linux_rv32_litex_cma_dmabuf.config"
        self.assertTrue(base_cfg_path.is_file(), f"Missing base kconfig: {base_cfg_path}")
        self.assertTrue(cma_cfg_path.is_file(), f"Missing CMA/dmabuf kconfig fragment: {cma_cfg_path}")

        base_cfg = _parse_kconfig_fragment(base_cfg_path)
        cma_cfg  = _parse_kconfig_fragment(cma_cfg_path)

        # Base carveout config stays backward-compatible and minimal
        for sym in ("CONFIG_ARCH_RV32I", "CONFIG_MMU", "CONFIG_OF", "CONFIG_MODULES", "CONFIG_STRICT_DEVMEM"):
            self.assertEqual(base_cfg.get(sym), "y", f"base config missing {sym}=y")
        self.assertEqual(base_cfg.get("CONFIG_DRM"), "n")
        self.assertNotEqual(base_cfg.get("CONFIG_CMA"), "y")
        self.assertNotEqual(base_cfg.get("CONFIG_UDMABUF"), "y")

        # CMA + dma-buf fragment enables all 5 required D2B.2a kernel options
        required_cma_dmabuf = (
            "CONFIG_CMA",
            "CONFIG_DMA_CMA",
            "CONFIG_OF_RESERVED_MEM",
            "CONFIG_DMA_SHARED_BUFFER",
            "CONFIG_GENERIC_ALLOCATOR",
        )
        for sym in required_cma_dmabuf:
            self.assertEqual(
                cma_cfg.get(sym),
                "y",
                f"{cma_cfg_path.name} must enable {sym}=y",
            )

        # Promptless symbol selectors & zero global CMA waste
        self.assertEqual(cma_cfg.get("CONFIG_SYNC_FILE"), "y")
        self.assertEqual(cma_cfg.get("CONFIG_SRAM"), "y")
        self.assertEqual(cma_cfg.get("CONFIG_CMA_SIZE_MBYTES"), "0")

        # Explicitly disable DRM, V4L2/media, and production UDMABUF in the CMA fragment
        for disabled_sym in ("CONFIG_DRM", "CONFIG_MEDIA_SUPPORT", "CONFIG_VIDEO_DEV", "CONFIG_UDMABUF"):
            self.assertEqual(
                cma_cfg.get(disabled_sym),
                "n",
                f"{cma_cfg_path.name} must keep {disabled_sym} disabled",
            )

        # Policy audit across ALL production config fragments under deploy/riscv_linux/configs/
        forbidden_prefixes = (
            "CONFIG_DRM",
            "CONFIG_MEDIA_SUPPORT",
            "CONFIG_VIDEO_DEV",
            "CONFIG_VIDEO_",
            "CONFIG_V4L_",
            "CONFIG_VIDEOBUF2_",
            "CONFIG_UDMABUF",
        )
        all_fragments = sorted(_CONFIGS_DIR.glob("*.config"))
        self.assertGreaterEqual(len(all_fragments), 2)
        for frag_path in all_fragments:
            parsed = _parse_kconfig_fragment(frag_path)
            for sym, val in parsed.items():
                for pref in forbidden_prefixes:
                    if sym == pref or (pref.endswith("_") and sym.startswith(pref)) or (pref == "CONFIG_DRM" and sym.startswith("CONFIG_DRM_")):
                        self.assertNotIn(
                            val,
                            ("y", "m"),
                            f"Forbidden option {sym}={val} enabled in {frag_path.name}",
                        )

        # Merged base + CMA/dmabuf view satisfies all requirements without breaking RV32IMA constraints
        merged = dict(base_cfg)
        merged.update(cma_cfg)
        for sym in required_cma_dmabuf:
            self.assertEqual(merged.get(sym), "y")
        for rv32_disabled in ("CONFIG_RISCV_ISA_C", "CONFIG_FPU", "CONFIG_SMP", "CONFIG_DRM", "CONFIG_VIDEO_DEV", "CONFIG_UDMABUF"):
            self.assertNotIn(merged.get(rv32_disabled), ("y", "m"))

    def test_08_shell_flags_and_no_hardcoded_absolute_paths(self) -> None:
        build_sh = _RISCV_LINUX_DIR / "build.sh"
        sys_sh   = _RISCV_LINUX_DIR / "build_system_images.sh"

        for sh in (build_sh, sys_sh):
            syn = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, f"bash -n failed for {sh.name}:\n{syn.stderr}")

        help_build = subprocess.run(["bash", str(build_sh), "--help"], capture_output=True, text=True, check=True)
        self.assertIn("--dma-pool-mode", help_build.stdout)

        bad_mode_proc = subprocess.run(
            ["bash", str(build_sh), "--dma-pool-mode", "invalid", "--reuse-soc-dir", str(_RISCV_LINUX_DIR)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_mode_proc.returncode, 0)
        self.assertIn("invalid --dma-pool-mode", bad_mode_proc.stderr)

        help_sys = subprocess.run(["bash", str(sys_sh), "--help"], capture_output=True, text=True, check=True)
        self.assertIn("--enable-cma-dmabuf", help_sys.stdout)

        # Canonical zero-hardcoded-absolute-path audit on new/modified non-baselined files
        for rel in (
            "deploy/riscv_linux/gen_dts.py",
            "deploy/riscv_linux/configs/linux_rv32_litex.config",
            "deploy/riscv_linux/configs/linux_rv32_litex_cma_dmabuf.config",
            "deploy/riscv_linux/README.md",
            "test/test_d2b_2a_cma_dts_kconfig.py",
        ):
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            findings = find_absolute_paths_in_text(text, rel_path=rel)
            self.assertEqual(findings, [], f"Hardcoded absolute paths in {rel}: {findings}")


if __name__ == "__main__":
    unittest.main()
