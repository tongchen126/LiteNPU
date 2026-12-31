#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Offline checks for `deploy/pcie_reload.sh` and `deploy/pcie_linux/build.sh` safety logic.

Every `pcie_reload.sh` run is `--dry-run` against a fixture sysfs tree (`LITENPU_SYSFS_PCI_ROOT`), except
the "no cable" error path, which fails during argument resolution before any side effect and is still
fully sandboxed (fixture sysfs + mock `lspci`/`openFPGALoader` first on `PATH`). No JTAG / PCI access.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from litenpu.common import get_build_dir

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RELOAD_SH = _REPO_ROOT / "deploy" / "pcie_reload.sh"
_BUILD_SH  = _REPO_ROOT / "deploy" / "pcie_linux" / "build.sh"

_BASH = shutil.which("bash")


def _write_exe(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


@unittest.skipIf(_BASH is None, "bash not available")
class PcieReloadScriptTests(unittest.TestCase):
    """`deploy/pcie_reload.sh` BDF predicate and JTAG cable resolution."""

    @classmethod
    def setUpClass(cls) -> None:
        base = get_build_dir("impl_scripts")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(prefix="pcie_reload_", dir=str(base))
        cls.root = Path(cls._tmp.name)

        # Mock `lspci`: no endpoint enumerated (explicit-BDF paths never call it; detection returns nothing).
        cls.bin_dir = cls.root / "bin"
        cls.bin_dir.mkdir()
        _write_exe(cls.bin_dir / "lspci", "#!/usr/bin/env bash\nexit 0\n")
        # Sentinel `openFPGALoader`: must never be invoked by these tests.
        cls.loader_log = cls.root / "openFPGALoader.invoked"
        _write_exe(
            cls.bin_dir / "openFPGALoader",
            f"#!/usr/bin/env bash\necho \"$@\" >> '{cls.loader_log}'\nexit 0\n",
        )

        # Fixture sysfs tree: <root>/sys/bus/pci/devices/<bdf>/{vendor,class}.
        cls.sysfs = cls.root / "sys" / "bus" / "pci" / "devices"
        cls.sysfs.mkdir(parents=True)
        for bdf, vendor, klass in (
            ("0000:03:00.0", "0x10ee", "0x058000"),   # Xilinx memory-controller-class endpoint
            ("0000:00:03.1", "0x10ee", "0x060400"),   # Xilinx-vendor PCI bridge (must be rejected)
            ("0000:01:00.0", "0x144d", "0x010802"),   # Samsung NVMe SSD (must be rejected)
        ):
            d = cls.sysfs / bdf
            d.mkdir()
            (d / "vendor").write_text(vendor + "\n", encoding="utf-8")
            (d / "class").write_text(klass + "\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        if self.loader_log.exists():
            self.loader_log.unlink()

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PATH"] = f"{self.bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env["LITENPU_SYSFS_PCI_ROOT"] = str(self.sysfs)
        return env

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [_BASH, str(_RELOAD_SH), *args],
            env=self._env(), capture_output=True, text=True, check=False, timeout=60,
        )

    def _make_bitstream(self, name: str, *, parent: bool = False) -> Path:
        """Create `<root>/<name>/[sub/]fpga.bit`; returns the bitstream path."""
        d = self.root / name
        if parent:
            d = d / "gateware"
        d.mkdir(parents=True, exist_ok=True)
        bit = d / "fpga.bit"
        bit.write_bytes(b"\x00")
        return bit

    # BDF predicate --------------------------------------------------------------------------------

    def test_syntax(self) -> None:
        proc = subprocess.run([_BASH, "-n", str(_RELOAD_SH)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_empty_bdf_is_error_not_autodetect(self) -> None:
        for args in (["--bdf="], ["--bdf", ""]):
            with self.subTest(args=args):
                proc = self._run("--dry-run", *args)
                self.assertNotEqual(proc.returncode, 0, proc.stdout)
                self.assertIn("--bdf", proc.stderr)
                self.assertNotIn("Target BDF", proc.stdout)

    def test_bridge_class_bdf_rejected(self) -> None:
        proc = self._run("--dry-run", "--bdf", "0000:00:03.1")
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("not a Xilinx PCIe endpoint", proc.stderr)
        self.assertIn("0x060400", proc.stderr)
        self.assertNotIn("Target BDF", proc.stdout)

    def test_non_xilinx_vendor_rejected(self) -> None:
        proc = self._run("--dry-run", "--bdf", "01:00.0")
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("not a Xilinx PCIe endpoint", proc.stderr)
        self.assertIn("0x144d", proc.stderr)

    def test_force_accepts_non_endpoint(self) -> None:
        for bdf in ("0000:00:03.1", "0000:01:00.0"):
            with self.subTest(bdf=bdf):
                proc = self._run("--dry-run", "--force", "--bdf", bdf)
                self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
                self.assertIn(f"Target BDF: {bdf}", proc.stdout)
                self.assertIn("--force", proc.stderr)

    def test_xilinx_endpoint_accepted(self) -> None:
        proc = self._run("--dry-run", "--bdf", "03:00.0")
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("Target BDF: 0000:03:00.0", proc.stdout)
        self.assertIn(f"{self.sysfs}/0000:03:00.0/remove", proc.stdout)

    def test_nonexistent_bdf_allowed_in_dry_run(self) -> None:
        proc = self._run("--dry-run", "--bdf", "0000:1f:00.0")
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("Target BDF: 0000:1f:00.0", proc.stdout)

    def test_invalid_bdf_format_rejected(self) -> None:
        proc = self._run("--dry-run", "--bdf", "not-a-bdf")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Invalid --bdf", proc.stderr)

    def test_dry_run_final_line_has_no_literal_detected_bdf(self) -> None:
        proc = self._run("--dry-run", "--bdf", "03:00.0", "--cable", "mycable")
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertNotIn("DETECTED_BDF", proc.stdout)
        self.assertIn('lspci -vv -s "0000:03:00.0"', proc.stdout)
        self.assertFalse(self.loader_log.exists(), "dry-run must not invoke openFPGALoader")

    # JTAG cable resolution ------------------------------------------------------------------------

    def test_cable_from_hw_manifest(self) -> None:
        bit = self._make_bitstream("cable_hw_manifest")
        (bit.parent / "hw_manifest.json").write_text(json.dumps({"jtag_cable": "ft2232"}), encoding="utf-8")
        proc = self._run("--dry-run", "--bitstream", str(bit), "--bdf", "03:00.0")
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("JTAG Cable: ft2232", proc.stdout)
        self.assertIn('openFPGALoader -c "ft2232"', proc.stdout)

    def test_cable_from_bundle_manifest_in_parent_dir(self) -> None:
        bit = self._make_bitstream("cable_bundle_manifest", parent=True)
        (bit.parent.parent / "bundle_manifest.json").write_text(
            json.dumps({"jtag_cable": "digilent_hs2"}), encoding="utf-8")
        proc = self._run("--dry-run", "--bitstream", str(bit), "--bdf", "03:00.0")
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("JTAG Cable: digilent_hs2", proc.stdout)

    def test_cable_from_csr_csv(self) -> None:
        bit = self._make_bitstream("cable_csr_csv", parent=True)
        (bit.parent.parent / "csr.csv").write_text(
            "csr_base,ctrl,0xf0000000,,\n"
            "constant,litenpu_tile_m,16,,\n"
            "constant,litenpu_jtag_cable,ft2232,,\n",
            encoding="utf-8",
        )
        proc = self._run("--dry-run", "--bitstream", str(bit), "--bdf", "03:00.0")
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("JTAG Cable: ft2232", proc.stdout)

    def test_explicit_cable_wins_over_metadata(self) -> None:
        bit = self._make_bitstream("cable_explicit")
        (bit.parent / "hw_manifest.json").write_text(json.dumps({"jtag_cable": "ft2232"}), encoding="utf-8")
        for cable_args in (["--cable", "usb_blaster"], ["--cable=usb_blaster"]):
            with self.subTest(cable_args=cable_args):
                proc = self._run("--dry-run", "--bitstream", str(bit), "--bdf", "03:00.0", *cable_args)
                self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
                self.assertIn("JTAG Cable: usb_blaster", proc.stdout)
                self.assertNotIn("ft2232", proc.stdout)

    def test_empty_cable_is_error(self) -> None:
        proc = self._run("--dry-run", "--cable=")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--cable", proc.stderr)

    def test_missing_cable_dry_run_warns_with_placeholder(self) -> None:
        bit = self._make_bitstream("cable_missing_dry")
        proc = self._run("--dry-run", "--bitstream", str(bit), "--bdf", "03:00.0")
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("Warning", proc.stderr)
        self.assertIn("--cable", proc.stderr)
        self.assertIn("JTAG Cable: <jtag-cable>", proc.stdout)

    def test_missing_cable_real_run_errors_before_any_side_effect(self) -> None:
        """No `--cable` and no metadata: fail in argument resolution (fixture sysfs + sentinel loader)."""
        bit = self._make_bitstream("cable_missing_real")
        proc = self._run("--bitstream", str(bit), "--bdf", "03:00.0")
        self.assertNotEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("pass --cable", proc.stderr)
        self.assertNotIn("Target BDF", proc.stdout)
        self.assertNotIn("[PCIE-RELOAD]", proc.stdout)
        self.assertFalse(self.loader_log.exists(), "openFPGALoader must not be reached")
        self.assertFalse((self.sysfs / "0000:03:00.0" / "remove").exists(), "device must not be removed")
        self.assertFalse((self.sysfs.parent / "rescan").exists(), "rescan must not be triggered")


@unittest.skipIf(_BASH is None, "bash not available")
class PcieLinuxBuildKmodDecisionTests(unittest.TestCase):
    """`deploy/pcie_linux/build.sh::kmod_build_decision` picks native/cross-build/cross-skip from the compiler."""

    @classmethod
    def setUpClass(cls) -> None:
        base = get_build_dir("impl_scripts")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(prefix="pcie_build_", dir=str(base))
        cls.root = Path(cls._tmp.name)
        cls.bin_dir = cls.root / "bin"
        cls.bin_dir.mkdir()
        host = subprocess.run(["uname", "-m"], capture_output=True, text=True, check=True).stdout.strip()
        cls.host_arch = {"arm64": "aarch64", "amd64": "x86_64"}.get(host, host)
        # A cross compiler guaranteed to differ from the host architecture.
        cls.cross_arch = "aarch64" if cls.host_arch != "aarch64" else "x86_64"
        _write_exe(
            cls.bin_dir / "fake-cross-gcc",
            f"#!/usr/bin/env bash\n[[ \"$1\" == -dumpmachine ]] && echo {cls.cross_arch}-linux-gnu\n",
        )
        _write_exe(
            cls.bin_dir / "fake-native-gcc",
            f"#!/usr/bin/env bash\n[[ \"$1\" == -dumpmachine ]] && echo {cls.host_arch}-linux-gnu\n",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _decide(self, cc: str, **env_over: str) -> str:
        env = {k: v for k, v in os.environ.items()
               if k not in ("KDIR", "ARCH", "CROSS_COMPILE", "CROSS_CC", "CC")}
        env["PATH"] = f"{self.bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env.update(env_over)
        proc = subprocess.run(
            [_BASH, "-c", f'source "{_BUILD_SH}" && kmod_build_decision "$1"', "_", cc],
            env=env, capture_output=True, text=True, check=False, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        return proc.stdout.strip()

    def test_syntax(self) -> None:
        proc = subprocess.run([_BASH, "-n", str(_BUILD_SH)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cross_compiler_without_kernel_setup_skips(self) -> None:
        self.assertEqual(self._decide("fake-cross-gcc"), "cross-skip")
        # Via CC (not CROSS_CC) the compiler is still detected as cross.
        self.assertEqual(self._decide("fake-cross-gcc", CC="fake-cross-gcc"), "cross-skip")

    def test_cross_compiler_with_partial_kernel_setup_skips(self) -> None:
        # Previously any one of KDIR/ARCH/CROSS_COMPILE bypassed the guard.
        for env in ({"KDIR": "/k"}, {"ARCH": "arm64"}, {"CROSS_COMPILE": "aarch64-linux-gnu-"},
                    {"ARCH": "arm64", "CROSS_COMPILE": "aarch64-linux-gnu-"}):
            with self.subTest(env=env):
                self.assertEqual(self._decide("fake-cross-gcc", **env), "cross-skip")

    def test_cross_compiler_with_full_kernel_setup_builds(self) -> None:
        self.assertEqual(self._decide("fake-cross-gcc", KDIR="/k", ARCH="arm64"), "cross-build")
        self.assertEqual(
            self._decide("fake-cross-gcc", KDIR="/k", CROSS_COMPILE="aarch64-linux-gnu-"), "cross-build")

    def test_native_compiler_is_unchanged(self) -> None:
        self.assertEqual(self._decide("fake-native-gcc"), "native")
        self.assertEqual(self._decide("fake-native-gcc", KDIR="/k"), "native")
        self.assertEqual(self._decide("fake-native-gcc", CROSS_CC="fake-native-gcc"), "native")

    def test_arch_aliases_normalized(self) -> None:
        # arm64 / amd64 spellings from `-dumpmachine` or `uname -m` must compare equal to aarch64 / x86_64.
        alias = "arm64" if self.host_arch == "aarch64" else "amd64" if self.host_arch == "x86_64" else None
        if alias is None:
            self.skipTest(f"no alias for host arch {self.host_arch}")
        _write_exe(
            self.bin_dir / "fake-alias-gcc",
            f"#!/usr/bin/env bash\n[[ \"$1\" == -dumpmachine ]] && echo {alias}-linux-gnu\n",
        )
        self.assertEqual(self._decide("fake-alias-gcc"), "native")

    def test_sourcing_has_no_side_effects(self) -> None:
        """Sourcing `build.sh` must only define helpers (no build, no arg parsing, no output)."""
        proc = subprocess.run(
            [_BASH, "-c", f'source "{_BUILD_SH}"; declare -F kmod_build_decision >/dev/null'],
            capture_output=True, text=True, check=False, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")


if __name__ == "__main__":
    unittest.main()
