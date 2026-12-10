#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

from pathlib import Path
from setuptools import setup

setup(
    name                          = "litenpu",
    version                       = "0.2.0",
    description                   = "ONNX neural network deployment framework for LiteX FPGA SoCs",
    long_description              = Path("README.md").read_text(encoding="utf-8"),
    long_description_content_type = "text/markdown",
    license                       = "BSD-2-Clause",
    python_requires               = "~=3.10",
    install_requires              = [
        "migen",
        "litex",
        "numpy",
        "onnx",
        "onnxruntime",
    ],
    extras_require                = {
        "doc": ["python-docx"],
    },
    package_dir                   = {"litenpu": "."},
    packages                      = [
        "litenpu",
        "litenpu.compiler",
        "litenpu.compiler.onnx_frontend",
        "litenpu.core",
        "litenpu.frontend",
        "litenpu.soc",
        "litenpu.software",
        "litenpu.driver",
        "litenpu.targets",
        "litenpu.bench",
        "litenpu.bench.bottlenecks",
        "litenpu.bench.fixtures",
        "litenpu.bench.fixtures.mnist",
        "litenpu.bench.models",
        "litenpu.bench.profiler",
        "litenpu.bench.runners",
        "litenpu.deploy",
        "litenpu.demo",
        "litenpu.test",
        "litenpu.test.harness",
        "litenpu.test.baremetal_lxsl",
        "litenpu.test.pkg_compiler",
    ],
    include_package_data          = True,
    package_data                  = {
        "litenpu.driver": ["include/*.h", "common/*.c", "common/*.h", "backends/*.c", "backends/*.h"],
        "litenpu.software": ["include/*.h", "src/*.c", "src/*.h", "pcie_boot_rom/*"],
        "litenpu.deploy": ["pcie_reload.sh"],
        "litenpu.demo": ["app_common/*.c", "app_common/*.h", "baremetal/*", "pcie_linux/*.sh", "riscv_linux/*.sh", "zynq_linux/*.sh"],
        "litenpu.test.baremetal_lxsl": ["firmware/*"],
        "litenpu.test": ["c_fixtures/*.c", "c_fixtures/mock_litex/*.h", "c_fixtures/mock_litex/generated/*.h"],
    },
    keywords                      = "ONNX FPGA LiteX neural-network quantization INT8",
)
