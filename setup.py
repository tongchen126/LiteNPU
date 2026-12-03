#!/usr/bin/env python3

#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

from setuptools import setup

setup(
    name                          = "litexnn",
    version                       = "0.2.0",
    description                   = "ONNX neural network deployment framework for LiteX FPGA SoCs",
    long_description              = open("README.md", encoding="utf-8").read(),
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
    package_dir                   = {"litexnn": "."},
    packages                      = [
        "litexnn",
        "litexnn.compiler",
        "litexnn.core",
        "litexnn.frontend",
        "litexnn.soc",
        "litexnn.software",
        "litexnn.targets",
        "litexnn.deploy",
        "litexnn.bench",
        "litexnn.examples",
        "litexnn.examples.mnist_int8",
    ],
    include_package_data          = True,
    package_data                  = {
        "litexnn.software": ["include/*.h", "src/*.c", "firmware/*"],
    },
    entry_points                  = {
        "console_scripts": [
            "litexnn_compile=litexnn.compiler.cli:main",
            "litexnn_build_hw=litexnn.deploy.build_hw:main",
            "litexnn_bundle=litexnn.deploy.bundle:main",
            "litexnn_ctl=litexnn.deploy.transport:main",
            "litexnn_hw_test=litexnn.bench.run_hw_test:main",
        ],
    },
    test_suite                    = "test",
    keywords                      = "ONNX FPGA LiteX neural-network quantization INT8",
)
