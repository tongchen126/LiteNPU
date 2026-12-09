#!/usr/bin/env bash
#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# RISC-V Soft-Core Linux (VexRiscvSMP) SoC build skeleton (`targets/xc7k70t_litexnn_riscv_linux.py`).
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TARGET_PY="${REPO_ROOT}/targets/xc7k70t_litexnn_riscv_linux.py"
DEFAULT_OUT_DIR="/tmp/opencode/litexnn/demo_riscv_linux"

usage() {
    cat <<EOF
Usage: $(basename "$0") [--output-dir <DIR>] [EXTRA_TARGET_ARGS...]

Build the LiteXNN RISC-V Soft-Core Linux (VexRiscvSMP) XC7K70T SoC target
(targets/xc7k70t_litexnn_riscv_linux.py), exporting soc.json and csr.csv.

Options:
  --output-dir <DIR>   Build output directory (default: ${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}, or \$OUTPUT_DIR)
  -h, --help           Show this help message and exit

All additional arguments (e.g. --no-compile, --features FULL, --npu-clk-freq 150e6)
are forwarded directly to targets/xc7k70t_litexnn_riscv_linux.py --build.
EOF
}

OUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}"
HAS_CSR_CSV=0
HAS_CSR_JSON=0
WANT_GATEWARE=1
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --output-dir)
            if [[ $# -lt 2 ]]; then
                echo "Error: --output-dir requires a path argument." >&2
                exit 1
            fi
            OUT_DIR="$2"
            shift 2
            ;;
        --output-dir=*)
            OUT_DIR="${1#*=}"
            shift
            ;;
        --csr-csv|--csr-csv=*)
            HAS_CSR_CSV=1
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --csr-json|--csr-json=*)
            HAS_CSR_JSON=1
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --no-compile|--no-compile-gateware)
            WANT_GATEWARE=0
            EXTRA_ARGS+=("$1")
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ ! -f "${TARGET_PY}" ]]; then
    echo "Error: target script not found: ${TARGET_PY}" >&2
    exit 1
fi

if [[ "${WANT_GATEWARE}" -eq 1 ]] && ! command -v vivado >/dev/null 2>&1; then
    if [[ -f "/root/workspace/fpga/storage_500G/Vivado/2026.1/Vivado/settings64.sh" ]]; then
        set +u
        # shellcheck disable=SC1091
        source "/root/workspace/fpga/storage_500G/Vivado/2026.1/Vivado/settings64.sh" >/dev/null 2>&1 || true
        set -u
    fi
fi

if [[ -d "/root/conda_envs/litexR1/bin" ]]; then
    export PATH="/root/conda_envs/litexR1/bin:${PATH}"
fi
PYTHON_BIN="${PYTHON_BIN:-/root/conda_envs/litexR1/bin/python3}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

mkdir -p "${OUT_DIR}"
CMD=("${PYTHON_BIN}" "${TARGET_PY}" --build --output-dir "${OUT_DIR}")
if [[ "${HAS_CSR_CSV}" -eq 0 ]]; then
    CMD+=(--csr-csv "${OUT_DIR}/csr.csv")
fi
if [[ "${HAS_CSR_JSON}" -eq 0 ]]; then
    CMD+=(--csr-json "${OUT_DIR}/soc.json")
fi
CMD+=("${EXTRA_ARGS[@]}")

exec "${CMD[@]}"
