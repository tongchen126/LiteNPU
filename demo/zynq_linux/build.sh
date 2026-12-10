#!/usr/bin/env bash
#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Zynq-7000 / Zynq UltraScale+ standalone AXI4 Verilog IP build script (`--target <path/to/target.py>`).
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/env.sh"
fi

TARGET_PY=""
DEFAULT_OUT_DIR="${LITEXNN_BUILD_DIR:-build}/demo_zynq_linux"

usage() {
    cat <<EOF
Usage: $(basename "$0") --target <PATH> [--output-dir <DIR>] [EXTRA_TARGET_ARGS...]

Export a standalone LiteXNN Zynq/ZynqMP AXI4 Verilog IP, csr.csv, and soc.json.

Options:
  --target <PATH>      LiteX Zynq AXI4 target Python script (required)
  --output-dir <DIR>   Build output directory (default: ${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}, or \$OUTPUT_DIR)
  -h, --help           Show this help message and exit

All additional arguments (e.g. --mem-is-device-local 0, --dma-bus-width 128, --features FULL)
are forwarded directly to <TARGET_PY> --build.
EOF
}

OUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}"
HAS_CSR_CSV=0
HAS_CSR_JSON=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --target)
            if [[ $# -lt 2 ]]; then
                echo "Error: --target requires a path argument." >&2
                exit 1
            fi
            TARGET_PY="$2"
            shift 2
            ;;
        --target=*)
            TARGET_PY="${1#*=}"
            shift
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
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ -z "${TARGET_PY}" ]]; then
    echo "Error: --target <path/to/target.py> is required." >&2
    exit 1
fi

if [[ ! -f "${TARGET_PY}" ]]; then
    echo "Error: target script not found: ${TARGET_PY}" >&2
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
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
