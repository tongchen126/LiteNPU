#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# RISC-V Soft-Core Linux (VexRiscvSMP) SoC build script (`--target <path/to/target.py>`).
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/env.sh"
fi

TARGET_PY=""
DEFAULT_OUT_DIR="${LITENPU_BUILD_DIR:-build}/demo_riscv_linux"

usage() {
    cat <<EOF
Usage: $(basename "$0") --target <PATH> [--output-dir <DIR>] [EXTRA_TARGET_ARGS...]

Build a LiteNPU RISC-V Soft-Core Linux (VexRiscvSMP) SoC target, exporting
soc.json and csr.csv.

Options:
  --target <PATH>      LiteX RISC-V Linux SoC target Python script (required)
  --output-dir <DIR>   Build output directory (default: ${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}, or \$OUTPUT_DIR)
  -h, --help           Show this help message and exit

All additional arguments (e.g. --no-compile, --features FULL, --npu-clk-freq 150e6)
are forwarded directly to <TARGET_PY> --build.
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

if [[ -z "${TARGET_PY}" ]]; then
    echo "Error: --target <path/to/target.py> is required." >&2
    exit 1
fi

if [[ ! -f "${TARGET_PY}" ]]; then
    echo "Error: target script not found: ${TARGET_PY}" >&2
    exit 1
fi

if [[ "${WANT_GATEWARE}" -eq 1 ]] && ! command -v vivado >/dev/null 2>&1; then
    declare -F litenpu_source_vivado >/dev/null && litenpu_source_vivado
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
