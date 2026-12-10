#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Self-contained bare-metal FPGA SoC & production demo deliverable builder
# (`--target <path/to/target.py>` + `demo/baremetal/Makefile`).
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/env.sh"
fi

TARGET_PY=""
DEFAULT_OUT_DIR="${LITENPU_BUILD_DIR:-build}/demo_baremetal"

usage() {
    cat <<EOF
Usage: $(basename "$0") --target <PATH> [--output-dir <DIR>] [EXTRA_TARGET_ARGS...]
       $(basename "$0") --reuse-soc-dir <DIR> [--output-dir <DIR>]

Build a self-contained LiteNPU bare-metal production demo bundle in <OUT_DIR>:
  - Runs <TARGET_PY> --build (or reuses --reuse-soc-dir)
  - Compiles demo/baremetal/{main.c,Makefile} -> demo_baremetal.{elf,bin}
  - Stages fpga.bit (if present), bios.bin (if present), csr.csv, soc.json (if present),
    demo_baremetal.elf, demo_baremetal.bin, boot.bin, and boot.json.

Options:
  --target <PATH>        LiteX SoC target Python script (required unless --reuse-soc-dir is set)
  --output-dir <DIR>     Deliverable output directory (default: ${OUTPUT_DIR:-${DEFAULT_OUT_DIR}})
  --reuse-soc-dir <DIR>  Skip target SoC/BIOS build and reuse an existing LiteX build directory
  -h, --help             Show this help message and exit

All additional arguments (e.g. --num-cores 2, --features FULL, --no-compile-gateware)
are forwarded directly to <TARGET_PY> --build.
EOF
}

OUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}"
REUSE_SOC_DIR=""
HAS_CSR_CSV=0
HAS_CSR_JSON=0
WANT_GATEWARE=1
SKIP_SOFTWARE=0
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
        --reuse-soc-dir)
            if [[ $# -lt 2 ]]; then
                echo "Error: --reuse-soc-dir requires a path argument." >&2
                exit 1
            fi
            REUSE_SOC_DIR="$2"
            shift 2
            ;;
        --reuse-soc-dir=*)
            REUSE_SOC_DIR="${1#*=}"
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
        --no-compile)
            WANT_GATEWARE=0
            SKIP_SOFTWARE=1
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --no-compile-software)
            SKIP_SOFTWARE=1
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --no-compile-gateware)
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

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
fi

if [[ -z "${REUSE_SOC_DIR}" ]]; then
    if [[ -z "${TARGET_PY}" ]]; then
        echo "Error: --target <path/to/target.py> is required (unless --reuse-soc-dir is specified)." >&2
        exit 1
    fi
    if [[ ! -f "${TARGET_PY}" ]]; then
        echo "Error: target script not found: ${TARGET_PY}" >&2
        exit 1
    fi
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

SOC_BUILD_DIR=""
SOC_PARENT_DIR=""

if [[ -n "${REUSE_SOC_DIR}" ]]; then
    if [[ ! -d "${REUSE_SOC_DIR}" ]]; then
        echo "Error: --reuse-soc-dir directory does not exist: ${REUSE_SOC_DIR}" >&2
        exit 1
    fi
    REUSE_SOC_DIR="$(cd "${REUSE_SOC_DIR}" && pwd)"
    SOC_PARENT_DIR="${REUSE_SOC_DIR}"
    if [[ -f "${REUSE_SOC_DIR}/software/include/generated/variables.mak" ]]; then
        SOC_BUILD_DIR="${REUSE_SOC_DIR}"
    elif [[ -f "${REUSE_SOC_DIR}/soc/software/include/generated/variables.mak" ]]; then
        SOC_BUILD_DIR="${REUSE_SOC_DIR}/soc"
    else
        echo "Error: could not locate software/include/generated/variables.mak under ${REUSE_SOC_DIR}" >&2
        exit 1
    fi
else
    if [[ "${WANT_GATEWARE}" -eq 1 ]] && ! command -v vivado >/dev/null 2>&1; then
        declare -F litenpu_source_vivado >/dev/null && litenpu_source_vivado
    fi

    SOC_BUILD_DIR="${OUT_DIR}/soc"
    SOC_PARENT_DIR="${OUT_DIR}"
    mkdir -p "${SOC_BUILD_DIR}"

    CMD=("${PYTHON_BIN}" "${TARGET_PY}" --build --output-dir "${SOC_BUILD_DIR}")
    if [[ "${HAS_CSR_CSV}" -eq 0 ]]; then
        CMD+=(--csr-csv "${SOC_BUILD_DIR}/csr.csv")
    fi
    if [[ "${HAS_CSR_JSON}" -eq 0 ]]; then
        CMD+=(--csr-json "${SOC_BUILD_DIR}/soc.json")
    fi
    CMD+=("${EXTRA_ARGS[@]}")
    "${CMD[@]}"
fi

copy_if_distinct() {
    local src="$1"
    local dst="$2"
    if [[ -f "${src}" ]]; then
        local src_real dst_real
        src_real="$(readlink -f "${src}")"
        dst_real="$(readlink -m "${dst}")"
        if [[ "${src_real}" != "${dst_real}" ]]; then
            cp -f "${src}" "${dst}"
        fi
        return 0
    fi
    return 1
}

# Stage csr.csv
for cand in "${SOC_BUILD_DIR}/csr.csv" "${SOC_PARENT_DIR}/csr.csv"; do
    if copy_if_distinct "${cand}" "${OUT_DIR}/csr.csv"; then
        break
    fi
done

# Stage soc.json (if generated)
for cand in "${SOC_BUILD_DIR}/soc.json" "${SOC_PARENT_DIR}/soc.json"; do
    if copy_if_distinct "${cand}" "${OUT_DIR}/soc.json"; then
        break
    fi
done

# Stage bios.bin (if BIOS exists)
for cand in "${SOC_BUILD_DIR}/software/bios/bios.bin" "${SOC_PARENT_DIR}/bios.bin"; do
    if copy_if_distinct "${cand}" "${OUT_DIR}/bios.bin"; then
        break
    fi
done

# Stage fpga.bit (if gateware bitstream exists)
BIT_CAND=""
if [[ -f "${SOC_PARENT_DIR}/fpga.bit" ]]; then
    BIT_CAND="${SOC_PARENT_DIR}/fpga.bit"
elif [[ -d "${SOC_BUILD_DIR}/gateware" ]]; then
    BIT_CAND="$(find "${SOC_BUILD_DIR}/gateware" -maxdepth 1 -type f -name '*.bit' | sort | head -n 1 || true)"
fi
if [[ -n "${BIT_CAND}" && -f "${BIT_CAND}" ]]; then
    copy_if_distinct "${BIT_CAND}" "${OUT_DIR}/fpga.bit"
fi

if [[ "${SKIP_SOFTWARE}" -eq 1 && -z "${REUSE_SOC_DIR}" ]]; then
    echo "[build.sh] Gateware-only elaboration complete (--no-compile / --no-compile-software); skipping firmware build."
    exit 0
fi

# Compile out-of-tree bare-metal production demo firmware
make -C "${SCRIPT_DIR}" \
    BUILD_DIR="${SOC_BUILD_DIR}" \
    OUT_DIR="${OUT_DIR}" \
    clean all

cp -f "${OUT_DIR}/demo_baremetal.bin" "${OUT_DIR}/boot.bin"

# Resolve MAIN_RAM_BASE from mem.h or csr.csv and emit boot.json
"${PYTHON_BIN}" - "${SOC_BUILD_DIR}" "${OUT_DIR}" <<'PY'
import csv
import json
import re
import sys
from pathlib import Path

soc_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])

main_ram_base = None
mem_h = soc_dir / "software" / "include" / "generated" / "mem.h"
if mem_h.is_file():
    text = mem_h.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"#define\s+MAIN_RAM_BASE\s+(0x[0-9a-fA-F]+|\d+)", text)
    if m:
        main_ram_base = int(m.group(1), 0)

csr_csv = out_dir / "csr.csv"
if main_ram_base is None and csr_csv.is_file():
    with csr_csv.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[0].strip() == "memory_region" and row[1].strip() == "main_ram":
                main_ram_base = int(row[2].strip(), 0)
                break

if main_ram_base is None:
    main_ram_base = 0x40000000

boot_addr = f"0x{main_ram_base:08x}"
boot_json = {"demo_baremetal.bin": boot_addr}
(out_dir / "boot.json").write_text(json.dumps(boot_json, indent=2) + "\n", encoding="utf-8")
PY

echo "[build.sh] Built self-contained bare-metal demo package in: ${OUT_DIR}"
