#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Self-contained bare-metal FPGA SoC & Wishbone batch-feeder demo builder
# (`--target <path/to/target.py>`, `fpga_img_batch_feeder.py`, `default_model_pkg.py`,
# and `demo/baremetal/Makefile`).
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/env.sh"
fi

_RAW_BUILD_DIR="${LITENPU_BUILD_DIR:-build}"
if [[ "${_RAW_BUILD_DIR}" == /* ]]; then
    DEFAULT_OUT_DIR="${_RAW_BUILD_DIR}/demo_baremetal"
else
    DEFAULT_OUT_DIR="${REPO_ROOT}/${_RAW_BUILD_DIR}/demo_baremetal"
fi
OUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}"

TARGET_PY=""
REUSE_SOC_DIR=""
ONNX_PATH=""
FEATURES="CNN"
NUM_CORES="1"
TILE_M="16"
TILE_N="16"
TILE_K="16"
SIMD_K="8"
LANES_N="8"
ONCHIP_ARENA_KB="64"
NORM_MAX_ROW_BYTES="4096"
NPU_CLK_FREQ=""
SYS_CLK_FREQ=""
BATCH_SIZE="4"
INTERVAL_MS="5000"
WITH_WB_FEEDER=1
WITH_LITENPU_IRQ=1

HAS_CSR_CSV=0
HAS_CSR_JSON=0
WANT_GATEWARE=1
SKIP_SOFTWARE=0
TARGET_ARGS=()
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage:
  $(basename "$0") --target <PATH> [OPTIONS...] [-- EXTRA_TARGET_ARGS...]
  $(basename "$0") --reuse-soc-dir <DIR> [--onnx <PATH>] [--output-dir <DIR>]

Build a self-contained LiteNPU bare-metal FPGA SoC + firmware bundle in <OUT_DIR>
with an external Wishbone batch-feeder component (\`fpga_img_batch_feeder.py\`)
and optional custom quantized ONNX DDR payload (\`--onnx\`):

Board Target & Output Options:
  --target <PATH>              REQUIRED (unless --reuse-soc-dir): LiteX SoC target
                               Python script (e.g. targets/xc7k70t_litenpu_baremetal.py).
                               Swap boards cleanly in one flag!
  --output-dir <DIR>           Deliverable output directory
                               (default: \${LITENPU_BUILD_DIR:-build}/demo_baremetal)
  --reuse-soc-dir <DIR>        Skip target SoC/BIOS build and reuse an existing LiteX
                               SoC build directory (still compiles firmware & --onnx)
  --no-compile-gateware        Elaborate RTL + BIOS only; skip Vivado bitstream build

LiteNPU Tile Engine & Feature Options (forwarded to --target):
  --features <EXPR>            HWFeature preset/expression (default: CNN)
                               Choices: CORE_BASE, CNN, SEQ_TF, VIT, CNN+LOWBIT, FULL
  --num-cores <N>              Parallel TileEngine core count 1..8 (default: 1)
  --tile-m <M>                 Output-stationary tile height TM (default: 16)
  --tile-n <N>                 Output-stationary tile width TN (default: 16)
  --tile-k <K>                 Reduction sub-tile depth TK (default: 16)
  --simd-k <K>                 Inner SIMD dot-product width (default: 8)
  --lanes-n <N>                Parallel output-channel PE lanes (default: 8)
  --onchip-arena-kb <KB>       On-chip BRAM activation scratchpad in KiB (default: 64)
  --norm-max-row-bytes <BYTES> NormReduceEngine max row buffer bytes (default: 4096)
  --npu-clk-freq <HZ>          Optional independent TileEngine clock frequency in Hz
  --sys-clk-freq <HZ>          Optional system clock frequency in Hz
  --without-litenpu-irq        Disable LiteNPU completion IRQ on fresh gateware builds
                               (default: forwards --with-litenpu-irq)

Model & External Wishbone Component Options:
  --onnx <PATH>                OPTIONAL: Compile any quantized .onnx (or stage .pkg.bin)
                               against generated csr.csv into model_payload.bin and
                               stage it at MAIN_RAM_BASE+0x00800000 via boot.json
  --batch-size <N>             Frames per batch sent by FPGAImageBatchFeeder (default: 4)
  --interval-ms <MS>           Wait interval between batches in ms (default: 5000 = 5s)
  --without-wb-feeder          Disable fpga_img_batch_feeder.py injection (POST-only SoC)
  -h, --help                   Show this help message and exit

Any unrecognized flags (e.g. --ddram-width 16, --uart-name jtag_uart) are forwarded
verbatim to <TARGET_PY>.
EOF
}

require_arg() {
    if [[ $# -lt 2 ]]; then
        echo "Error: $1 requires a value." >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --target)
            require_arg "$@"
            TARGET_PY="$2"
            shift 2
            ;;
        --target=*)
            TARGET_PY="${1#*=}"
            shift
            ;;
        --output-dir)
            require_arg "$@"
            OUT_DIR="$2"
            shift 2
            ;;
        --output-dir=*)
            OUT_DIR="${1#*=}"
            shift
            ;;
        --reuse-soc-dir)
            require_arg "$@"
            REUSE_SOC_DIR="$2"
            shift 2
            ;;
        --reuse-soc-dir=*)
            REUSE_SOC_DIR="${1#*=}"
            shift
            ;;
        --onnx)
            require_arg "$@"
            ONNX_PATH="$2"
            shift 2
            ;;
        --onnx=*)
            ONNX_PATH="${1#*=}"
            shift
            ;;
        --features)
            require_arg "$@"
            FEATURES="$2"
            TARGET_ARGS+=(--features "$2")
            shift 2
            ;;
        --features=*)
            FEATURES="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --num-cores)
            require_arg "$@"
            NUM_CORES="$2"
            TARGET_ARGS+=(--num-cores "$2")
            shift 2
            ;;
        --num-cores=*)
            NUM_CORES="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --tile-m)
            require_arg "$@"
            TILE_M="$2"
            TARGET_ARGS+=(--tile-m "$2")
            shift 2
            ;;
        --tile-m=*)
            TILE_M="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --tile-n)
            require_arg "$@"
            TILE_N="$2"
            TARGET_ARGS+=(--tile-n "$2")
            shift 2
            ;;
        --tile-n=*)
            TILE_N="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --tile-k)
            require_arg "$@"
            TILE_K="$2"
            TARGET_ARGS+=(--tile-k "$2")
            shift 2
            ;;
        --tile-k=*)
            TILE_K="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --simd-k)
            require_arg "$@"
            SIMD_K="$2"
            TARGET_ARGS+=(--simd-k "$2")
            shift 2
            ;;
        --simd-k=*)
            SIMD_K="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --lanes-n)
            require_arg "$@"
            LANES_N="$2"
            TARGET_ARGS+=(--lanes-n "$2")
            shift 2
            ;;
        --lanes-n=*)
            LANES_N="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --onchip-arena-kb)
            require_arg "$@"
            ONCHIP_ARENA_KB="$2"
            TARGET_ARGS+=(--onchip-arena-kb "$2")
            shift 2
            ;;
        --onchip-arena-kb=*)
            ONCHIP_ARENA_KB="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --norm-max-row-bytes)
            require_arg "$@"
            NORM_MAX_ROW_BYTES="$2"
            TARGET_ARGS+=(--norm-max-row-bytes "$2")
            shift 2
            ;;
        --norm-max-row-bytes=*)
            NORM_MAX_ROW_BYTES="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --npu-clk-freq)
            require_arg "$@"
            NPU_CLK_FREQ="$2"
            TARGET_ARGS+=(--npu-clk-freq "$2")
            shift 2
            ;;
        --npu-clk-freq=*)
            NPU_CLK_FREQ="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --sys-clk-freq)
            require_arg "$@"
            SYS_CLK_FREQ="$2"
            TARGET_ARGS+=(--sys-clk-freq "$2")
            shift 2
            ;;
        --sys-clk-freq=*)
            SYS_CLK_FREQ="${1#*=}"
            TARGET_ARGS+=("$1")
            shift
            ;;
        --batch-size)
            require_arg "$@"
            BATCH_SIZE="$2"
            shift 2
            ;;
        --batch-size=*)
            BATCH_SIZE="${1#*=}"
            shift
            ;;
        --interval-ms)
            require_arg "$@"
            INTERVAL_MS="$2"
            shift 2
            ;;
        --interval-ms=*)
            INTERVAL_MS="${1#*=}"
            shift
            ;;
        --without-wb-feeder)
            WITH_WB_FEEDER=0
            shift
            ;;
        --with-litenpu-irq)
            WITH_LITENPU_IRQ=1
            shift
            ;;
        --without-litenpu-irq)
            WITH_LITENPU_IRQ=0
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
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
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

if [[ -n "${ONNX_PATH}" && ! -f "${ONNX_PATH}" ]]; then
    echo "Error: --onnx model file not found: ${ONNX_PATH}" >&2
    exit 1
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

    SOC_ARGS=(--build --output-dir "${SOC_BUILD_DIR}")
    if [[ "${HAS_CSR_CSV}" -eq 0 ]]; then
        SOC_ARGS+=(--csr-csv "${SOC_BUILD_DIR}/csr.csv")
    fi
    if [[ "${HAS_CSR_JSON}" -eq 0 ]]; then
        SOC_ARGS+=(--csr-json "${SOC_BUILD_DIR}/soc.json")
    fi
    if [[ "${WITH_LITENPU_IRQ}" -eq 1 ]]; then
        SOC_ARGS+=(--with-litenpu-irq)
    fi
    if [[ ${#TARGET_ARGS[@]} -gt 0 ]]; then
        SOC_ARGS+=("${TARGET_ARGS[@]}")
    fi
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        SOC_ARGS+=("${EXTRA_ARGS[@]}")
    fi

    if [[ "${WITH_WB_FEEDER}" -eq 1 ]]; then
        "${PYTHON_BIN}" "${SCRIPT_DIR}/fpga_img_batch_feeder.py" \
            --inject-target "${TARGET_PY}" \
            --batch-size "${BATCH_SIZE}" \
            --interval-ms "${INTERVAL_MS}" \
            -- \
            "${SOC_ARGS[@]}"
    else
        "${PYTHON_BIN}" "${TARGET_PY}" "${SOC_ARGS[@]}"
    fi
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

# Stage csr.csv, soc.json, bios.bin, and fpga.bit
for cand in "${SOC_BUILD_DIR}/csr.csv" "${SOC_PARENT_DIR}/csr.csv"; do
    if copy_if_distinct "${cand}" "${OUT_DIR}/csr.csv"; then
        break
    fi
done

for cand in "${SOC_BUILD_DIR}/soc.json" "${SOC_PARENT_DIR}/soc.json"; do
    if copy_if_distinct "${cand}" "${OUT_DIR}/soc.json"; then
        break
    fi
done

for cand in "${SOC_BUILD_DIR}/software/bios/bios.bin" "${SOC_PARENT_DIR}/bios.bin"; do
    if copy_if_distinct "${cand}" "${OUT_DIR}/bios.bin"; then
        break
    fi
done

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

CSR_FOR_PKG="${OUT_DIR}/csr.csv"
if [[ ! -f "${CSR_FOR_PKG}" ]]; then
    CSR_FOR_PKG="${SOC_BUILD_DIR}/csr.csv"
fi
if [[ ! -f "${CSR_FOR_PKG}" ]]; then
    echo "Error: csr.csv not found in ${OUT_DIR} or ${SOC_BUILD_DIR}" >&2
    exit 1
fi

# Generate compact built-in default model header matching csr.csv hardware geometry/features
"${PYTHON_BIN}" "${SCRIPT_DIR}/default_model_pkg.py" gen-default \
    --csr-csv "${CSR_FOR_PKG}" \
    --out-header "${OUT_DIR}/generated_default_pkg.h"

# Resolve MAIN_RAM_BASE from mem.h or csr.csv
MAIN_RAM_BASE_HEX="$("${PYTHON_BIN}" - "${SOC_BUILD_DIR}" "${CSR_FOR_PKG}" <<'PY'
import csv
import re
import sys
from pathlib import Path

soc_dir = Path(sys.argv[1])
csr_csv = Path(sys.argv[2])

main_ram_base = None
mem_h = soc_dir / "software" / "include" / "generated" / "mem.h"
if mem_h.is_file():
    text = mem_h.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"#define\s+MAIN_RAM_BASE\s+(0x[0-9a-fA-F]+|\d+)", text)
    if m:
        main_ram_base = int(m.group(1), 0)

if main_ram_base is None and csr_csv.is_file():
    with csr_csv.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[0].strip() == "memory_region" and row[1].strip() == "main_ram":
                main_ram_base = int(row[2].strip(), 0)
                break

if main_ram_base is None:
    main_ram_base = 0x40000000

print(f"0x{main_ram_base:08x}")
PY
)"

EXTRA_CFLAGS_VAL="${EXTRA_CFLAGS:-}"
PAYLOAD_ADDR_HEX=""

if [[ -n "${ONNX_PATH}" ]]; then
    PAYLOAD_ADDR_HEX="$("${PYTHON_BIN}" - "${MAIN_RAM_BASE_HEX}" <<'PY'
import sys
base = int(sys.argv[1], 0)
print(f"0x{base + 0x00800000:08x}")
PY
)"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/default_model_pkg.py" compile-onnx \
        --onnx "${ONNX_PATH}" \
        --csr-csv "${CSR_FOR_PKG}" \
        --out-payload "${OUT_DIR}/model_payload.bin" \
        --out-pkg "${OUT_DIR}/model_pkg.bin"
    EXTRA_CFLAGS_VAL="${EXTRA_CFLAGS_VAL} -DDEMO_ONNX_PAYLOAD_ADDR=${PAYLOAD_ADDR_HEX}u"
fi

# Compile out-of-tree bare-metal production demo firmware
make -C "${SCRIPT_DIR}" \
    BUILD_DIR="${SOC_BUILD_DIR}" \
    OUT_DIR="${OUT_DIR}" \
    EXTRA_CFLAGS="${EXTRA_CFLAGS_VAL}" \
    clean all

cp -f "${OUT_DIR}/demo_baremetal.bin" "${OUT_DIR}/boot.bin"

# Emit boot.json (stage model_payload.bin BEFORE demo_baremetal.bin when --onnx is given)
"${PYTHON_BIN}" - "${OUT_DIR}" "${MAIN_RAM_BASE_HEX}" "${PAYLOAD_ADDR_HEX}" <<'PY'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
boot_addr = sys.argv[2]
payload_addr = sys.argv[3]

boot_map = {}
if payload_addr:
    boot_map["model_payload.bin"] = payload_addr
boot_map["demo_baremetal.bin"] = boot_addr
boot_map["bootargs"] = {"addr": boot_addr}

(out_dir / "boot.json").write_text(json.dumps(boot_map, indent=2) + "\n", encoding="utf-8")
PY

echo "[build.sh] Built self-contained bare-metal demo bundle in: ${OUT_DIR}"
