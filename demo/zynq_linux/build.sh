#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Zynq-7000 / Zynq UltraScale+ standalone AXI4 Verilog IP & BIOS POST (`demo_post`) build script.
# Userspace sources are shared from demo/app_common/ (post_host + litenpu_demo_suite);
# this directory keeps only Zynq build assets.
# Requires `--target <PATH>` (unless `--reuse-soc-dir <DIR>` is specified).
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/env.sh"
fi

DEFAULT_OUT_DIR="${LITENPU_BUILD_DIR:-build}/demo_zynq_linux"
OUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}"
TARGET_PY=""
REUSE_SOC_DIR=""
HAS_CSR_CSV=0
HAS_CSR_JSON=0
WANT_GATEWARE=1
SKIP_HOST_SW=0
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") --target <PATH> [OPTIONS...] [EXTRA_TARGET_ARGS...]
       $(basename "$0") --reuse-soc-dir <DIR> [OPTIONS...]

Export a standalone LiteNPU Zynq/ZynqMP AXI4 Verilog IP (with csr.csv and
soc.json) and compile liblitenpu.a + demo_post (BIOS-style 0-ULP + GOPS
Power-On Self-Test) into <OUT_DIR>.

Board-Swapping & Target Selection:
  --target <PATH>              LiteX Zynq AXI4 target Python script
                               (REQUIRED unless --reuse-soc-dir is specified).
                               Swap boards cleanly by pointing --target to any
                               Zynq-7000 / ZynqMP target script without
                               modifying build.sh or runtime code.
                               Example: --target targets/zynq_litenpu_axi.py
  --reuse-soc-dir <DIR>        Skip Verilog IP export/synthesis and reuse an
                               existing LiteX Zynq build directory (copies
                               csr.csv, soc.json, fpga.bit if present, then
                               builds liblitenpu.a + demo_post).
  --output-dir <DIR>           Build output directory
                               (default: ${DEFAULT_OUT_DIR}, or \$OUTPUT_DIR).
  --no-compile-gateware        Export standalone AXI4 Verilog IP + csr.csv +
                               soc.json only; skip Vivado synthesis (still
                               builds liblitenpu.a + demo_post).
  --skip-host-build            Skip building liblitenpu.a and demo_post.

LiteNPU Hardware Architecture Flags (forwarded to <TARGET_PY> --build):
  --features <EXPR>            HWFeature capability bitmask preset or expression
                               (default: FULL). Choices: CORE_BASE, CNN, SEQ_TF,
                               VIT, CNN+LOWBIT, FULL. Controls which optional
                               hardware sub-engines (Pointwise, Spatial2D,
                               Transformer, W4A8 LowBit) are synthesized vs LUT/
                               DSP/BRAM area.
  --num-cores <N>              Parallel TileEngine core instances 1..8 (default: 1).
                               Scales DSP/BRAM/LUT linearly and enables multi-core
                               CommandRing v2 load balancing.
  --tile-m <M>                 Output-stationary M tile height in rows (default: 16).
                               Scales accumulator/output staging BRAM & LUT.
  --tile-n <N>                 Output-stationary N tile width in channels (default: 16).
                               Must be a multiple of --lanes-n; scales accumulators.
  --tile-k <K>                 Reduction K sub-tile depth (default: 16).
                               Must be a multiple of --simd-k; scales staging BRAM.
  --simd-k <K>                 SIMD INT8 dot-product width per PE lane (default: 8).
                               Peak MACs/cycle = SIMD_K x LANES_N; scales DSP48/LUT.
  --lanes-n <N>                Parallel output-channel PE lanes (default: 8).
                               Peak MACs/cycle = SIMD_K x LANES_N; scales DSP48/LUT.
  --onchip-arena-kb <KB>       Per-core synchronous BRAM activation scratchpad in
                               KiB (AddrSpaceID=7, default: 64, 0 disables).
                               Trades BRAM36 blocks for PS/PL DDR bandwidth savings.
  --norm-max-row-bytes <BYTES> NormReduceEngine max row buffer width in bytes for
                               LayerNorm/RMSNorm/Softmax (default: 4096).
                               Affects BRAM allocation when TRANSFORMER is enabled.
  --npu-clk-freq <HZ>          Optional async TileEngine clock frequency in Hz
                               (forwarded when supported by the selected --target).
                               Decouples NPU Fmax from PS/PL AXI clock via CDC.
  --sys-clk-freq <HZ>          System/AXI4 clock frequency in Hz (default: 100e6).
                               Matches Zynq FCLK_CLK0 / S_AXI_HP clock domain.
  -h, --help                   Show this help message and exit.

Software Build Environment Variables:
  CROSS_CC / CC                C compiler for liblitenpu.a + demo_post (e.g.
                               CROSS_CC=aarch64-linux-gnu-gcc or
                               CROSS_CC=arm-linux-gnueabihf-gcc; default:
                               \${CC:-gcc}).
  CROSS_AR / AR                Archiver tool (default: derived or \${AR:-ar}).
  LITENPU_ENABLE_MOCK_BACKEND  Set to 1 for an opt-in host/test mock library build
                               (`mock://`); default 0 builds the production
                               library exposing only `npu://`.

Examples:
  $(basename "$0") --target targets/zynq_litenpu_axi.py --features FULL --dma-bus-width 128 --no-compile-gateware
  CROSS_CC=aarch64-linux-gnu-gcc $(basename "$0") --reuse-soc-dir build/zynq_ip --output-dir build/zynq_bundle
EOF
}

require_arg() {
    if [[ "$1" -lt 2 ]]; then
        echo "Error: $2 requires an argument." >&2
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
            require_arg "$#" "$1"
            TARGET_PY="$2"
            shift 2
            ;;
        --target=*)
            TARGET_PY="${1#*=}"
            shift
            ;;
        --reuse-soc-dir)
            require_arg "$#" "$1"
            REUSE_SOC_DIR="$2"
            shift 2
            ;;
        --reuse-soc-dir=*)
            REUSE_SOC_DIR="${1#*=}"
            shift
            ;;
        --output-dir)
            require_arg "$#" "$1"
            OUT_DIR="$2"
            shift 2
            ;;
        --output-dir=*)
            OUT_DIR="${1#*=}"
            shift
            ;;
        --features|--num-cores|--tile-m|--tile-n|--tile-k|--simd-k|--lanes-n|\
        --onchip-arena-kb|--norm-max-row-bytes|--npu-clk-freq|--sys-clk-freq)
            require_arg "$#" "$1"
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --features=*|--num-cores=*|--tile-m=*|--tile-n=*|--tile-k=*|--simd-k=*|--lanes-n=*|\
        --onchip-arena-kb=*|--norm-max-row-bytes=*|--npu-clk-freq=*|--sys-clk-freq=*)
            EXTRA_ARGS+=("$1")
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
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --no-compile-gateware)
            WANT_GATEWARE=0
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --skip-host-build)
            SKIP_HOST_SW=1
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
        echo "Run '$(basename "$0") --help' for examples." >&2
        exit 1
    fi
    if [[ ! -f "${TARGET_PY}" ]]; then
        echo "Error: target script not found: ${TARGET_PY}" >&2
        exit 1
    fi
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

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

if [[ -n "${REUSE_SOC_DIR}" ]]; then
    if [[ ! -d "${REUSE_SOC_DIR}" ]]; then
        echo "Error: --reuse-soc-dir directory does not exist: ${REUSE_SOC_DIR}" >&2
        exit 1
    fi
    REUSE_SOC_DIR="$(cd "${REUSE_SOC_DIR}" && pwd)"
    for cand in "${REUSE_SOC_DIR}/csr.csv" "${REUSE_SOC_DIR}/soc/csr.csv"; do
        copy_if_distinct "${cand}" "${OUT_DIR}/csr.csv" && break || true
    done
    for cand in "${REUSE_SOC_DIR}/soc.json" "${REUSE_SOC_DIR}/soc/soc.json"; do
        copy_if_distinct "${cand}" "${OUT_DIR}/soc.json" && break || true
    done
    BIT_CAND="$(find "${REUSE_SOC_DIR}" -maxdepth 3 -type f -name '*.bit' | sort | head -n 1 || true)"
    if [[ -n "${BIT_CAND}" && -f "${BIT_CAND}" ]]; then
        copy_if_distinct "${BIT_CAND}" "${OUT_DIR}/fpga.bit"
    fi
else
    if [[ "${WANT_GATEWARE}" -eq 1 ]] && ! command -v vivado >/dev/null 2>&1; then
        declare -F litenpu_source_vivado >/dev/null && litenpu_source_vivado
    fi

    CMD=("${PYTHON_BIN}" "${TARGET_PY}" --build --output-dir "${OUT_DIR}")
    if [[ "${HAS_CSR_CSV}" -eq 0 ]]; then
        CMD+=(--csr-csv "${OUT_DIR}/csr.csv")
    fi
    if [[ "${HAS_CSR_JSON}" -eq 0 ]]; then
        CMD+=(--csr-json "${OUT_DIR}/soc.json")
    fi
    CMD+=("${EXTRA_ARGS[@]}")
    "${CMD[@]}"

    if [[ -d "${OUT_DIR}/gateware" ]]; then
        BIT_CAND="$(find "${OUT_DIR}/gateware" -maxdepth 1 -type f -name '*.bit' | sort | head -n 1 || true)"
        if [[ -n "${BIT_CAND}" && -f "${BIT_CAND}" ]]; then
            copy_if_distinct "${BIT_CAND}" "${OUT_DIR}/fpga.bit"
        fi
    fi
fi

if [[ "${SKIP_HOST_SW}" -eq 0 ]]; then
    BUILD_CC="${CROSS_CC:-${CC:-gcc}}"
    if [[ -n "${CROSS_AR:-}" ]]; then
        BUILD_AR="${CROSS_AR}"
    elif [[ -n "${CROSS_CC:-}" ]] && command -v "${CROSS_CC%-gcc}-ar" >/dev/null 2>&1; then
        BUILD_AR="${CROSS_CC%-gcc}-ar"
    else
        BUILD_AR="${AR:-ar}"
    fi

    if command -v "${BUILD_CC}" >/dev/null 2>&1; then
        echo "[build.sh] Building liblitenpu.a and demo_post with CC=${BUILD_CC} (mock backend: ${LITENPU_ENABLE_MOCK_BACKEND:-0})"
        make -C "${REPO_ROOT}/driver" OUT_DIR="${OUT_DIR}" CC="${BUILD_CC}" AR="${BUILD_AR}" \
            LITENPU_ENABLE_MOCK_BACKEND="${LITENPU_ENABLE_MOCK_BACKEND:-0}" all
        mkdir -p "${OUT_DIR}/obj_post"
        DEMO_CSR_CSV="${OUT_DIR}/csr.csv"
        if [[ ! -f "${DEMO_CSR_CSV}" && -f "${OUT_DIR}/soc/csr.csv" ]]; then
            DEMO_CSR_CSV="${OUT_DIR}/soc/csr.csv"
        fi
        if [[ ! -f "${DEMO_CSR_CSV}" ]]; then
            echo "Error: csr.csv not found under ${OUT_DIR}; cannot generate generated_demo_pkgs.h for demo_post." >&2
            exit 1
        fi
        DEMO_PKGS_HDR="${OUT_DIR}/generated_demo_pkgs.h"
        rm -f "${DEMO_PKGS_HDR}"
        echo "[build.sh] Generating ${DEMO_PKGS_HDR} from ${DEMO_CSR_CSV}"
        "${PYTHON_BIN}" "${REPO_ROOT}/demo/app_common/gen_demo_models.py" \
            --csr-csv "${DEMO_CSR_CSV}" \
            --out-header "${DEMO_PKGS_HDR}"
        "${BUILD_CC}" -std=c99 -O2 -Wall -Wextra -Werror \
            -I"${OUT_DIR}" \
            -I"${REPO_ROOT}/driver/include" \
            -I"${REPO_ROOT}/driver/include/internal" \
            -I"${REPO_ROOT}/driver/common" \
            -I"${REPO_ROOT}/demo/app_common" \
            -c "${REPO_ROOT}/demo/app_common/litenpu_demo_suite.c" \
            -o "${OUT_DIR}/obj_post/litenpu_demo_suite.o"
        "${BUILD_CC}" -std=c11 -O2 -Wall -Wextra -Werror \
            -I"${REPO_ROOT}/driver/include" \
            -I"${REPO_ROOT}/driver/include/internal" \
            -I"${REPO_ROOT}/driver/common" \
            -I"${REPO_ROOT}/demo/app_common" \
            -c "${REPO_ROOT}/demo/app_common/post_host/post_host_main.c" \
            -o "${OUT_DIR}/obj_post/post_host_main.o"
        "${BUILD_CC}" -O2 \
            "${OUT_DIR}/obj_post/post_host_main.o" \
            "${OUT_DIR}/obj_post/litenpu_demo_suite.o" \
            "${OUT_DIR}/liblitenpu.a" \
            -pthread -lm \
            -o "${OUT_DIR}/demo_post"
    else
        echo "[build.sh] Warning: compiler '${BUILD_CC}' not found on PATH; skipping demo_post build." >&2
    fi
fi

echo "[build.sh] Zynq Linux demo bundle staged in: ${OUT_DIR}"
