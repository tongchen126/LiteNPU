#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Full self-contained RISC-V Soft-Core Linux (VexRiscvSMP) builder:
#   - Elaborates/synthesizes any LiteX RISC-V Linux `--target` (or `--reuse-soc-dir`)
#   - Builds/reuses cached RV32IMA musl toolchain, OpenSBI, Linux 6.6 kernel,
#     and BusyBox via `build_system_images.sh`
#   - Cross-compiles `liblitenpu.so`, `liblitenpu.a`, `liblitenpu_ort.so`,
#     `liblitenpu_ort_ep.so`, `liblitenpu_et.a`, `ort_plugin_runner_c`,
#     `litenpu_diag`, `litenpu_post`, `litenpu_demo`, and `litenpu_monitor`
#   - Compiles quantized ONNX/representative model + golden samples (`samples.bin`)
#   - Packs `rootfs.cpio.gz`, patches & compiles `rv32.dts` -> `rv32.dtb`, and
#     writes `boot.json` for `litex_term --serial-boot --images`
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
    DEFAULT_OUT_DIR="${_RAW_BUILD_DIR}/demo_riscv_linux"
else
    DEFAULT_OUT_DIR="${REPO_ROOT}/${_RAW_BUILD_DIR}/demo_riscv_linux"
fi
OUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}"

TARGET_PY=""
REUSE_SOC_DIR=""
ONNX_PATH=""
SAMPLES_N="4"
DMA_POOL_MB="64"
DMA_POOL_MODE="carveout"
BAUDRATE="115200"

HAS_CSR_CSV=0
HAS_CSR_JSON=0
CUSTOM_CSR_CSV=""
CUSTOM_CSR_JSON=""
WANT_GATEWARE=1
SKIP_HOST_SW=0
SKIP_LINUX_IMAGE=0
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") --target <PATH> [OPTIONS...] [EXTRA_TARGET_ARGS...]
       $(basename "$0") --reuse-soc-dir <DIR> [OPTIONS...]

Build a complete LiteNPU RISC-V Soft-Core Linux (VexRiscvSMP) deployment bundle
into <OUT_DIR> (fpga.bit, fpga.bin when available, bios.bin, opensbi.bin, Image,
rv32.dtb, rootfs.cpio.gz, boot.json, liblitenpu.so, liblitenpu_ort.so,
liblitenpu_ort_ep.so, liblitenpu_et.a, ort_plugin_runner_c, litenpu_post,
litenpu_diag, litenpu_demo, litenpu_monitor, and staged model bundle).

Board-Swapping & Target Selection:
  --target <PATH>              LiteX RISC-V Linux SoC target Python script
                               (REQUIRED unless --reuse-soc-dir is specified).
                               Example: --target targets/xc7k70t_litenpu_riscv_linux.py
  --reuse-soc-dir <DIR>        Skip target elaboration/synthesis and reuse an
                               existing LiteX SoC build directory (copies
                               csr.csv, soc.json, bios.bin, fpga.bit/fpga.bin
                               if present).
  --output-dir <DIR>           Build output directory
                               (default: ${DEFAULT_OUT_DIR}, or \$OUTPUT_DIR).
  --no-compile-gateware        Elaborate SoC Verilog + csr.csv + soc.json only;
                               skip Vivado bitstream synthesis/PnR.
  --no-compile                 Alias for --no-compile-gateware.
  --skip-host-build            Skip building liblitenpu / litenpu_post / litenpu_demo /
                               litenpu_monitor (mainly for --skip-linux-image mode).
  --skip-linux-image           Skip OpenSBI/Linux/rootfs assembly; build only SoC +
                               host/cross liblitenpu, litenpu_post, litenpu_diag,
                               litenpu_demo, litenpu_monitor, rv32.dts/dtb, and model bundle.

Model & Linux Bundle Options:
  --onnx <PATH>                Optional quantized .onnx or precompiled .pkg.bin
                               to stage into /usr/share/litenpu/model.pkg.bin
                               (default: auto-builds hardware-matched QDQ ONNX).
  --samples <N>                Number of golden samples in samples.bin (default: 4).
  --dma-pool-mb <MB>           Device-Tree reserved-memory zero-copy NPU DMA pool
                               size in MiB (default: 64).
  --dma-pool-mode <MODE>       Reserved-memory binding mode: 'carveout' (no-map,
                               default) or 'cma' (shared-dma-pool, reusable; also
                               layers configs/linux_rv32_litex_cma_dmabuf.config).
  --baudrate <N>               LiteUART serial console baudrate in DT bootargs
                               (default: 115200).

LiteNPU Hardware Architecture Flags (forwarded to <TARGET_PY> --build):
  --features <EXPR>            HWFeature capability bitmask preset or expression
                               (default: CNN). Choices: CORE_BASE, CNN, SEQ_TF,
                               VIT, CNN+LOWBIT, FULL.
  --num-cores <N>              Parallel TileEngine core instances 1..8 (default: 1).
  --tile-m <M>                 Output-stationary M tile height in rows (default: 16).
  --tile-n <N>                 Output-stationary N tile width in channels (default: 16).
  --tile-k <K>                 Reduction K sub-tile depth (default: 16).
  --simd-k <K>                 SIMD INT8 dot-product width per PE lane (default: 8).
  --lanes-n <N>                Parallel output-channel PE lanes (default: 8).
  --onchip-arena-kb <KB>       Per-core synchronous BRAM activation scratchpad in
                               KiB (AddrSpaceID=7, default: 64, 0 disables).
  --norm-max-row-bytes <BYTES> NormReduceEngine max row buffer width in bytes
                               (default: 4096).
  --npu-clk-freq <HZ>          Optional async TileEngine clock frequency in Hz.
  --sys-clk-freq <HZ>          SoC system/Wishbone clock frequency in Hz
                               (default: 100e6).
  -h, --help                   Show this help message and exit

Software Build Environment Variables:
  CROSS_CC / CC                Compiler used when --skip-linux-image is set
                               (default: \${CC:-gcc}).
  CROSS_AR / AR                Archiver used when --skip-linux-image is set.
  CROSS_CXX / CXX              C++ compiler used when --skip-linux-image is set
                               (default: derived from CROSS_CC or \${CXX:-g++}).
  RV32_CXX / RV32_CXXFLAGS     Optional RV32IMA C++ compiler/sysroot flags override
                               for liblitenpu_et.a (default: derived from RV32_CC).
  ORT_INCLUDE_DIR              ONNX Runtime SDK include dir for liblitenpu_ort_ep.so
                               (default: auto-detected from pkg-config/env.sh).
  ORT_LIB_DIR                  ONNX Runtime SDK lib dir (default: auto-detected).
  LITENPU_ENABLE_MOCK_BACKEND  Set to 1 for an opt-in host/test mock backend build
                               (default: 0; excluded from the production library).
  LITENPU_RISCV_*              System image cache overrides (see build_system_images.sh).

Examples:
  $(basename "$0") --target targets/xc7k70t_litenpu_riscv_linux.py --features CNN --num-cores 1
  $(basename "$0") --reuse-soc-dir build/soc_rv --onnx path/to/model_int8.onnx --output-dir build/rv_bundle
  $(basename "$0") --target targets/xc7k70t_litenpu_riscv_linux.py --no-compile-gateware --skip-linux-image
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
        --onnx)
            require_arg "$#" "$1"
            ONNX_PATH="$2"
            shift 2
            ;;
        --onnx=*)
            ONNX_PATH="${1#*=}"
            shift
            ;;
        --samples)
            require_arg "$#" "$1"
            SAMPLES_N="$2"
            shift 2
            ;;
        --samples=*)
            SAMPLES_N="${1#*=}"
            shift
            ;;
        --dma-pool-mb)
            require_arg "$#" "$1"
            DMA_POOL_MB="$2"
            shift 2
            ;;
        --dma-pool-mb=*)
            DMA_POOL_MB="${1#*=}"
            shift
            ;;
        --dma-pool-mode)
            require_arg "$#" "$1"
            DMA_POOL_MODE="$2"
            shift 2
            ;;
        --dma-pool-mode=*)
            DMA_POOL_MODE="${1#*=}"
            shift
            ;;
        --baudrate)
            require_arg "$#" "$1"
            BAUDRATE="$2"
            shift 2
            ;;
        --baudrate=*)
            BAUDRATE="${1#*=}"
            shift
            ;;
        --skip-linux-image)
            SKIP_LINUX_IMAGE=1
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
        --csr-csv)
            require_arg "$#" "$1"
            HAS_CSR_CSV=1
            CUSTOM_CSR_CSV="$2"
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --csr-csv=*)
            HAS_CSR_CSV=1
            CUSTOM_CSR_CSV="${1#*=}"
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --csr-json)
            require_arg "$#" "$1"
            HAS_CSR_JSON=1
            CUSTOM_CSR_JSON="$2"
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --csr-json=*)
            HAS_CSR_JSON=1
            CUSTOM_CSR_JSON="${1#*=}"
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --no-compile)
            WANT_GATEWARE=0
            EXTRA_ARGS+=("--no-compile-gateware")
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

if [[ "${DMA_POOL_MODE}" != "carveout" && "${DMA_POOL_MODE}" != "cma" ]]; then
    echo "Error: invalid --dma-pool-mode '${DMA_POOL_MODE}' (expected 'carveout' or 'cma')." >&2
    exit 1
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

if [[ -n "${ONNX_PATH}" && ! -f "${ONNX_PATH}" ]]; then
    echo "Error: --onnx model file not found: ${ONNX_PATH}" >&2
    exit 1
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

build_adapters() {
    local out_dir="$1"
    local cc="$2"
    local cxx="$3"
    local ar="$4"
    local mock="$5"
    local extra_cxxflags="${6:-}"

    echo "[build.sh] Building liblitenpu_ort.so with CC=${cc}"
    make -C "${REPO_ROOT}/driver" OUT_DIR="${out_dir}" CC="${cc}" AR="${ar}" \
        LITENPU_ENABLE_MOCK_BACKEND="${mock}" \
        ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR:-}" ORT_LIB_DIR="${ORT_LIB_DIR:-}" ort_plugin

    local ort_ep_api_available
    ort_ep_api_available="$(make -s --no-print-directory -C "${REPO_ROOT}/driver" \
        OUT_DIR="${out_dir}" CC="${cc}" AR="${ar}" \
        LITENPU_ENABLE_MOCK_BACKEND="${mock}" \
        ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR:-}" ORT_LIB_DIR="${ORT_LIB_DIR:-}" \
        print_ort_ep_api 2>/dev/null || true)"
    if [[ "${ort_ep_api_available}" == "1" ]]; then
        echo "[build.sh] Building liblitenpu_ort_ep.so with CC=${cc}"
        make -C "${REPO_ROOT}/driver" OUT_DIR="${out_dir}" CC="${cc}" AR="${ar}" \
            LITENPU_ENABLE_MOCK_BACKEND="${mock}" \
            ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR:-}" ORT_LIB_DIR="${ORT_LIB_DIR:-}" ort_plugin_ep
    else
        echo "[build.sh] Notice: ONNX Runtime >= 1.23.0 EP headers (onnxruntime_ep_c_api.h) not found; skipping liblitenpu_ort_ep.so (set ORT_INCLUDE_DIR or 'source env.sh')."
    fi

    if [[ -n "${cxx}" ]] && command -v "${cxx}" >/dev/null 2>&1; then
        echo "[build.sh] Building liblitenpu_et.a with CXX=${cxx}"
        make -C "${REPO_ROOT}/driver" OUT_DIR="${out_dir}" CC="${cc}" CXX="${cxx}" AR="${ar}" \
            LITENPU_ENABLE_MOCK_BACKEND="${mock}" EXTRA_CXXFLAGS="${extra_cxxflags}" et_backend
    else
        echo "[build.sh] Notice: C++ compiler '${cxx}' not found on PATH; skipping liblitenpu_et.a."
    fi

    echo "[build.sh] Building ort_plugin_runner_c with CC=${cc}"
    make -C "${REPO_ROOT}/adapters/onnxruntime" OUT_DIR="${out_dir}" CC="${cc}" AR="${ar}" \
        ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR:-}" ORT_LIB_DIR="${ORT_LIB_DIR:-}" runner_c
}

# 1. Stage or Elaborate/Synthesize SoC -------------------------------------------------------------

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
    for cand in \
        "${REUSE_SOC_DIR}/bios.bin" \
        "${REUSE_SOC_DIR}/software/bios/bios.bin" \
        "${REUSE_SOC_DIR}/soc/software/bios/bios.bin"; do
        copy_if_distinct "${cand}" "${OUT_DIR}/bios.bin" && break || true
    done
    BIT_CAND="$(find "${REUSE_SOC_DIR}" -maxdepth 3 -type f -name '*.bit' | sort | head -n 1 || true)"
    if [[ -n "${BIT_CAND}" && -f "${BIT_CAND}" ]]; then
        copy_if_distinct "${BIT_CAND}" "${OUT_DIR}/fpga.bit"
    fi
    BIN_CAND=""
    for bin_dir in "${REUSE_SOC_DIR}/gateware" "${REUSE_SOC_DIR}/soc/gateware"; do
        if [[ -d "${bin_dir}" ]]; then
            BIN_CAND="$(find "${bin_dir}" -maxdepth 1 -type f -name '*.bin' | sort | head -n 1 || true)"
            if [[ -n "${BIN_CAND}" ]]; then
                break
            fi
        fi
    done
    if [[ -z "${BIN_CAND}" && -f "${REUSE_SOC_DIR}/fpga.bin" ]]; then
        BIN_CAND="${REUSE_SOC_DIR}/fpga.bin"
    fi
    if [[ -n "${BIN_CAND}" && -f "${BIN_CAND}" ]]; then
        copy_if_distinct "${BIN_CAND}" "${OUT_DIR}/fpga.bin"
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
    if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
        CMD+=("${EXTRA_ARGS[@]}")
    fi
    "${CMD[@]}"

    if [[ -n "${CUSTOM_CSR_CSV}" ]]; then
        if [[ -f "${CUSTOM_CSR_CSV}" ]]; then
            copy_if_distinct "${CUSTOM_CSR_CSV}" "${OUT_DIR}/csr.csv"
        elif [[ -f "${OUT_DIR}/${CUSTOM_CSR_CSV}" ]]; then
            copy_if_distinct "${OUT_DIR}/${CUSTOM_CSR_CSV}" "${OUT_DIR}/csr.csv"
        fi
    fi
    if [[ -n "${CUSTOM_CSR_JSON}" ]]; then
        if [[ -f "${CUSTOM_CSR_JSON}" ]]; then
            copy_if_distinct "${CUSTOM_CSR_JSON}" "${OUT_DIR}/soc.json"
        elif [[ -f "${OUT_DIR}/${CUSTOM_CSR_JSON}" ]]; then
            copy_if_distinct "${OUT_DIR}/${CUSTOM_CSR_JSON}" "${OUT_DIR}/soc.json"
        fi
    fi

    if [[ -f "${OUT_DIR}/software/bios/bios.bin" ]]; then
        copy_if_distinct "${OUT_DIR}/software/bios/bios.bin" "${OUT_DIR}/bios.bin"
    fi
    if [[ -d "${OUT_DIR}/gateware" ]]; then
        BIT_CAND="$(find "${OUT_DIR}/gateware" -maxdepth 1 -type f -name '*.bit' | sort | head -n 1 || true)"
        if [[ -n "${BIT_CAND}" && -f "${BIT_CAND}" ]]; then
            copy_if_distinct "${BIT_CAND}" "${OUT_DIR}/fpga.bit"
        fi
        BIN_CAND="$(find "${OUT_DIR}/gateware" -maxdepth 1 -type f -name '*.bin' | sort | head -n 1 || true)"
        if [[ -n "${BIN_CAND}" && -f "${BIN_CAND}" ]]; then
            copy_if_distinct "${BIN_CAND}" "${OUT_DIR}/fpga.bin"
        fi
    fi
fi

# 2. Skip-Linux-Image Mode (SoC + Host/Cross Userspace SW + DTS + Optional Model Bundle) -----------

if [[ "${SKIP_LINUX_IMAGE}" -eq 1 ]]; then
    if [[ "${SKIP_HOST_SW}" -eq 0 ]]; then
        BUILD_CC="${CROSS_CC:-${CC:-gcc}}"
        if [[ -n "${CROSS_AR:-}" ]]; then
            BUILD_AR="${CROSS_AR}"
        elif [[ -n "${CROSS_CC:-}" ]] && command -v "${CROSS_CC%-gcc}-ar" >/dev/null 2>&1; then
            BUILD_AR="${CROSS_CC%-gcc}-ar"
        else
            BUILD_AR="${AR:-ar}"
        fi
        if [[ -n "${CROSS_CXX:-}" ]]; then
            BUILD_CXX="${CROSS_CXX}"
        elif [[ -n "${CROSS_CC:-}" ]] && command -v "${CROSS_CC%-gcc}-g++" >/dev/null 2>&1; then
            BUILD_CXX="${CROSS_CC%-gcc}-g++"
        else
            BUILD_CXX="${CXX:-g++}"
        fi

        if command -v "${BUILD_CC}" >/dev/null 2>&1; then
            echo "[build.sh] Building liblitenpu.{a,so}, litenpu_diag, litenpu_post, litenpu_demo, litenpu_monitor with CC=${BUILD_CC} (mock backend: ${LITENPU_ENABLE_MOCK_BACKEND:-0})"
            make -C "${REPO_ROOT}/driver" OUT_DIR="${OUT_DIR}" CC="${BUILD_CC}" AR="${BUILD_AR}" \
                LITENPU_ENABLE_MOCK_BACKEND="${LITENPU_ENABLE_MOCK_BACKEND:-0}" all
            make -C "${REPO_ROOT}/deploy/riscv_linux" \
                CC="${BUILD_CC}" \
                DRIVER_DIR="${OUT_DIR}" \
                OUT_DIR="${OUT_DIR}" \
                all
            build_adapters "${OUT_DIR}" "${BUILD_CC}" "${BUILD_CXX}" "${BUILD_AR}" \
                "${LITENPU_ENABLE_MOCK_BACKEND:-0}"
        else
            echo "[build.sh] Warning: compiler '${BUILD_CC}' not found on PATH; skipping software build." >&2
        fi
    fi

    if [[ -f "${OUT_DIR}/csr.csv" ]] && "${PYTHON_BIN}" -c "import numpy, onnx" >/dev/null 2>&1; then
        MODEL_CMD=(
            "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_model_bundle.py"
            --csr-csv "${OUT_DIR}/csr.csv"
            --out-dir "${OUT_DIR}"
            --num-samples "${SAMPLES_N}"
        )
        if [[ -n "${ONNX_PATH}" ]]; then
            MODEL_CMD+=(--onnx "${ONNX_PATH}")
        fi
        "${MODEL_CMD[@]}"
        "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_post_packages.py" \
            --csr-csv "${OUT_DIR}/csr.csv" \
            --out-dir "${OUT_DIR}/post" \
            --num-samples "${SAMPLES_N}"
    elif [[ -f "${OUT_DIR}/soc.json" ]] && "${PYTHON_BIN}" -c "import numpy, onnx" >/dev/null 2>&1; then
        "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_post_packages.py" \
            --soc-json "${OUT_DIR}/soc.json" \
            --out-dir "${OUT_DIR}/post" \
            --num-samples "${SAMPLES_N}"
    fi

    if [[ -f "${OUT_DIR}/soc.json" ]] && "${PYTHON_BIN}" -c "import litex.tools.litex_json2dts_linux" >/dev/null 2>&1; then
        DTS_CMD=(
            "${PYTHON_BIN}" "${SCRIPT_DIR}/gen_dts.py"
            --soc-json "${OUT_DIR}/soc.json"
            --out-dts "${OUT_DIR}/rv32.dts"
            --dma-pool-mb "${DMA_POOL_MB}"
            --dma-pool-mode "${DMA_POOL_MODE}"
            --baudrate "${BAUDRATE}"
        )
        if command -v dtc >/dev/null 2>&1; then
            DTS_CMD+=(--out-dtb "${OUT_DIR}/rv32.dtb")
        fi
        "${DTS_CMD[@]}"
    fi

    echo "[build.sh] RISC-V Linux partial bundle (--skip-linux-image) staged in: ${OUT_DIR}"
    exit 0
fi

# 3. Full RISC-V Linux Pipeline --------------------------------------------------------------------

[[ -f "${OUT_DIR}/csr.csv" ]] || { echo "Error: csr.csv missing in ${OUT_DIR}" >&2; exit 1; }
[[ -f "${OUT_DIR}/soc.json" ]] || { echo "Error: soc.json missing in ${OUT_DIR}" >&2; exit 1; }

SOC_OPENSBI_ADDRS="$("${PYTHON_BIN}" - "${OUT_DIR}/soc.json" <<'PY'
import json
import sys
from pathlib import Path

soc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
main_ram_base = int(soc["memories"]["main_ram"]["base"])
print(f"0x{main_ram_base:08x} 0x{main_ram_base + 0x00ef0000:08x}")
PY
)"
read -r SOC_MAIN_RAM_BASE_HEX SOC_DTB_ADDR_HEX <<< "${SOC_OPENSBI_ADDRS}"
export PYTHON_BIN

SYS_ENV_FILE="${OUT_DIR}/sys_images.env"
SYS_ENABLE_CMA_DMABUF="${LITENPU_RISCV_ENABLE_CMA_DMABUF:-0}"
if [[ "${DMA_POOL_MODE}" == "cma" ]]; then
    SYS_ENABLE_CMA_DMABUF="1"
fi
LITENPU_OPENSBI_JUMP_ADDR="${LITENPU_OPENSBI_JUMP_ADDR:-${SOC_MAIN_RAM_BASE_HEX}}" \
LITENPU_OPENSBI_FDT_ADDR="${LITENPU_OPENSBI_FDT_ADDR:-${SOC_DTB_ADDR_HEX}}" \
LITENPU_RISCV_ENABLE_CMA_DMABUF="${SYS_ENABLE_CMA_DMABUF}" \
    "${SCRIPT_DIR}/build_system_images.sh" --out-env "${SYS_ENV_FILE}"
# shellcheck disable=SC1090
source "${SYS_ENV_FILE}"

# 4. Cross-Compile Userspace Stack (liblitenpu, litenpu_diag, litenpu_post, litenpu_demo, litenpu_monitor)

TARGET_SW_DIR="${OUT_DIR}/target_sw"
mkdir -p "${TARGET_SW_DIR}"

echo "[build.sh] Cross-compiling liblitenpu, litenpu_diag, litenpu_post, litenpu_demo, litenpu_monitor (RV32IMA musl, mock backend: ${LITENPU_ENABLE_MOCK_BACKEND:-0})"
make -C "${REPO_ROOT}/driver" \
    OUT_DIR="${TARGET_SW_DIR}" \
    CC="${RV32_CC}" \
    AR="${RV32_AR}" \
    LITENPU_ENABLE_MOCK_BACKEND="${LITENPU_ENABLE_MOCK_BACKEND:-0}" \
    clean all

make -C "${REPO_ROOT}/deploy/riscv_linux" \
    CC="${RV32_CC}" \
    DRIVER_DIR="${TARGET_SW_DIR}" \
    OUT_DIR="${TARGET_SW_DIR}" \
    EXTRA_LDFLAGS='-Wl,-rpath,\$$ORIGIN:\$$ORIGIN/../lib' \
    clean all

RV32_CXX="${CROSS_CXX:-${RV32_CXX:-}}"
RV32_CXXFLAGS="${RV32_CXXFLAGS:-}"
if [[ -z "${RV32_CXX}" ]]; then
    for cand in "${RV32_CC%-gcc}-g++" riscv32-amd-linux-gnu-g++; do
        if command -v "${cand}" >/dev/null 2>&1; then
            RV32_CXX="${cand}"
            break
        fi
    done
fi
if [[ -n "${RV32_CXX}" && -z "${RV32_CXXFLAGS}" && \
    "${RV32_CXX##*/}" == "riscv32-amd-linux-gnu-g++" ]]; then
    # rv32ima/ilp32 has no multilib; point at the shared C++ config headers explicitly.
    RV32_MULTIARCH="$("${RV32_CXX}" -print-multiarch 2>/dev/null || true)"
    if [[ -z "${RV32_MULTIARCH}" ]]; then
        RV32_MULTIARCH="$("${RV32_CXX}" -dumpmachine 2>/dev/null | cut -d- -f1-3 || true)"
    fi
    RV32_CXX_INC="$("${RV32_CXX}" -E -x c++ -v /dev/null 2>&1 \
        | sed -n '/#include <...> search starts here:/,/End of search list./p' \
        | sed -n 's|^ \([^ ]*/usr/include/c++/[^ ]*\)$|\1|p' | head -n 1 || true)"
    if [[ -n "${RV32_MULTIARCH}" && -n "${RV32_CXX_INC}" && -d "${RV32_CXX_INC}/${RV32_MULTIARCH}" ]]; then
        RV32_CXXFLAGS="-march=rv32ima -mabi=ilp32 -mno-relax -isystem ${RV32_CXX_INC}/${RV32_MULTIARCH}"
    else
        RV32_CXXFLAGS="-march=rv32ima -mabi=ilp32 -mno-relax"
    fi
fi
build_adapters "${TARGET_SW_DIR}" "${RV32_CC}" "${RV32_CXX}" "${RV32_AR}" \
    "${LITENPU_ENABLE_MOCK_BACKEND:-0}" "${RV32_CXXFLAGS}"

# 5. Prepare Model & Golden Samples Bundle ---------------------------------------------------------

MODEL_CMD=(
    "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_model_bundle.py"
    --csr-csv "${OUT_DIR}/csr.csv"
    --out-dir "${OUT_DIR}"
    --num-samples "${SAMPLES_N}"
)
if [[ -n "${ONNX_PATH}" ]]; then
    MODEL_CMD+=(--onnx "${ONNX_PATH}")
fi
"${MODEL_CMD[@]}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_post_packages.py" \
    --csr-csv "${OUT_DIR}/csr.csv" \
    --out-dir "${OUT_DIR}/post" \
    --num-samples "${SAMPLES_N}"

# 6. Assemble Rootfs & Pack rootfs.cpio.gz ---------------------------------------------------------

ROOTFS_DIR="${OUT_DIR}/rootfs"
rm -rf "${ROOTFS_DIR}"
mkdir -p "${ROOTFS_DIR}"
cp -a "${BUSYBOX_ROOT}/." "${ROOTFS_DIR}/"

mkdir -p \
    "${ROOTFS_DIR}/bin" \
    "${ROOTFS_DIR}/sbin" \
    "${ROOTFS_DIR}/etc" \
    "${ROOTFS_DIR}/proc" \
    "${ROOTFS_DIR}/sys" \
    "${ROOTFS_DIR}/dev" \
    "${ROOTFS_DIR}/dev/pts" \
    "${ROOTFS_DIR}/root" \
    "${ROOTFS_DIR}/tmp" \
    "${ROOTFS_DIR}/lib" \
    "${ROOTFS_DIR}/lib/modules" \
    "${ROOTFS_DIR}/usr/bin" \
    "${ROOTFS_DIR}/usr/lib" \
    "${ROOTFS_DIR}/usr/include/litenpu" \
    "${ROOTFS_DIR}/usr/share/litenpu" \
    "${ROOTFS_DIR}/usr/share/litenpu/post"

cp -f "${SCRIPT_DIR}/rootfs_overlay/init" "${ROOTFS_DIR}/init"
chmod 0755 "${ROOTFS_DIR}/init"

LIBC_SO_SRC=""
for cand in "${RV32_SYSROOT}/usr/lib/libc.so" "${RV32_SYSROOT}/lib/libc.so"; do
    if [[ -f "${cand}" ]]; then
        LIBC_SO_SRC="${cand}"
        break
    fi
done
[[ -n "${LIBC_SO_SRC}" ]] || { echo "Error: musl libc.so not found in RV32_SYSROOT=${RV32_SYSROOT}" >&2; exit 1; }
cp -fL "${LIBC_SO_SRC}" "${ROOTFS_DIR}/lib/libc.so"
chmod 0755 "${ROOTFS_DIR}/lib/libc.so"
ln -sf libc.so "${ROOTFS_DIR}/lib/ld-musl-riscv32-sf.so.1"
ln -sf ../../lib/libc.so "${ROOTFS_DIR}/usr/lib/libc.so"
printf '/usr/lib\n/lib\n' > "${ROOTFS_DIR}/etc/ld-musl-riscv32-sf.path"

if [[ -n "${KERNEL_BUILD_DIR:-}" && -f "${KERNEL_BUILD_DIR}/.config" && -d "${REPO_ROOT}/driver/kernel" ]]; then
    echo "[build.sh] Building kernel module litenpu_npu.ko"
    mkdir -p "${OUT_DIR}/kernel_npu"
    make -C "${REPO_ROOT}/driver/kernel" \
        KDIR="${KERNEL_BUILD_DIR}" \
        ARCH=riscv \
        CROSS_COMPILE="${KERNEL_CROSS_COMPILE}" \
        KERNEL_CC="${KERNEL_CC:-}" \
        KERNEL_LD="${KERNEL_LD:-}" \
        OUT_DIR="${OUT_DIR}/kernel_npu" \
        clean modules
    if [[ -f "${OUT_DIR}/kernel_npu/litenpu_npu.ko" ]]; then
        cp -f "${OUT_DIR}/kernel_npu/litenpu_npu.ko" "${ROOTFS_DIR}/lib/modules/litenpu_npu.ko"
        if command -v "${KERNEL_CROSS_COMPILE}strip" >/dev/null 2>&1; then
            "${KERNEL_CROSS_COMPILE}strip" --strip-unneeded "${ROOTFS_DIR}/lib/modules/litenpu_npu.ko"
        fi
        copy_if_distinct "${ROOTFS_DIR}/lib/modules/litenpu_npu.ko" "${OUT_DIR}/litenpu_npu.ko"
    fi
elif [[ -f "${MODULES_DIR}/litenpu_npu.ko" ]]; then
    cp -f "${MODULES_DIR}/litenpu_npu.ko" "${ROOTFS_DIR}/lib/modules/litenpu_npu.ko"
    copy_if_distinct "${MODULES_DIR}/litenpu_npu.ko" "${OUT_DIR}/litenpu_npu.ko"
fi

if [[ ! -f "${ROOTFS_DIR}/lib/modules/litenpu_npu.ko" ]]; then
    echo "Error: litenpu_npu.ko is required by the NPU character-device backend, which could neither be built (KERNEL_BUILD_DIR='${KERNEL_BUILD_DIR:-}' missing .config) nor found in MODULES_DIR='${MODULES_DIR:-}'." >&2
    echo "       Provide LITENPU_RISCV_KERNEL_BUILD_DIR or include litenpu_npu.ko in LITENPU_RISCV_MODULES_DIR." >&2
    exit 1
fi

cp -f "${TARGET_SW_DIR}/liblitenpu.so" "${ROOTFS_DIR}/usr/lib/liblitenpu.so"
cp -f "${TARGET_SW_DIR}/liblitenpu.a" "${ROOTFS_DIR}/usr/lib/liblitenpu.a"
for lib_name in liblitenpu_ort.so liblitenpu_ort_ep.so liblitenpu_et.a; do
    if [[ -f "${TARGET_SW_DIR}/${lib_name}" ]]; then
        cp -f "${TARGET_SW_DIR}/${lib_name}" "${ROOTFS_DIR}/usr/lib/${lib_name}"
    fi
done
cp -f "${REPO_ROOT}/driver/include/litenpu.h" "${ROOTFS_DIR}/usr/include/litenpu/"

for bin_name in litenpu_post litenpu_diag litenpu_demo litenpu_monitor; do
    cp -f "${TARGET_SW_DIR}/${bin_name}" "${ROOTFS_DIR}/usr/bin/${bin_name}"
    chmod 0755 "${ROOTFS_DIR}/usr/bin/${bin_name}"
done
if [[ -f "${TARGET_SW_DIR}/ort_plugin_runner_c" ]]; then
    cp -f "${TARGET_SW_DIR}/ort_plugin_runner_c" "${ROOTFS_DIR}/usr/bin/ort_plugin_runner_c"
    chmod 0755 "${ROOTFS_DIR}/usr/bin/ort_plugin_runner_c"
fi

if command -v "${RV32_STRIP}" >/dev/null 2>&1; then
    RV32_STRIP_FILES=(
        "${ROOTFS_DIR}/lib/libc.so"
        "${ROOTFS_DIR}/usr/lib/liblitenpu.so"
        "${ROOTFS_DIR}/usr/bin/litenpu_post"
        "${ROOTFS_DIR}/usr/bin/litenpu_diag"
        "${ROOTFS_DIR}/usr/bin/litenpu_demo"
        "${ROOTFS_DIR}/usr/bin/litenpu_monitor"
    )
    for lib_name in liblitenpu_ort.so liblitenpu_ort_ep.so; do
        if [[ -f "${ROOTFS_DIR}/usr/lib/${lib_name}" ]]; then
            RV32_STRIP_FILES+=("${ROOTFS_DIR}/usr/lib/${lib_name}")
        fi
    done
    if [[ -f "${ROOTFS_DIR}/usr/bin/ort_plugin_runner_c" ]]; then
        RV32_STRIP_FILES+=("${ROOTFS_DIR}/usr/bin/ort_plugin_runner_c")
    fi
    "${RV32_STRIP}" --strip-unneeded "${RV32_STRIP_FILES[@]}" 2>/dev/null || true
fi

for mf in model.onnx model.pkg.bin samples.bin model_info.json; do
    if [[ -f "${OUT_DIR}/${mf}" ]]; then
        cp -f "${OUT_DIR}/${mf}" "${ROOTFS_DIR}/usr/share/litenpu/${mf}"
    fi
done
if [[ -d "${OUT_DIR}/post" ]]; then
    cp -rf "${OUT_DIR}/post/." "${ROOTFS_DIR}/usr/share/litenpu/post/"
fi

cat > "${ROOTFS_DIR}/etc/passwd" <<'EOF'
root:x:0:0:root:/root:/bin/sh
EOF
cat > "${ROOTFS_DIR}/etc/group" <<'EOF'
root:x:0:
EOF
printf 'litenpu-rv32\n' > "${ROOTFS_DIR}/etc/hostname"
cat > "${ROOTFS_DIR}/etc/inittab" <<'EOF'
::sysinit:/init
ttyLXU0::respawn:/bin/sh
::ctrlaltdel:/sbin/reboot
::shutdown:/bin/umount -a -r
EOF

mknod -m 600 "${ROOTFS_DIR}/dev/console" c 5 1 2>/dev/null || true
mknod -m 666 "${ROOTFS_DIR}/dev/null" c 1 3 2>/dev/null || true
mknod -m 666 "${ROOTFS_DIR}/dev/zero" c 1 5 2>/dev/null || true

(
    cd "${ROOTFS_DIR}"
    find . -print0 | LC_ALL=C sort -z | cpio --null -ov --format=newc 2>/dev/null | gzip -9 > "${OUT_DIR}/rootfs.cpio.gz"
)

# 7. Stage System Images & Top-Level Inspection Artifacts -------------------------------------------

copy_if_distinct "${OPENSBI_BIN}" "${OUT_DIR}/opensbi.bin"
copy_if_distinct "${KERNEL_IMAGE}" "${OUT_DIR}/Image"
for art in liblitenpu.so liblitenpu.a litenpu_post litenpu_diag litenpu_demo litenpu_monitor; do
    copy_if_distinct "${TARGET_SW_DIR}/${art}" "${OUT_DIR}/${art}"
done
for art in liblitenpu_ort.so liblitenpu_ort_ep.so liblitenpu_et.a ort_plugin_runner_c; do
    if [[ -f "${TARGET_SW_DIR}/${art}" ]]; then
        copy_if_distinct "${TARGET_SW_DIR}/${art}" "${OUT_DIR}/${art}"
    fi
done

# 8. Generate Device Tree (.dts/.dtb) & Validate Memory Layout + Write boot.json -------------------

INITRD_START_HEX="$("${PYTHON_BIN}" - "${OUT_DIR}/soc.json" <<'PY'
import json
import sys
from pathlib import Path

soc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
main_ram_base = int(soc["memories"]["main_ram"]["base"])
print(f"0x{main_ram_base + 0x01000000:08x}")
PY
)"

"${PYTHON_BIN}" "${SCRIPT_DIR}/gen_dts.py" \
    --soc-json "${OUT_DIR}/soc.json" \
    --out-dts "${OUT_DIR}/rv32.dts" \
    --out-dtb "${OUT_DIR}/rv32.dtb" \
    --dma-pool-mb "${DMA_POOL_MB}" \
    --dma-pool-mode "${DMA_POOL_MODE}" \
    --baudrate "${BAUDRATE}" \
    --initrd-start "${INITRD_START_HEX}" \
    --initrd-file "${OUT_DIR}/rootfs.cpio.gz"

"${PYTHON_BIN}" - "${OUT_DIR}" "${DMA_POOL_MB}" "${DMA_POOL_MODE}" "${OPENSBI_JUMP_ADDR:-0x40000000}" "${OPENSBI_FDT_ADDR:-0x40ef0000}" <<'PY'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
dma_pool_mb = int(sys.argv[2])
dma_pool_mode = sys.argv[3]
opensbi_jump_addr = int(sys.argv[4], 0)
opensbi_fdt_addr = int(sys.argv[5], 0)

soc = json.loads((out_dir / "soc.json").read_text(encoding="utf-8"))
main_ram_base = int(soc["memories"]["main_ram"]["base"])
main_ram_size = int(soc["memories"]["main_ram"]["size"])

image_addr   = main_ram_base + 0x00000000
dtb_addr     = main_ram_base + 0x00ef0000
opensbi_addr = main_ram_base + 0x00f00000
initrd_addr  = main_ram_base + 0x01000000

if opensbi_jump_addr != image_addr:
    raise SystemExit(
        f"Error: OpenSBI FW_JUMP_ADDR (0x{opensbi_jump_addr:08x}) != main_ram_base "
        f"(0x{image_addr:08x}); rebuild OpenSBI with LITENPU_OPENSBI_JUMP_ADDR=0x{image_addr:08x}."
    )
if opensbi_fdt_addr != dtb_addr:
    raise SystemExit(
        f"Error: OpenSBI FW_JUMP_FDT_ADDR (0x{opensbi_fdt_addr:08x}) != rv32.dtb addr "
        f"(0x{dtb_addr:08x}); rebuild OpenSBI with LITENPU_OPENSBI_FDT_ADDR=0x{dtb_addr:08x}."
    )

image_sz   = (out_dir / "Image").stat().st_size
dtb_sz     = (out_dir / "rv32.dtb").stat().st_size
opensbi_sz = (out_dir / "opensbi.bin").stat().st_size
initrd_sz  = (out_dir / "rootfs.cpio.gz").stat().st_size

if image_sz >= 0x00ef0000:
    raise SystemExit(f"Error: Image ({image_sz} B) exceeds 0x00ef0000 slot before rv32.dtb.")
if dtb_sz >= 0x00010000:
    raise SystemExit(f"Error: rv32.dtb ({dtb_sz} B) exceeds 0x00010000 slot before opensbi.bin.")
if opensbi_sz >= 0x00100000:
    raise SystemExit(f"Error: opensbi.bin ({opensbi_sz} B) exceeds 0x00100000 slot before rootfs.cpio.gz.")

if dma_pool_mode == "cma":
    cma_align = 4 * 1024 * 1024
    pool_bytes = min(dma_pool_mb * 1024 * 1024, main_ram_size // 4) & ~(cma_align - 1)
    pool_base = (main_ram_base + main_ram_size - pool_bytes) & ~(cma_align - 1)
else:
    pool_bytes = min(dma_pool_mb * 1024 * 1024, main_ram_size // 4) & ~0xFFF
    pool_base = main_ram_base + main_ram_size - pool_bytes
if initrd_addr + initrd_sz > pool_base:
    raise SystemExit(
        f"Error: rootfs.cpio.gz [0x{initrd_addr:08x}, 0x{initrd_addr + initrd_sz:08x}) "
        f"collides with reserved-memory DMA pool [0x{pool_base:08x}, 0x{pool_base + pool_bytes:08x})."
    )

# opensbi.bin MUST be listed last so LiteX BIOS jumps to OpenSBI!
boot_map = {
    "Image": f"0x{image_addr:08x}",
    "rv32.dtb": f"0x{dtb_addr:08x}",
    "rootfs.cpio.gz": f"0x{initrd_addr:08x}",
    "opensbi.bin": f"0x{opensbi_addr:08x}",
    "bootargs": {"addr": f"0x{opensbi_addr:08x}"},
}
(out_dir / "boot.json").write_text(json.dumps(boot_map, indent=2) + "\n", encoding="utf-8")

print(
    f"[build.sh] Memory map verified: Image={image_sz}B@0x{image_addr:08x}, "
    f"dtb={dtb_sz}B@0x{dtb_addr:08x}, initrd={initrd_sz}B@0x{initrd_addr:08x}, "
    f"opensbi={opensbi_sz}B@0x{opensbi_addr:08x}, dma_pool=[0x{pool_base:08x},0x{pool_base+pool_bytes:08x})"
)
PY

echo "[build.sh] RISC-V Linux deployment bundle staged in: ${OUT_DIR}"
