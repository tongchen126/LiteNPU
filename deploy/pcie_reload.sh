#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Safe Single-Host Volatile JTAG SRAM PCIe Hot-Reload Helper (`deploy/pcie_reload.sh`).
#
# Sequence:
#   1. Locate existing Xilinx/LitePCIe Endpoint (`10ee:*`, strictly excluding `06xx` PCI/Host bridges)
#      or use explicit `--bdf <0000:xx:00.0>`; unbind bound driver and remove from `/sys/bus/pci`.
#   2. Program FPGA volatile SRAM via `openFPGALoader -c <cable> <bitstream>` (NEVER writes SPI flash).
#   3. Wait `--settle-sec` (default 1s) for PCIe link training & onboard ROM DDR2 + 0-ULP self-test.
#   4. Trigger `/sys/bus/pci/rescan` and display enumerated Endpoint link status (`lspci`).
#

set -euo pipefail

BITSTREAM=""
BDF=""
CABLE="digilent_hs2"
SETTLE_SEC="1"
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $(basename "$0") --bitstream <PATH> [OPTIONS]

Safely hot-reload a LiteNPU PCIe FPGA bitstream into volatile SRAM on a single-host setup.

Options:
  --bitstream <PATH>     Path to FPGA SRAM bitstream (.bit) [required unless --dry-run]
  --bdf <0000:xx:00.0>   PCIe Bus:Device.Function (auto-detects 10ee:* non-bridge endpoint if omitted)
  --cable <NAME>         openFPGALoader JTAG cable name (default: ${CABLE})
  --settle-sec <SEC>     Post-load wait for ROM DDR2 calibration & link training (default: ${SETTLE_SEC})
  --dry-run              Print planned PCIe unbind/remove, SRAM JTAG load, and rescan actions without executing
  -h, --help             Show this help message and exit

Safety:
  Strictly performs volatile SRAM programming (openFPGALoader without -f/--flash).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --bitstream)
            if [[ $# -lt 2 ]]; then
                echo "Error: --bitstream requires a file path argument." >&2
                exit 1
            fi
            BITSTREAM="$2"
            shift 2
            ;;
        --bitstream=*)
            BITSTREAM="${1#*=}"
            shift
            ;;
        --bdf)
            if [[ $# -lt 2 ]]; then
                echo "Error: --bdf requires a PCIe BDF argument (e.g. 0000:01:00.0)." >&2
                exit 1
            fi
            BDF="$2"
            shift 2
            ;;
        --bdf=*)
            BDF="${1#*=}"
            shift
            ;;
        --cable)
            if [[ $# -lt 2 ]]; then
                echo "Error: --cable requires a cable name." >&2
                exit 1
            fi
            CABLE="$2"
            shift 2
            ;;
        --cable=*)
            CABLE="${1#*=}"
            shift
            ;;
        --settle-sec)
            if [[ $# -lt 2 ]]; then
                echo "Error: --settle-sec requires a numeric seconds value." >&2
                exit 1
            fi
            SETTLE_SEC="$2"
            shift 2
            ;;
        --settle-sec=*)
            SETTLE_SEC="${1#*=}"
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -f|--flash|--write-flash)
            echo "Error: Flash programming is forbidden in pcie_reload.sh (volatile SRAM load only)." >&2
            exit 1
            ;;
        *)
            echo "Error: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "${BITSTREAM}" ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        BITSTREAM="<DRY_RUN_BITSTREAM.bit>"
    else
        echo "Error: --bitstream <PATH> is required." >&2
        usage >&2
        exit 1
    fi
fi

if [[ "${DRY_RUN}" -eq 0 && ! -f "${BITSTREAM}" ]]; then
    echo "Error: Bitstream file not found: ${BITSTREAM}" >&2
    exit 1
fi

if [[ ! "${SETTLE_SEC}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "Error: --settle-sec must be a non-negative number (got '${SETTLE_SEC}')." >&2
    exit 1
fi

normalize_bdf() {
    local raw="$1"
    if [[ "${raw}" =~ ^[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$ ]]; then
        printf '0000:%s\n' "${raw,,}"
    else
        printf '%s\n' "${raw,,}"
    fi
}

list_xilinx_endpoints() {
    if ! command -v lspci >/dev/null 2>&1; then
        return 0
    fi
    # Format of `lspci -Dn`: `<domain:bus:dev.fn> <class_hex>: <vendor:device> ...`
    # Filter strictly for vendor `10ee:` AND exclude all Bridge classes (`06xx`, e.g. 0600/0604).
    lspci -Dn 2>/dev/null | awk '$2 !~ /^06/ && tolower($3) ~ /^10ee:/ { print tolower($1), tolower($3) }'
}

detect_xilinx_endpoint_bdf() {
    local lines count
    lines="$(list_xilinx_endpoints)"
    if [[ -z "${lines}" ]]; then
        return 0
    fi
    count="$(awk 'END { print NR }' <<<"${lines}")"
    if [[ "${count}" -gt 1 ]]; then
        {
            echo "Error: Multiple Xilinx PCIe endpoints detected (${count}); specify --bdf <BDF>:"
            while IFS= read -r line; do
                echo "  ${line}"
            done <<<"${lines}"
        } >&2
        return 1
    fi
    awk 'NR == 1 { print $1; exit }' <<<"${lines}"
}

run_or_echo() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN] $*"
    else
        echo "[PCIE-RELOAD] $*"
        eval "$@"
    fi
}

if [[ -n "${BDF}" ]]; then
    TARGET_BDF="$(normalize_bdf "${BDF}")"
    if [[ ! "${TARGET_BDF}" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        echo "Error: Invalid --bdf '${BDF}' (expected 0000:xx:xx.x or xx:xx.x)." >&2
        exit 1
    fi
else
    TARGET_BDF="$(detect_xilinx_endpoint_bdf)"
fi

echo "[PCIE-RELOAD] Bitstream : ${BITSTREAM}"
echo "[PCIE-RELOAD] JTAG Cable: ${CABLE} (volatile SRAM load only)"
echo "[PCIE-RELOAD] Target BDF: ${TARGET_BDF:-<none currently enumerated>}"

# Step 1: Unbind driver (if bound) and remove existing PCIe Endpoint before JTAG reload.
if [[ -n "${TARGET_BDF}" && -e "/sys/bus/pci/devices/${TARGET_BDF}" ]]; then
    if [[ -L "/sys/bus/pci/devices/${TARGET_BDF}/driver" ]]; then
        DRV_NAME="$(basename "$(readlink -f "/sys/bus/pci/devices/${TARGET_BDF}/driver")")"
        echo "[PCIE-RELOAD] Unbinding driver '${DRV_NAME}' from ${TARGET_BDF}"
        run_or_echo "printf '%s' '${TARGET_BDF}' > '/sys/bus/pci/devices/${TARGET_BDF}/driver/unbind'"
    fi
    echo "[PCIE-RELOAD] Removing PCIe device /sys/bus/pci/devices/${TARGET_BDF}"
    run_or_echo "echo 1 > '/sys/bus/pci/devices/${TARGET_BDF}/remove'"
elif [[ "${DRY_RUN}" -eq 1 ]]; then
    SIM_BDF="${TARGET_BDF:-0000:01:00.0}"
    echo "[DRY-RUN] (if /sys/bus/pci/devices/${SIM_BDF} exists) unbind driver & echo 1 > /sys/bus/pci/devices/${SIM_BDF}/remove"
fi

# Step 2: Load FPGA bitstream into volatile SRAM via openFPGALoader (NEVER flash).
if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] openFPGALoader -c \"${CABLE}\" \"${BITSTREAM}\""
else
    if ! command -v openFPGALoader >/dev/null 2>&1; then
        echo "Error: openFPGALoader not found in PATH." >&2
        exit 1
    fi
    echo "[PCIE-RELOAD] Loading volatile SRAM via openFPGALoader -c ${CABLE} ..."
    openFPGALoader -c "${CABLE}" "${BITSTREAM}"
fi

# Step 3: Allow onboard Boot ROM to calibrate DDR2 & complete 0-ULP self-test + PCIe link training.
run_or_echo "sleep ${SETTLE_SEC}"

# Step 4: Trigger Linux PCIe bus rescan and report link status.
run_or_echo "echo 1 > /sys/bus/pci/rescan"

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] lspci -nn -d 10ee: && lspci -vv -s \"\${DETECTED_BDF}\""
    exit 0
fi

NEW_BDF=""
if [[ -n "${TARGET_BDF}" ]]; then
    if [[ -e "/sys/bus/pci/devices/${TARGET_BDF}" ]]; then
        NEW_BDF="${TARGET_BDF}"
    else
        echo "Error: Target PCIe Endpoint ${TARGET_BDF} did not re-enumerate at /sys/bus/pci/devices/${TARGET_BDF} after rescan." >&2
        if command -v lspci >/dev/null 2>&1; then
            lspci -nn -d 10ee: >&2 || true
        fi
        exit 1
    fi
else
    NEW_BDF="$(detect_xilinx_endpoint_bdf)"
fi

if [[ -z "${NEW_BDF}" ]]; then
    echo "[PCIE-RELOAD] Warning: No 10ee:* PCIe Endpoint detected after rescan." >&2
    if command -v lspci >/dev/null 2>&1; then
        lspci -nn -d 10ee: >&2 || true
    fi
    exit 1
fi

if command -v lspci >/dev/null 2>&1; then
    echo "[PCIE-RELOAD] Re-enumerated Endpoint: ${NEW_BDF}"
    lspci -nn -s "${NEW_BDF}"
    lspci -vv -s "${NEW_BDF}" 2>/dev/null | grep -E "LnkCap:|LnkSta:|Region 0:" || true
fi
