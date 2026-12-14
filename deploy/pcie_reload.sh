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
#      or use explicit `--bdf <0000:xx:00.0>` (which must itself be a `10ee:*` non-bridge endpoint unless
#      `--force`); unbind bound driver and remove from `/sys/bus/pci`.
#   2. Program FPGA volatile SRAM via `openFPGALoader -c <cable> <bitstream>` (NEVER writes SPI flash).
#      The cable is `--cable`, else the target's `jtag_cable` (`hw_manifest.json` / `bundle_manifest.json`
#      / `csr.csv` constant `litenpu_jtag_cable`) found next to or above the bitstream; there is no
#      board default.
#   3. Wait `--settle-sec` (default 1s) for PCIe link training & onboard ROM DDR2 + 0-ULP self-test.
#   4. Trigger `/sys/bus/pci/rescan` and display enumerated Endpoint link status (`lspci`).
#

set -euo pipefail

BITSTREAM=""
BDF=""
BDF_GIVEN=0
CABLE=""
CABLE_GIVEN=0
SETTLE_SEC="1"
DRY_RUN=0
FORCE=0
PYTHON_BIN="${PYTHON_BIN:-python3}"
# Sysfs PCI device directory (override for tests with a fixture tree; `rescan` lives in its parent).
SYSFS_PCI_DEVICES="${LITENPU_SYSFS_PCI_ROOT:-/sys/bus/pci/devices}"
SYSFS_PCI_RESCAN="${SYSFS_PCI_DEVICES%/*}/rescan"

usage() {
    cat <<EOF
Usage: $(basename "$0") --bitstream <PATH> [OPTIONS]

Safely hot-reload a LiteNPU PCIe FPGA bitstream into volatile SRAM on a single-host setup.

Options:
  --bitstream <PATH>     Path to FPGA SRAM bitstream (.bit) [required unless --dry-run]
  --bdf <0000:xx:00.0>   PCIe Bus:Device.Function (auto-detects 10ee:* non-bridge endpoint if omitted).
                         An explicit BDF that is enumerated must be a 10ee:* non-bridge endpoint.
  --force                Allow an explicit --bdf that is not a 10ee:* non-bridge endpoint (DANGEROUS)
  --cable <NAME>         openFPGALoader JTAG cable name (default: the target's jtag_cable read from
                         hw_manifest.json / bundle_manifest.json / csr.csv next to or above the bitstream;
                         required when that metadata is absent)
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
            BDF_GIVEN=1
            shift 2
            ;;
        --bdf=*)
            BDF="${1#*=}"
            BDF_GIVEN=1
            shift
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --cable)
            if [[ $# -lt 2 ]]; then
                echo "Error: --cable requires a cable name." >&2
                exit 1
            fi
            CABLE="$2"
            CABLE_GIVEN=1
            shift 2
            ;;
        --cable=*)
            CABLE="${1#*=}"
            CABLE_GIVEN=1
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

if [[ "${CABLE_GIVEN}" -eq 1 && -z "${CABLE}" ]]; then
    echo "Error: --cable requires a non-empty cable name." >&2
    exit 1
fi

if [[ "${BDF_GIVEN}" -eq 1 && -z "${BDF}" ]]; then
    echo "Error: --bdf requires a non-empty PCIe BDF (e.g. 0000:01:00.0)." >&2
    exit 1
fi

# JTAG cable resolution -------------------------------------------------------------------------
# Print the first `jtag_cable` found in `<dir>/{hw,bundle}_manifest.json` or the `litenpu_jtag_cable`
# constant row of `<dir>/csr.csv` (`constant,litenpu_jtag_cable,<value>,`); return 1 when absent.
read_cable_from_dir() {
    local dir="$1" mf val
    for mf in hw_manifest.json bundle_manifest.json; do
        if [[ -f "${dir}/${mf}" ]]; then
            val="$("${PYTHON_BIN}" -I -c '
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    d = {}
v = (d.get("jtag_cable") or d.get("litenpu_jtag_cable")) if isinstance(d, dict) else None
print(v if isinstance(v, str) else "")
' "${dir}/${mf}" 2>/dev/null || true)"
            if [[ -n "${val}" ]]; then
                printf '%s\n' "${val}"
                return 0
            fi
        fi
    done
    if [[ -f "${dir}/csr.csv" ]]; then
        val="$(awk -F, '$1 == "constant" && tolower($2) == "litenpu_jtag_cable" { gsub(/^[ \t"]+|[ \t"\r]+$/, "", $3); print $3; exit }' "${dir}/csr.csv" || true)"
        if [[ -n "${val}" ]]; then
            printf '%s\n' "${val}"
            return 0
        fi
    fi
    return 1
}

# Resolve `--cable`, else the target metadata beside/above the bitstream. There is intentionally no
# board default; old builds without `jtag_cable` metadata must pass `--cable`.
resolve_cable() {
    local bit_dir val dir
    if [[ -n "${CABLE}" ]]; then
        printf '%s\n' "${CABLE}"
        return 0
    fi
    if [[ -f "${BITSTREAM}" ]]; then
        bit_dir="$(cd "$(dirname "${BITSTREAM}")" && pwd)"
        for dir in "${bit_dir}" "$(dirname "${bit_dir}")"; do
            if val="$(read_cable_from_dir "${dir}")"; then
                printf '%s\n' "${val}"
                return 0
            fi
        done
    fi
    return 1
}

if ! CABLE="$(resolve_cable)"; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN] Warning: JTAG cable not resolvable (no --cable and no jtag_cable metadata near '${BITSTREAM}'); a real run requires --cable." >&2
        CABLE="<jtag-cable>"
    else
        echo "Error: Cannot determine the JTAG cable for '${BITSTREAM}': pass --cable <NAME> (no jtag_cable in hw_manifest.json / bundle_manifest.json / csr.csv next to or above the bitstream; builds without this metadata are unsupported)." >&2
        exit 1
    fi
elif [[ ! "${CABLE}" =~ ^[A-Za-z0-9][A-Za-z0-9._+-]*$ ]]; then
    echo "Error: Invalid JTAG cable name '${CABLE}'." >&2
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

# An explicit BDF bypasses auto-discovery, so apply the same predicate (vendor `10ee`, class not `06xx`)
# before this root script unbinds/removes it. Not-yet-enumerated BDFs have nothing to check or remove.
validate_explicit_bdf() {
    local bdf="$1" dev="${SYSFS_PCI_DEVICES}/$1" vendor class
    if [[ ! -e "${dev}" ]]; then
        return 0
    fi
    vendor="$(tr 'A-F' 'a-f' 2>/dev/null < "${dev}/vendor" | tr -d '[:space:]' || true)"
    class="$(tr 'A-F' 'a-f' 2>/dev/null < "${dev}/class" | tr -d '[:space:]' || true)"
    if [[ "${vendor}" == "0x10ee" && -n "${class}" && "${class}" != 0x06* ]]; then
        return 0
    fi
    if [[ "${FORCE}" -eq 1 ]]; then
        echo "[PCIE-RELOAD] Warning: --force: ${bdf} is not a Xilinx endpoint (vendor='${vendor:-?}', class='${class:-?}')." >&2
        return 0
    fi
    echo "Error: ${bdf} is not a Xilinx PCIe endpoint (vendor='${vendor:-?}', class='${class:-?}'; expected vendor 0x10ee and a non-bridge class, not 0x06xxxx). Refusing to unbind/remove it; pass --force to override." >&2
    return 1
}

if [[ "${BDF_GIVEN}" -eq 1 ]]; then
    TARGET_BDF="$(normalize_bdf "${BDF}")"
    if [[ ! "${TARGET_BDF}" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        echo "Error: Invalid --bdf '${BDF}' (expected 0000:xx:xx.x or xx:xx.x)." >&2
        exit 1
    fi
    validate_explicit_bdf "${TARGET_BDF}" || exit 1
else
    TARGET_BDF="$(detect_xilinx_endpoint_bdf)"
fi

echo "[PCIE-RELOAD] Bitstream : ${BITSTREAM}"
echo "[PCIE-RELOAD] JTAG Cable: ${CABLE} (volatile SRAM load only)"
echo "[PCIE-RELOAD] Target BDF: ${TARGET_BDF:-<none currently enumerated>}"

# Step 1: Unbind driver (if bound) and remove existing PCIe Endpoint before JTAG reload.
if [[ -n "${TARGET_BDF}" && -e "${SYSFS_PCI_DEVICES}/${TARGET_BDF}" ]]; then
    if [[ -L "${SYSFS_PCI_DEVICES}/${TARGET_BDF}/driver" ]]; then
        DRV_NAME="$(basename "$(readlink -f "${SYSFS_PCI_DEVICES}/${TARGET_BDF}/driver")")"
        echo "[PCIE-RELOAD] Unbinding driver '${DRV_NAME}' from ${TARGET_BDF}"
        run_or_echo "printf '%s' '${TARGET_BDF}' > '${SYSFS_PCI_DEVICES}/${TARGET_BDF}/driver/unbind'"
    fi
    echo "[PCIE-RELOAD] Removing PCIe device ${SYSFS_PCI_DEVICES}/${TARGET_BDF}"
    run_or_echo "echo 1 > '${SYSFS_PCI_DEVICES}/${TARGET_BDF}/remove'"
elif [[ "${DRY_RUN}" -eq 1 ]]; then
    SIM_BDF="${TARGET_BDF:-0000:01:00.0}"
    echo "[DRY-RUN] (if ${SYSFS_PCI_DEVICES}/${SIM_BDF} exists) unbind driver & echo 1 > ${SYSFS_PCI_DEVICES}/${SIM_BDF}/remove"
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
run_or_echo "echo 1 > '${SYSFS_PCI_RESCAN}'"

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] lspci -nn -d 10ee: && lspci -vv -s \"${TARGET_BDF:-<detected 10ee: endpoint BDF>}\""
    exit 0
fi

NEW_BDF=""
if [[ -n "${TARGET_BDF}" ]]; then
    if [[ -e "${SYSFS_PCI_DEVICES}/${TARGET_BDF}" ]]; then
        NEW_BDF="${TARGET_BDF}"
    else
        echo "Error: Target PCIe Endpoint ${TARGET_BDF} did not re-enumerate at ${SYSFS_PCI_DEVICES}/${TARGET_BDF} after rescan." >&2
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
