#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Generate a Linux Device-Tree Source (`.dts`) and optional compiled `.dtb`
# for LiteNPU RISC-V Soft-Core Linux (VexRiscvSMP) from LiteX `soc.json`.
#

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

_SCRIPT_DIR   = Path(__file__).resolve().parent
_LITENPU_ROOT = _SCRIPT_DIR.parents[1]
_LITEX_PARENT = _LITENPU_ROOT.parent

if str(_LITEX_PARENT) not in sys.path:
    sys.path.insert(0, str(_LITEX_PARENT))

_litenpu_common = None
try:
    if importlib.util.find_spec("litenpu") is None:
        _spec = importlib.util.spec_from_file_location(
            "litenpu",
            str(_LITENPU_ROOT / "__init__.py"),
            submodule_search_locations=[str(_LITENPU_ROOT)],
        )
        if _spec is not None and _spec.loader is not None:
            _mod = importlib.util.module_from_spec(_spec)
            sys.modules["litenpu"] = _mod
            _spec.loader.exec_module(_mod)
    from litenpu import common as _litenpu_common
except Exception:
    _litenpu_common = None

try:
    from litex.tools.litex_json2dts_linux import generate_dts as _litex_generate_dts
except ImportError:
    _litex_generate_dts = None


# DTS Parsing & Patching Helpers -------------------------------------------------------------------

def _find_matching_brace(text: str, open_pos: int) -> int:
    """Return index of the matching `}` for the `{` at `open_pos`, skipping strings and comments."""
    depth = 0
    i = open_pos
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                nl = text.find("\n", i + 2)
                i = n if nl == -1 else nl + 1
                continue
            if nxt == "*":
                end = text.find("*/", i + 2)
                i = n if end == -1 else end + 2
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("Unbalanced braces in DTS text.")


def _find_node_span(dts: str, node_name: str) -> tuple[int, int, str]:
    """Locate `<node_name> { ... }` and return `(open_brace_idx, close_brace_idx, indent)`."""
    pat = re.compile(
        rf"(?m)^([ \t]*)(?:[A-Za-z0-9_]+:\s*)?{re.escape(node_name)}\s*\{{"
    )
    m = pat.search(dts)
    if m is None:
        raise ValueError(f"DTS block '{node_name} {{ ... }}' not found.")
    indent = m.group(1)
    open_idx = m.end() - 1
    close_idx = _find_matching_brace(dts, open_idx)
    return open_idx, close_idx, indent


def _read_cells(block_body: str, prop_name: str, default: int = 1) -> int:
    m = re.search(rf"(?m)^\s*{re.escape(prop_name)}\s*=\s*<([^>]+)>\s*;", block_body)
    if m is None:
        return default
    tok = m.group(1).strip().split()[0]
    return int(tok, 0)


def _format_cells(val: int, cells: int) -> str:
    if cells <= 1:
        return f"0x{val & 0xFFFFFFFF:08x}"
    words = []
    for shift in range((cells - 1) * 32, -1, -32):
        words.append(f"0x{(val >> shift) & 0xFFFFFFFF:08x}")
    return " ".join(words)


def _read_root_addr_cells(dts: str) -> int:
    """Read root `/` `#address-cells` property prior to its first child node."""
    m = re.search(r"(?m)/\s*\{", dts)
    if m is None:
        return 1
    body_start = m.end()
    next_brace = dts.find("{", body_start)
    header = dts[body_start : next_brace if next_brace != -1 else len(dts)]
    return _read_cells(header, "#address-cells", default=1)


def _parse_reg_spans(block_body: str, addr_cells: int, size_cells: int) -> list[tuple[str | None, str, int, int, bool]]:
    """Extract child `(label, name, base, size, is_litenpu_dma)` tuples from a DTS container block."""
    spans: list[tuple[str | None, str, int, int, bool]] = []
    node_pat = re.compile(r"(?m)^[ \t]*(?:([A-Za-z0-9_]+):\s*)?([A-Za-z0-9_.,+-]+(?:@[0-9a-fA-F]+)?)\s*\{")
    pos = 0
    while True:
        m = node_pat.search(block_body, pos)
        if m is None:
            break
        label = m.group(1)
        child_name = m.group(2)
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(block_body, open_idx)
        child_body = block_body[open_idx + 1 : close_idx]
        is_litenpu_dma = (label == "litenpu_dma") or ('"litex,litenpu-dma"' in child_body)
        reg_m = re.search(r"reg\s*=\s*<([^>]+)>\s*;", child_body)
        if reg_m is not None:
            nums = [int(tok, 0) for tok in reg_m.group(1).strip().split()]
            stride = addr_cells + size_cells
            if len(nums) >= stride and stride > 0:
                base = 0
                for w in nums[:addr_cells]:
                    base = (base << 32) | (w & 0xFFFFFFFF)
                size = 0
                for w in nums[addr_cells:stride]:
                    size = (size << 32) | (w & 0xFFFFFFFF)
                spans.append((label, child_name, base, size, is_litenpu_dma))
        pos = close_idx + 1
    return spans


def _strip_matching_child_nodes(block_body: str, predicate) -> str:
    """Remove top-level child `{ ... };` blocks inside `block_body` matching `predicate(label, name, body)`."""
    node_pat = re.compile(r"(?m)^[ \t]*(?:([A-Za-z0-9_]+):\s*)?([A-Za-z0-9_.,+-]+(?:@[0-9a-fA-F]+)?)\s*\{")
    out: list[str] = []
    pos = 0
    while True:
        m = node_pat.search(block_body, pos)
        if m is None:
            out.append(block_body[pos:])
            break
        label = m.group(1)
        child_name = m.group(2)
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(block_body, open_idx)
        child_body = block_body[open_idx + 1 : close_idx]
        after = close_idx + 1
        while after < len(block_body) and block_body[after] in (" ", "\t"):
            after += 1
        if after < len(block_body) and block_body[after] == ";":
            after += 1
        if after < len(block_body) and block_body[after] == "\n":
            after += 1
        if predicate(label, child_name, child_body):
            out.append(block_body[pos:m.start()])
            pos = after
        else:
            out.append(block_body[pos:after])
            pos = after
    return "".join(out)


def _set_or_insert_prop(body: str, child_indent: str, prop_name: str, prop_line: str) -> str:
    """Replace an existing property assignment in `body` or insert `prop_line` cleanly."""
    pat = re.compile(rf"(?m)^([ \t]*){re.escape(prop_name)}\s*=[^;]*;[ \t]*$")
    if pat.search(body):
        return pat.sub(lambda m: f"{m.group(1)}{prop_line}", body, count=1)
    stripped = body.rstrip()
    if not stripped:
        return f"\n{child_indent}{prop_line}\n"
    return f"{stripped}\n{child_indent}{prop_line}\n"


def _ranges_overlap(a_start: int, a_size: int, b_start: int, b_size: int) -> bool:
    if a_size <= 0 or b_size <= 0:
        return False
    return (a_start < (b_start + b_size)) and (b_start < (a_start + a_size))


# SoC Discovery & DTS Transformation ---------------------------------------------------------------

def discover_litenpu_cores(soc_dict: dict) -> list[tuple[int, str, int]]:
    """Return `[(csr_base, csr_key, irq_num), ...]` sorted by ascending CSR base address."""
    csr_bases = soc_dict.get("csr_bases", {})
    constants = soc_dict.get("constants", {})
    keys = [
        k for k in csr_bases
        if k == "litenpu" or (k.startswith("litenpu") and k[7:].isdigit())
    ]
    cores: list[tuple[int, str, int]] = []
    for k in keys:
        base = int(csr_bases[k])
        irq_key = f"{k}_interrupt"
        irq_val = constants.get(irq_key)
        if irq_val is None:
            raise KeyError(f"Missing '{irq_key}' in soc.json constants.")
        cores.append((base, k, int(irq_val)))
    cores.sort(key=lambda item: item[0])
    return cores


DMA_POOL_MODES = ("carveout", "cma")
CMA_ALIGN_BYTES = 4 * 1024 * 1024  # Linux RV32 4 KiB pages / pageblock_order=10 -> 4 MiB


def _validate_dma_pool_mode(dma_pool_mode: str) -> str:
    if dma_pool_mode not in DMA_POOL_MODES:
        raise ValueError(
            f"Unsupported dma_pool_mode '{dma_pool_mode}' "
            f"(expected one of {', '.join(DMA_POOL_MODES)})."
        )
    return dma_pool_mode


def patch_dts(
    base_dts: str,
    soc_dict: dict,
    *,
    dma_pool_mb: int = 64,
    dma_pool_mode: str = "carveout",
    baudrate: int = 115200,
    initrd_start: int | None = None,
    initrd_size: int | None = None,
    bootargs_extra: str = "",
    npu_driver: str = "npu",
) -> str:
    """Patch a LiteX VexRiscv-SMP base DTS with LiteNPU kernel driver nodes, reserved DMA pool & dma-ranges."""
    if npu_driver != "npu":
        raise ValueError(f"Unsupported npu_driver '{npu_driver}' (only 'npu' / litex,npu is supported).")
    _validate_dma_pool_mode(dma_pool_mode)
    memories  = soc_dict.get("memories", {})
    csr_bases = soc_dict.get("csr_bases", {})
    constants = soc_dict.get("constants", {})

    if "main_ram" not in memories:
        raise KeyError("Missing 'main_ram' in soc.json memories.")
    main_ram_base = int(memories["main_ram"]["base"])
    main_ram_size = int(memories["main_ram"]["size"])

    if "uart" not in csr_bases:
        raise KeyError("Missing 'uart' in soc.json csr_bases.")
    uart_base = int(csr_bases["uart"])

    if "litenpu_dma_phys_offset_lo" in constants or "litenpu_dma_phys_offset_hi" in constants:
        lo = int(constants.get("litenpu_dma_phys_offset_lo", 0)) & 0xFFFFFFFF
        hi = int(constants.get("litenpu_dma_phys_offset_hi", 0)) & 0xFFFFFFFF
        dma_phys_offset = (hi << 32) | lo
    else:
        dma_mode = str(constants.get("litenpu_dma_mode", "")).strip().lower()
        is_wb = (
            dma_mode == "wishbone"
            or (
                "litenpu_dma_bus_width" in constants
                and int(constants["litenpu_dma_bus_width"]) <= 32
                and "sdram" not in csr_bases
                and "ddrphy" not in csr_bases
            )
        )
        dma_phys_offset = 0 if is_wb else main_ram_base

    litenpu_cores = discover_litenpu_cores(soc_dict)
    if not litenpu_cores:
        raise ValueError("No LiteNPU cores found in soc.json csr_bases.")

    # Compute DMA pool size (default 64 MiB, clamped to <= main_ram_size // 4) at top of main_ram.
    max_pool_bytes = main_ram_size // 4
    req_pool_bytes = int(dma_pool_mb) * 1024 * 1024
    pool_bytes = min(req_pool_bytes, max_pool_bytes)
    if dma_pool_mode == "cma":
        pool_bytes &= ~(CMA_ALIGN_BYTES - 1)  # 4 MiB CMA pageblock alignment
        if pool_bytes <= 0:
            raise ValueError(
                f"Invalid CMA DMA pool size ({pool_bytes} bytes) for main_ram_size=0x{main_ram_size:x} "
                f"(CMA requires at least 0x{CMA_ALIGN_BYTES:x} bytes aligned to 4 MiB)."
            )
        pool_base = (main_ram_base + main_ram_size - pool_bytes) & ~(CMA_ALIGN_BYTES - 1)
        if pool_base < main_ram_base or (pool_base + pool_bytes) > (main_ram_base + main_ram_size):
            raise ValueError(
                f"CMA DMA pool [0x{pool_base:x}, 0x{pool_base + pool_bytes:x}) does not fit in "
                f"main_ram [0x{main_ram_base:x}, 0x{main_ram_base + main_ram_size:x})."
            )
    else:
        pool_bytes &= ~0xFFF  # page-align
        if pool_bytes <= 0:
            raise ValueError(f"Invalid DMA pool size ({pool_bytes} bytes) for main_ram_size=0x{main_ram_size:x}.")
        pool_base = main_ram_base + main_ram_size - pool_bytes

    eff_initrd_start = (
        int(initrd_start) if initrd_start is not None else (main_ram_base + 0x01000000)
    )
    eff_initrd_size = int(initrd_size) if initrd_size is not None else 0
    if eff_initrd_size > 0 and _ranges_overlap(pool_base, pool_bytes, eff_initrd_start, eff_initrd_size):
        raise ValueError(
            f"LiteNPU DMA pool [0x{pool_base:x}, 0x{pool_base + pool_bytes:x}) overlaps "
            f"initrd [0x{eff_initrd_start:x}, 0x{eff_initrd_start + eff_initrd_size:x})."
        )

    dts = base_dts
    root_ac = _read_root_addr_cells(dts)

    # 1. Update /chosen (bootargs + optional initrd).
    open_c, close_c, indent_c = _find_node_span(dts, "chosen")
    chosen_body = dts[open_c + 1 : close_c]
    child_indent_c = indent_c + "\t"
    extra = bootargs_extra.strip()
    extra_sfx = f" {extra}" if extra else ""
    bootargs_str = (
        f"console=liteuart,{int(baudrate)} "
        f"earlycon=liteuart,0x{uart_base:x} "
        f"rdinit=/init rootwait{extra_sfx}"
    )
    chosen_body = _set_or_insert_prop(
        chosen_body, child_indent_c, "bootargs", f'bootargs = "{bootargs_str}";'
    )
    if eff_initrd_size > 0:
        initrd_end = eff_initrd_start + eff_initrd_size
        chosen_body = _set_or_insert_prop(
            chosen_body,
            child_indent_c,
            "linux,initrd-start",
            f"linux,initrd-start = <{_format_cells(eff_initrd_start, root_ac)}>;",
        )
        chosen_body = _set_or_insert_prop(
            chosen_body,
            child_indent_c,
            "linux,initrd-end",
            f"linux,initrd-end = <{_format_cells(initrd_end, root_ac)}>;",
        )
    dts = dts[: open_c + 1] + chosen_body + dts[close_c:]

    # 2. Inject `litenpu_dma: buffer@<hex>` inside existing `reserved-memory { ... }` (idempotent).
    open_r, close_r, indent_r = _find_node_span(dts, "reserved-memory")
    rm_body = dts[open_r + 1 : close_r]
    rm_ac = _read_cells(rm_body, "#address-cells", default=1)
    rm_sc = _read_cells(rm_body, "#size-cells", default=1)
    existing_rm = _parse_reg_spans(rm_body, rm_ac, rm_sc)
    for _r_label, r_name, r_base, r_size, is_litenpu_dma in existing_rm:
        if is_litenpu_dma:
            continue
        if _ranges_overlap(pool_base, pool_bytes, r_base, r_size):
            raise ValueError(
                f"LiteNPU DMA pool [0x{pool_base:x}, 0x{pool_base + pool_bytes:x}) overlaps "
                f"reserved-memory '{r_name}' [0x{r_base:x}, 0x{r_base + r_size:x})."
            )
    if eff_initrd_size > 0:
        for _r_label, r_name, r_base, r_size, is_litenpu_dma in existing_rm:
            if is_litenpu_dma:
                continue
            if _ranges_overlap(eff_initrd_start, eff_initrd_size, r_base, r_size):
                raise ValueError(
                    f"initrd [0x{eff_initrd_start:x}, 0x{eff_initrd_start + eff_initrd_size:x}) "
                    f"overlaps reserved-memory '{r_name}' [0x{r_base:x}, 0x{r_base + r_size:x})."
                )

    rm_body = _strip_matching_child_nodes(
        rm_body,
        lambda lbl, _nm, body: (lbl == "litenpu_dma") or ('"litex,litenpu-dma"' in body),
    )
    child_indent_r = indent_r + "\t"
    if dma_pool_mode == "cma":
        dma_node = (
            f"{child_indent_r}litenpu_dma: buffer@{pool_base:x} {{\n"
            f'{child_indent_r}\tcompatible = "shared-dma-pool";\n'
            f"{child_indent_r}\treg = <{_format_cells(pool_base, rm_ac)} {_format_cells(pool_bytes, rm_sc)}>;\n"
            f"{child_indent_r}\treusable;\n"
            f"{child_indent_r}}};\n"
        )
    else:
        dma_node = (
            f"{child_indent_r}litenpu_dma: buffer@{pool_base:x} {{\n"
            f'{child_indent_r}\tcompatible = "litex,litenpu-dma";\n'
            f"{child_indent_r}\treg = <{_format_cells(pool_base, rm_ac)} {_format_cells(pool_bytes, rm_sc)}>;\n"
            f"{child_indent_r}\tno-map;\n"
            f"{child_indent_r}}};\n"
        )
    rm_body = rm_body.rstrip() + "\n" + dma_node + indent_r
    dts = dts[: open_r + 1] + rm_body + dts[close_r:]

    # 3. Inject `dma-ranges` and the combined `npu` (`litex,npu`) node inside `soc { ... }` (idempotent).
    open_s, close_s, indent_s = _find_node_span(dts, "soc")
    soc_body = dts[open_s + 1 : close_s]
    soc_ac = _read_cells(soc_body, "#address-cells", default=1)
    soc_sc = _read_cells(soc_body, "#size-cells", default=1)
    child_indent_s = indent_s + "\t"
    soc_body = _strip_matching_child_nodes(
        soc_body,
        lambda lbl, nm, body: (
            lbl == "npu"
            or nm.startswith("npu@")
            or (lbl is not None and lbl.startswith("litenpu"))
            or nm.startswith("litenpu@")
            or ('"litex,npu"' in body)
            or ('"litex,litenpu"' in body)
        ),
    )

    if dma_phys_offset > main_ram_base:
        raise ValueError(
            f"dma_phys_offset (0x{dma_phys_offset:x}) exceeds main_ram_base (0x{main_ram_base:x})."
        )
    dma_child = main_ram_base - dma_phys_offset
    dma_ranges_line = (
        f"dma-ranges = <{_format_cells(dma_child, soc_ac)} "
        f"{_format_cells(main_ram_base, root_ac)} "
        f"{_format_cells(main_ram_size, soc_sc)}>;"
    )
    if re.search(r"(?m)^\s*dma-ranges\s*=", soc_body):
        soc_body = re.sub(
            r"(?m)^([ \t]*)dma-ranges\s*=[^;]*;[ \t]*$",
            lambda m: f"{m.group(1)}{dma_ranges_line}",
            soc_body,
            count=1,
        )
    elif re.search(r"(?m)^([ \t]*)ranges\s*;[ \t]*$", soc_body):
        soc_body = re.sub(
            r"(?m)^([ \t]*)ranges\s*;[ \t]*$",
            lambda m: f"{m.group(1)}ranges;\n{m.group(1)}{dma_ranges_line}",
            soc_body,
            count=1,
        )
    else:
        soc_body = f"\n{child_indent_s}{dma_ranges_line}" + soc_body

    core_blocks: list[str] = []
    first_csr = litenpu_cores[0][0]
    reg_entries = " ".join(
        f"{_format_cells(csr_base, soc_ac)} {_format_cells(0x800, soc_sc)}"
        for csr_base, _key, _irq_num in litenpu_cores
    )
    irq_entries = " ".join(str(irq_num) for _csr_base, _key, irq_num in litenpu_cores)
    dma_off_cells = f"0x{(dma_phys_offset >> 32) & 0xFFFFFFFF:x} 0x{dma_phys_offset & 0xFFFFFFFF:x}"
    core_blocks.append(
        f"{child_indent_s}npu: npu@{first_csr:x} {{\n"
        f'{child_indent_s}\tcompatible = "litex,npu";\n'
        f"{child_indent_s}\treg = <{reg_entries}>;\n"
        f"{child_indent_s}\tinterrupt-parent = <&intc0>;\n"
        f"{child_indent_s}\tinterrupts = <{irq_entries}>;\n"
        f"{child_indent_s}\tmemory-region = <&litenpu_dma>;\n"
        f"{child_indent_s}\tlitex,dma-phys-offset = <{dma_off_cells}>;\n"
        f'{child_indent_s}\tstatus = "okay";\n'
        f"{child_indent_s}}};"
    )

    soc_body = soc_body.rstrip() + "\n\n" + "\n\n".join(core_blocks) + "\n" + indent_s
    dts = dts[: open_s + 1] + soc_body + dts[close_s:]
    return dts


def generate_litenpu_dts(
    soc_json_path: Path,
    out_dts_path: Path,
    *,
    out_dtb_path: Path | None = None,
    dma_pool_mb: int = 64,
    dma_pool_mode: str = "carveout",
    baudrate: int = 115200,
    initrd_start: int | None = None,
    initrd_size: int | None = None,
    initrd_file: Path | None = None,
    bootargs_extra: str = "",
    npu_driver: str = "npu",
) -> str:
    """Read `soc.json`, generate and patch DTS, write `.dts`, and optionally compile `.dtb`."""
    if npu_driver != "npu":
        raise ValueError(f"Unsupported npu_driver '{npu_driver}' (only 'npu' / litex,npu is supported).")
    _validate_dma_pool_mode(dma_pool_mode)
    if _litex_generate_dts is None:
        raise RuntimeError(
            "litex.tools.litex_json2dts_linux could not be imported; ensure LiteX is in PYTHONPATH/PATH."
        )

    soc_dict = json.loads(soc_json_path.read_text(encoding="utf-8"))
    base_dts = _litex_generate_dts(soc_dict, polling=False)

    eff_initrd_size = initrd_size
    if eff_initrd_size is None and initrd_file is not None:
        eff_initrd_size = initrd_file.stat().st_size

    patched = patch_dts(
        base_dts,
        soc_dict,
        dma_pool_mb=dma_pool_mb,
        dma_pool_mode=dma_pool_mode,
        baudrate=baudrate,
        initrd_start=initrd_start,
        initrd_size=eff_initrd_size,
        bootargs_extra=bootargs_extra,
        npu_driver=npu_driver,
    )

    out_dts_path.parent.mkdir(parents=True, exist_ok=True)
    out_dts_path.write_text(patched, encoding="utf-8")

    if out_dtb_path is not None:
        tool_env = _litenpu_common.get_tool_env() if _litenpu_common is not None else dict(os.environ)
        dtc_bin = shutil.which("dtc", path=tool_env.get("PATH")) or shutil.which("dtc")
        if dtc_bin is None:
            raise FileNotFoundError("Device-tree compiler 'dtc' not found on PATH or tool env.")
        out_dtb_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [dtc_bin, "-I", "dts", "-O", "dtb", "-o", str(out_dtb_path), str(out_dts_path)],
            env=tool_env,
            check=True,
        )

    return patched


def _parse_int_arg(value: str) -> int:
    return int(value, 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate LiteNPU RISC-V Linux DTS/DTB from LiteX soc.json."
    )
    parser.add_argument("--soc-json", required=True, type=Path, help="Input LiteX soc.json path.")
    parser.add_argument("--out-dts", required=True, type=Path, help="Output .dts path.")
    parser.add_argument("--out-dtb", default=None, type=Path, help="Optional output .dtb path (requires dtc).")
    parser.add_argument("--dma-pool-mb", default=64, type=int, help="Reserved DMA pool size in MiB (default: 64).")
    parser.add_argument(
        "--dma-pool-mode",
        default="carveout",
        choices=DMA_POOL_MODES,
        help="Reserved DMA pool binding mode: 'carveout' (no-map, default) or 'cma' (shared-dma-pool, reusable).",
    )
    parser.add_argument("--baudrate", default=115200, type=int, help="LiteUART console baudrate (default: 115200).")
    parser.add_argument("--initrd-start", default=None, type=_parse_int_arg, help="Initrd physical load address (hex/dec).")
    parser.add_argument("--initrd-size", default=None, type=_parse_int_arg, help="Initrd size in bytes (hex/dec).")
    parser.add_argument("--initrd-file", default=None, type=Path, help="Initrd file path (used to derive size if --initrd-size omitted).")
    parser.add_argument("--bootargs-extra", default="", type=str, help="Extra kernel command line arguments.")
    args = parser.parse_args(argv)

    generate_litenpu_dts(
        soc_json_path=args.soc_json,
        out_dts_path=args.out_dts,
        out_dtb_path=args.out_dtb,
        dma_pool_mb=args.dma_pool_mb,
        dma_pool_mode=args.dma_pool_mode,
        baudrate=args.baudrate,
        initrd_start=args.initrd_start,
        initrd_size=args.initrd_size,
        initrd_file=args.initrd_file,
        bootargs_extra=args.bootargs_extra,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
