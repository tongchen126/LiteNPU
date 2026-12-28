#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P9.S3 production PCIe boot-ROM contract parity tests.

Read-only parity checks between the production boot ROM
(``software/pcie_boot_rom/main.c``), the shared firmware ABI/HAL mirror headers
(``software/include/litenpu_abi.h``, ``software/include/litenpu_hal.h``), the
canonical hardware register/CSR header (``driver/include/internal/litenpu_hw_regs.h``)
and generated single-source contracts (descriptor/capability/plan headers), the
kernel PCIe driver boot magic/BAR map (``driver/kernel/bus/npu_pci.c``) and the
shared PCIe CSR map (``soc/board.py``).  Host C probes verify register offsets,
packer/descriptor-init equivalence, topology/feature decode and shared HAL
requantization semantics/boundaries (including the exact ``ref_gemm_tile``
extracted from ``main.c``), while pure negative-fixture helpers prove the checks
fail on mutated bootrom/driver/target inputs.  No board or simulation is used.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import HWFeature, get_build_dir  # noqa: E402
from litenpu.compiler import _contract_gen as contract_gen  # noqa: E402
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.soc.board import (  # noqa: E402
    LITENPU_PCIE_CSR_PAGE_BYTES,
    litenpu_pcie_csr_map,
)
import litenpu.common as common  # noqa: E402

_ABI_H = _REPO_ROOT / "software" / "include" / "litenpu_abi.h"
_HAL_H = _REPO_ROOT / "software" / "include" / "litenpu_hal.h"
_MAIN_C = _REPO_ROOT / "software" / "pcie_boot_rom" / "main.c"
_HW_REGS_H = _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_hw_regs.h"
_CAP_GEN_H = _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_capability_gen.h"
_GEN_H = _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_hw_desc_contract_gen.h"
_NPU_PCI_C = _REPO_ROOT / "driver" / "kernel" / "bus" / "npu_pci.c"
_PCIE_TARGETS = {
    "xc7k70t_litenpu_pcie.py": _REPO_ROOT / "targets" / "xc7k70t_litenpu_pcie.py",
    "rk_xcku5p_litenpu_pcie.py": _REPO_ROOT / "targets" / "rk_xcku5p_litenpu_pcie.py",
    "rk_xcku5p_litenpu_mig_pcie.py": _REPO_ROOT / "targets" / "rk_xcku5p_litenpu_mig_pcie.py",
}
_README_MD = _REPO_ROOT / "README.md"
_TARGETS_README_MD = _REPO_ROOT / "targets" / "README.md"
_DOC_API_FPGA_MD = _REPO_ROOT / "docs" / "api_fpga.md"
_WORK = Path(get_build_dir("refactor", "swstack2", "P9", "S3", "test_boot_rom_contract_parity"))


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _parse_defines(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    cleaned = _strip_comments(text)
    for line in cleaned.splitlines():
        m = re.match(r"^\s*#\s*define\s+([A-Za-z_]\w*)(\([^)]*\))?\s+(.+?)\s*$", line)
        if not m:
            continue
        if m.group(2) is not None:
            # Function-like macro; checked separately through the C probe.
            continue
        out[m.group(1)] = m.group(3).strip()
    return out


def _parse_enums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    cleaned = _strip_comments(text)
    for m in re.finditer(r"enum\s*\{(.*?)\}\s*[A-Za-z_]\w*\s*;", cleaned, flags=re.S):
        body = m.group(1)
        for entry in body.split(","):
            item = entry.strip()
            if not item or "=" not in item:
                continue
            name, expr = item.split("=", 1)
            name = name.strip()
            if re.match(r"^[A-Za-z_]\w*$", name):
                out[name] = expr.strip()
    return out


def _normalize_c_expr(expr: str) -> str:
    expr = re.sub(r"(?<![A-Za-z0-9_])(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", expr)
    return expr.strip()


class _CObject:
    """Resolve simple C integer constants from parsed #define/enum expressions."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping
        self.cache: dict[str, int] = {}

    def get(self, name: str) -> int:
        if name in self.cache:
            return self.cache[name]
        if name not in self.mapping:
            raise KeyError(name)
        value = self._eval_expr(self.mapping[name], {name})
        self.cache[name] = int(value)
        return int(value)

    def _eval_expr(self, expr: str, stack: set[str]) -> int:
        expr = _normalize_c_expr(expr)

        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, int):
                return int(node.value)
            if isinstance(node, ast.Name):
                if node.id in stack:
                    raise ValueError(f"cyclic C macro {node.id}")
                if node.id not in self.mapping:
                    raise KeyError(node.id)
                nxt = set(stack)
                nxt.add(node.id)
                return self._eval_expr(self.mapping[node.id], nxt)
            if isinstance(node, ast.UnaryOp):
                val = ev(node.operand)
                if isinstance(node.op, ast.USub):
                    return -val
                if isinstance(node.op, ast.UAdd):
                    return val
                if isinstance(node.op, ast.Invert):
                    return ~val
                raise ValueError(f"unsupported unary op {type(node.op).__name__}")
            if isinstance(node, ast.BinOp):
                lhs = ev(node.left)
                rhs = ev(node.right)
                if isinstance(node.op, ast.BitOr):
                    return lhs | rhs
                if isinstance(node.op, ast.BitAnd):
                    return lhs & rhs
                if isinstance(node.op, ast.BitXor):
                    return lhs ^ rhs
                if isinstance(node.op, ast.LShift):
                    return lhs << rhs
                if isinstance(node.op, ast.RShift):
                    return lhs >> rhs
                if isinstance(node.op, ast.Add):
                    return lhs + rhs
                if isinstance(node.op, ast.Sub):
                    return lhs - rhs
                if isinstance(node.op, ast.Mult):
                    return lhs * rhs
                if isinstance(node.op, ast.Div):
                    return lhs // rhs
                raise ValueError(f"unsupported binary op {type(node.op).__name__}")
            raise ValueError(f"unsupported C expr node {type(node).__name__}: {expr!r}")

        return int(ev(ast.parse(expr, mode="eval")))


# Independent boot-ROM CSR offset map (main.c `REG_*_OFF` -> canonical `LITENPU_REG_*`, literal).
_BOOTROM_REG_MAP = {
    "REG_CAPS0_OFF": ("LITENPU_REG_CAPS0", 0x00),
    "REG_CAPS1_OFF": ("LITENPU_REG_CAPS1", 0x04),
    "REG_DTYPE_MASK_OFF": ("LITENPU_REG_DTYPE_MASK", 0x08),
    "REG_CTRL_OFF": ("LITENPU_REG_CTRL", 0x0C),
    "REG_STATUS_OFF": ("LITENPU_REG_STATUS", 0x10),
    "REG_PERF_CYCLES_OFF": ("LITENPU_REG_PERF_CYCLES", 0x38),
    "REG_PERF_STALL_OFF": ("LITENPU_REG_PERF_STALL_CYCLES", 0x3C),
    "REG_FEATURE_MASK_OFF": ("LITENPU_REG_FEATURE_MASK", 0x40),
    "REG_BASE_REG0_LO_OFF": ("LITENPU_REG_BASE_REG0_LO", 0x60),
    "REG_DMA_TIMEOUT_OFF": ("LITENPU_REG_DMA_TIMEOUT_CYCLES", 0xA0),
    "REG_IRQ_STATUS_OFF": ("LITENPU_REG_IRQ_STATUS", 0xA4),
    "REG_IRQ_ENABLE_OFF": ("LITENPU_REG_IRQ_ENABLE", 0xA8),
    "REG_TOPOLOGY_INFO_OFF": ("LITENPU_REG_TOPOLOGY_INFO", 0xAC),
    "REG_VRAM_BYTES_LO_OFF": ("LITENPU_REG_VRAM_BYTES_LO", 0xB0),
    "REG_VRAM_BYTES_HI_OFF": ("LITENPU_REG_VRAM_BYTES_HI", 0xB4),
    "REG_CMDQ_CTRL_OFF": ("LITENPU_REG_CMDQ_CTRL", 0xB8),
    "REG_CMDQ_STATUS_OFF": ("LITENPU_REG_CMDQ_STATUS", 0xBC),
    "REG_CMDQ_RING_BASE_LO_OFF": ("LITENPU_REG_CMDQ_RING_BASE_LO", 0xC0),
    "REG_CMDQ_RING_BASE_HI_OFF": ("LITENPU_REG_CMDQ_RING_BASE_HI", 0xC4),
    "REG_CMDQ_RING_ORDER_OFF": ("LITENPU_REG_CMDQ_RING_ORDER", 0xC8),
    "REG_CMDQ_WPTR_OFF": ("LITENPU_REG_CMDQ_WPTR", 0xCC),
    "REG_CMDQ_RPTR_OFF": ("LITENPU_REG_CMDQ_RPTR", 0xD0),
    "REG_CMDQ_COMPLETED_SEQ_OFF": ("LITENPU_REG_CMDQ_COMPLETED_SEQ", 0xD4),
    "REG_CMDQ_ERR_IDX_OFF": ("LITENPU_REG_CMDQ_ERR_IDX", 0xD8),
}

# Independent PCIe boot handoff magic values (ASCII "LNB0", "LNPR", "LNED", "LNES").
_BOOT_MAGIC_EXPECTED = {
    "BOOTING": int.from_bytes(b"LNB0", "big"),
    "READY": int.from_bytes(b"LNPR", "big"),
    "DDR_ERR": int.from_bytes(b"LNED", "big"),
    "ST_ERR": int.from_bytes(b"LNES", "big"),
}

# Independent shared ABI/HAL feature bit/preset masks.
_FEATURE_BITS_EXPECTED = {
    "CORE_BASE": 0x00,
    "POINTWISE": 0x01,
    "SPATIAL2D": 0x02,
    "TRANSFORMER": 0x04,
    "LOWBIT": 0x08,
}
_FEATURE_PRESETS_EXPECTED = {
    "CNN": 0x03,
    "SEQ_TF": 0x05,
    "VIT": 0x07,
    "FULL": 0x0F,
}


def _extract_c_function(text: str, name: str) -> str | None:
    """Extract a simple C function definition `name` (comments stripped) by brace matching."""
    cleaned = _strip_comments(text)
    pat = re.compile(
        r"(?m)^[ \t]*(?:static\s+)?(?:inline\s+)?[\w\s\*]+?\b"
        + re.escape(name)
        + r"\s*\([^;{}]*\)\s*\{"
    )
    m = pat.search(cleaned)
    if not m:
        return None
    start = m.start()
    brace = cleaned.find("{", m.end() - 1)
    depth = 0
    for idx in range(brace, len(cleaned)):
        ch = cleaned[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start:idx + 1]
    return None


def _bootrom_csr_offset_errors(main_text: str, hw_regs_text: str) -> list[str]:
    """Return pure validation errors for bootrom CSR offsets vs canonical hw_regs contract."""
    errors: list[str] = []
    main_defs = _parse_defines(main_text)
    hw_defs = _parse_defines(hw_regs_text)
    try:
        main_obj = _CObject(main_defs)
    except Exception as exc:  # pragma: no cover - defensive parser path
        return [f"bootrom #define parse failed: {exc}"]
    try:
        hw_obj = _CObject(hw_defs)
    except Exception as exc:  # pragma: no cover - defensive parser path
        return [f"hw_regs #define parse failed: {exc}"]

    boot_offs = {
        name: expr for name, expr in main_defs.items()
        if re.fullmatch(r"REG_[A-Z0-9_]+_OFF", name)
    }
    if set(boot_offs) != set(_BOOTROM_REG_MAP):
        errors.append(
            "bootrom REG_*_OFF set mismatch: "
            f"missing={sorted(set(_BOOTROM_REG_MAP) - set(boot_offs))} "
            f"extra={sorted(set(boot_offs) - set(_BOOTROM_REG_MAP))}"
        )
    for reg_name, (hw_name, expected) in _BOOTROM_REG_MAP.items():
        if reg_name in boot_offs:
            try:
                got = main_obj.get(reg_name)
            except Exception as exc:
                errors.append(f"{reg_name}: cannot evaluate ({exc})")
            else:
                if got != expected:
                    errors.append(f"{reg_name}=0x{got:X} expected 0x{expected:X}")
        if hw_name not in hw_defs:
            errors.append(f"hw_regs missing {hw_name}")
        else:
            try:
                got_hw = hw_obj.get(hw_name)
            except Exception as exc:
                errors.append(f"{hw_name}: cannot evaluate ({exc})")
            else:
                if got_hw != expected:
                    errors.append(f"{hw_name}=0x{got_hw:X} expected 0x{expected:X}")

    reg_names = [
        name for name in hw_defs
        if name.startswith("LITENPU_REG_") and name != "LITENPU_REG_BANK_BYTES"
    ]
    expected_all = list(range(0x00, 0xFC, 4))
    try:
        got_all = sorted(hw_obj.get(name) for name in reg_names)
    except Exception as exc:
        errors.append(f"hw_regs full register set evaluation failed: {exc}")
    else:
        if len(got_all) != 63 or got_all != expected_all:
            errors.append(
                f"hw_regs register offsets not contiguous 0x00..0xF8: count={len(got_all)}"
            )
    if "LITENPU_REG_BANK_BYTES" not in hw_defs or hw_obj.get("LITENPU_REG_BANK_BYTES") != 0xFC:
        errors.append("LITENPU_REG_BANK_BYTES must be 0xFC")
    if (
        "LITENPU_CORE_CSR_STRIDE_DEFAULT" not in hw_defs
        or hw_obj.get("LITENPU_CORE_CSR_STRIDE_DEFAULT") != 0x800
    ):
        errors.append("LITENPU_CORE_CSR_STRIDE_DEFAULT must be 0x800")
    return errors


def _bootrom_requant_source_errors(main_text: str) -> list[str]:
    """Source-level check that the boot ROM reuses the HAL requant helper (no local copy)."""
    errors: list[str] = []
    cleaned = _strip_comments(main_text)
    if not re.search(r'#\s*include\s+"litenpu_hal\.h"', cleaned):
        errors.append('main.c must include "litenpu_hal.h"')
    if re.search(r"\bref_requant_elem\b", cleaned):
        errors.append("local ref_requant_elem copy must not remain in main.c")
    body = _extract_c_function(cleaned, "ref_gemm_tile")
    if body is None:
        errors.append("ref_gemm_tile definition not found in main.c")
    elif "litenpu_requantize_scalar(" not in body:
        errors.append("ref_gemm_tile must call litenpu_requantize_scalar()")
    for token in ("nudged", "shifted", "prod"):
        if re.search(rf"\b{token}\b", cleaned):
            errors.append(f"local requant math token `{token}` remains in main.c")
    if re.search(r"1LL\s*<<\s*\(\s*rshift", cleaned):
        errors.append("local requant nudge shift remains in main.c")
    if re.search(r"\bint8_t\s+ref_requant\w*\s*\(", cleaned):
        errors.append("local ref requant function definition remains in main.c")
    return errors


_PP_TOKEN_RE = re.compile(
    r"\s*(&&|\|\||defined|[A-Za-z_]\w*|0[xX][0-9a-fA-F]+|\d+|[!()])"
)


def _pp_eval(expr: str, macros: set[str]) -> bool:
    """Evaluate a simple C preprocessor `#if` expression (`defined`, `!`, `&&`, `||`)."""
    tokens: list[str] = []
    pos = 0
    while pos < len(expr):
        m = _PP_TOKEN_RE.match(expr, pos)
        if not m:
            if expr[pos:].strip():
                raise ValueError(f"unsupported preprocessor expression: {expr!r}")
            break
        tokens.append(m.group(1))
        pos = m.end()
    idx = 0

    def peek() -> str | None:
        return tokens[idx] if idx < len(tokens) else None

    def take() -> str:
        nonlocal idx
        tok = peek()
        if tok is None:
            raise ValueError(f"unexpected end of preprocessor expression: {expr!r}")
        idx += 1
        return tok

    def parse_or() -> bool:
        val = parse_and()
        while peek() == "||":
            take()
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        val = parse_unary()
        while peek() == "&&":
            take()
            rhs = parse_unary()
            val = val and rhs
        return val

    def parse_unary() -> bool:
        tok = peek()
        if tok == "!":
            take()
            return not parse_unary()
        if tok == "(":
            take()
            val = parse_or()
            if take() != ")":
                raise ValueError(f"unbalanced preprocessor expression: {expr!r}")
            return val
        if tok == "defined":
            take()
            if peek() == "(":
                take()
                name = take()
                if take() != ")":
                    raise ValueError(f"malformed defined() expression: {expr!r}")
            else:
                name = take()
            return name in macros
        if tok is None:
            raise ValueError(f"unexpected end of preprocessor expression: {expr!r}")
        take()
        if re.fullmatch(r"0[xX][0-9a-fA-F]+|\d+", tok):
            return int(tok, 0) != 0
        return tok in macros

    result = parse_or()
    if idx != len(tokens):
        raise ValueError(f"trailing tokens in preprocessor expression: {expr!r}")
    return bool(result)


def _pp_active_lines(text: str, macros: set[str]) -> list[str]:
    """Return the lines active under a synthetic macro set (comments stripped)."""
    raw_lines = _strip_comments(text).splitlines()
    logical: list[str] = []
    buf = ""
    for line in raw_lines:
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
            continue
        logical.append(buf + line)
        buf = ""
    if buf:
        logical.append(buf)

    active: list[str] = []
    # Stack entries: [parent_active, any_branch_taken, this_branch_active].
    stack: list[list[bool]] = []
    for line in logical:
        s = line.strip()
        if s.startswith("#"):
            m = re.match(r"#\s*([A-Za-z]+)(.*)$", s)
            if m and m.group(1) in ("if", "ifdef", "ifndef", "elif", "else", "endif"):
                directive, rest = m.group(1), m.group(2).strip()
                if directive in ("if", "ifdef", "ifndef"):
                    parent = stack[-1][2] if stack else True
                    if directive == "if":
                        cond = _pp_eval(rest, macros)
                    elif directive == "ifdef":
                        cond = rest.split()[0] in macros
                    else:
                        cond = rest.split()[0] not in macros
                    this_active = parent and cond
                    stack.append([parent, this_active, this_active])
                elif directive == "elif":
                    if not stack:
                        raise ValueError("unmatched #elif")
                    entry = stack[-1]
                    parent, any_taken = entry[0], entry[1]
                    cond = _pp_eval(rest, macros)
                    this_active = parent and (not any_taken) and cond
                    entry[1] = any_taken or this_active
                    entry[2] = this_active
                elif directive == "else":
                    if not stack:
                        raise ValueError("unmatched #else")
                    entry = stack[-1]
                    parent, any_taken = entry[0], entry[1]
                    this_active = parent and (not any_taken)
                    entry[1] = True
                    entry[2] = this_active
                else:  # endif
                    if not stack:
                        raise ValueError("unmatched #endif")
                    stack.pop()
                continue
        if stack and not stack[-1][2]:
            continue
        active.append(line)
    if stack:
        raise ValueError("unterminated preprocessor conditional")
    return active


def _bootrom_mem_ready_source_errors(main_text: str) -> list[str]:
    """Validate guarded LiteDRAM include + generic mem_status ready path."""
    errors: list[str] = []
    cleaned = _strip_comments(main_text)

    def active(macros: set[str]) -> str:
        return "\n".join(_pp_active_lines(main_text, macros))

    litedram = active({"CSR_SDRAM_BASE"})
    generic = active({"CSR_MEM_STATUS_BASE"})
    both = active({"CSR_SDRAM_BASE", "CSR_MEM_STATUS_BASE"})
    neither = active(set())

    boot_offs = {
        name for name in _parse_defines(main_text)
        if re.fullmatch(r"REG_[A-Z0-9_]+_OFF", name)
    }
    if boot_offs != set(_BOOTROM_REG_MAP):
        errors.append(
            "bootrom REG_*_OFF set mismatch: "
            f"missing={sorted(set(_BOOTROM_REG_MAP) - boot_offs)} "
            f"extra={sorted(boot_offs - set(_BOOTROM_REG_MAP))}"
        )

    csr_mem_tokens = set(re.findall(r"\bCSR_MEM_STATUS_[A-Za-z0-9_]+", cleaned))
    if csr_mem_tokens != {"CSR_MEM_STATUS_BASE"}:
        errors.append(f"unexpected CSR_MEM_STATUS_* tokens: {sorted(csr_mem_tokens)}")
    mem_tokens = set(re.findall(r"\bmem_status_[A-Za-z0-9_]+", cleaned))
    if mem_tokens != {"mem_status_ready_read"}:
        errors.append(f"unexpected mem_status_* accessor tokens: {sorted(mem_tokens)}")

    if cleaned.count("<liblitedram/sdram.h>") != 1:
        errors.append(
            "main.c must include <liblitedram/sdram.h> exactly once (guarded by CSR_SDRAM_BASE)"
        )
    csr_pos = cleaned.find("<generated/csr.h>")
    sdram_pos = cleaned.find("<liblitedram/sdram.h>")
    if csr_pos < 0 or (sdram_pos >= 0 and csr_pos > sdram_pos):
        errors.append("<generated/csr.h> must be included before <liblitedram/sdram.h>")
    mem_guard_pos = cleaned.find("CSR_MEM_STATUS_BASE")
    if csr_pos < 0 or (mem_guard_pos >= 0 and csr_pos > mem_guard_pos):
        errors.append("<generated/csr.h> must be included before CSR_MEM_STATUS_BASE use")

    if "#include <liblitedram/sdram.h>" not in litedram:
        errors.append("LiteDRAM build must include <liblitedram/sdram.h>")
    if "sdram_init(" not in litedram:
        errors.append("LiteDRAM build must call sdram_init()")
    if "[PCIE-BOOT] SDRAM_INIT:" not in litedram:
        errors.append("LiteDRAM build must print the existing SDRAM_INIT line")
    if "mem_status_ready_read(" in litedram or "wait_mem_status_ready(" in litedram:
        errors.append("LiteDRAM build must not reference mem_status ready helpers")
    if "MEM_READY:" in litedram:
        errors.append("LiteDRAM build must not print generic MEM_READY status")

    if "#include <liblitedram/sdram.h>" in generic:
        errors.append("generic memory-ready build must not include <liblitedram/sdram.h>")
    if "sdram_init(" in generic:
        errors.append("generic memory-ready build must not call sdram_init()")
    if "mem_status_ready_read(" not in generic:
        errors.append("generic memory-ready build must poll mem_status_ready_read()")
    if "wait_mem_status_ready(" not in generic:
        errors.append("generic memory-ready build must call wait_mem_status_ready()")
    if (
        "[PCIE-BOOT] MEM_READY: %s" not in generic
        or '"PASS"' not in generic
        or '"TIMEOUT"' not in generic
    ):
        errors.append("generic memory-ready path must print MEM_READY PASS/TIMEOUT")

    if "sdram_init(" in both:
        errors.append("generic memory-ready path must take precedence when both CSRs exist")
    if "mem_status_ready_read(" not in both:
        errors.append("generic memory-ready path must remain active when both CSRs exist")
    if any(
        tok in neither
        for tok in (
            "#include <liblitedram/sdram.h>",
            "mem_status_ready_read(",
            "sdram_init(",
            "MEM_READY:",
            "SDRAM_INIT:",
        )
    ):
        errors.append("memory bring-up paths must be entirely guarded")

    defs = _parse_defines(main_text)
    timeout_raw = defs.get("MEM_READY_TIMEOUT_POLLS")
    if timeout_raw is None:
        errors.append("MEM_READY_TIMEOUT_POLLS #define missing")
    else:
        try:
            timeout_val = _CObject(dict(defs)).get("MEM_READY_TIMEOUT_POLLS")
        except Exception as exc:
            errors.append(f"MEM_READY_TIMEOUT_POLLS cannot evaluate: {exc}")
        else:
            if timeout_val < 10_000_000:
                errors.append(
                    f"MEM_READY_TIMEOUT_POLLS={timeout_val} too small for cold memory calibration"
                )
    if "#define MEM_READY_TIMEOUT_POLLS" not in generic:
        errors.append("generic memory-ready build must define MEM_READY_TIMEOUT_POLLS")

    wait_fn = _extract_c_function(main_text, "wait_mem_status_ready")
    if wait_fn is None:
        errors.append("wait_mem_status_ready definition not found")
    else:
        if "mem_status_ready_read()" not in wait_fn:
            errors.append("wait_mem_status_ready must poll mem_status_ready_read()")
        if not re.search(r"for\s*\([^;]*;[^;]*timeout_polls\s*;", wait_fn):
            errors.append("wait_mem_status_ready must use a bounded timeout loop")
        if "return 0;" not in wait_fn or "return 1;" not in wait_fn:
            errors.append("wait_mem_status_ready must return PASS/FAIL")

    if not re.search(
        r"sdr_ok\s*=\s*wait_mem_status_ready\s*\(\s*MEM_READY_TIMEOUT_POLLS\s*\)\s*;",
        generic,
    ):
        errors.append("generic memory-ready path must assign ready result to sdr_ok")
    if not re.search(
        r"int\s+st_rc\s*=\s*-1\s*;\s*"
        r"if\s*\(\s*sdr_ok\s*\)\s*\{\s*"
        r"st_rc\s*=\s*verify_csrs_and_run_selftest\s*\(\s*\)\s*;\s*\}",
        cleaned,
    ):
        errors.append("self-test must be gated on sdr_ok (skipped on memory-ready timeout)")
    if not re.search(
        r"final_magic\s*=\s*select_final_boot_magic\s*\(\s*sdr_ok\s*,\s*st_rc\s*\)\s*;",
        cleaned,
    ):
        errors.append("main() must derive final magic from select_final_boot_magic()")

    magic_fn = _extract_c_function(main_text, "select_final_boot_magic")
    if magic_fn is None:
        errors.append("select_final_boot_magic definition not found")
    else:
        if not re.search(
            r"return\s*\(\s*!sdr_ok\s*\)\s*\?\s*PCIE_BOOT_MAGIC_DDR_ERR\s*:\s*"
            r"PCIE_BOOT_MAGIC_ST_ERR\s*;",
            magic_fn,
        ):
            errors.append(
                "select_final_boot_magic() must map !sdr_ok to PCIE_BOOT_MAGIC_DDR_ERR"
            )
    return errors


def _boot_magic_bar_errors(
    main_text: str,
    npu_pci_text: str,
    target_texts: dict[str, str],
    csr_map: dict[str, int],
    page_bytes: int,
    readme_text: str | None = None,
    targets_readme_text: str | None = None,
    doc_api_text: str | None = None,
) -> list[str]:
    """Pure boot magic / BAR0 / CSR map parity validator (supports mutation fixtures)."""
    errors: list[str] = []
    main_defs = _parse_defines(main_text)
    pci_defs = _parse_defines(npu_pci_text)
    try:
        main_obj = _CObject(main_defs)
        pci_obj = _CObject(pci_defs)
    except Exception as exc:  # pragma: no cover - defensive parser path
        return [f"boot magic/BAR #define parse failed: {exc}"]

    for name, expected in _BOOT_MAGIC_EXPECTED.items():
        main_name = f"PCIE_BOOT_MAGIC_{name}"
        pci_name = f"NPU_PCI_BOOT_MAGIC_{name}"
        for obj_name, obj, defs in (
            (main_name, main_obj, main_defs),
            (pci_name, pci_obj, pci_defs),
        ):
            if obj_name not in defs:
                errors.append(f"missing {obj_name}")
                continue
            try:
                got = obj.get(obj_name)
            except Exception as exc:
                errors.append(f"{obj_name} cannot evaluate: {exc}")
            else:
                if got != expected:
                    errors.append(f"{obj_name}=0x{got:08X} expected 0x{expected:08X}")

    expected_pci_defs = {
        "NPU_PCI_BAR0_MAP_SIZE": 0x10000,
        "NPU_PCI_CORE0_BASE": 0x2000,
        "NPU_PCI_CORE1_BASE": 0x8000,
        "NPU_PCI_CORE_STRIDE": 0x0800,
        "NPU_PCI_DMA0_WRITER_BASE": 0x2800,
        "NPU_PCI_MSI_ENABLE": 0x3000,
        "NPU_PCI_PHY_LINK_STATUS": 0x3800,
        "NPU_PCI_VDMA_H2C_BASE_LO": 0x5800,
    }
    for name, expected in expected_pci_defs.items():
        if name not in pci_defs:
            errors.append(f"npu_pci.c missing {name}")
            continue
        try:
            got = pci_obj.get(name)
        except Exception as exc:
            errors.append(f"{name} cannot evaluate: {exc}")
        else:
            if got != expected:
                errors.append(f"{name}=0x{got:X} expected 0x{expected:X}")

    # Shared `litenpu_pcie_csr_map()` parity with kernel pinned base constants.
    map_checks = {
        "NPU_PCI_CORE0_BASE": ("litenpu", 0x2000),
        "NPU_PCI_CORE1_BASE": ("litenpu1", 0x8000),
        "NPU_PCI_DMA0_WRITER_BASE": ("pcie_dma0", 0x2800),
        "NPU_PCI_MSI_ENABLE": ("pcie_msi", 0x3000),
        "NPU_PCI_PHY_LINK_STATUS": ("pcie_phy", 0x3800),
        "NPU_PCI_VDMA_H2C_BASE_LO": ("vram_dma", 0x5800),
    }
    if page_bytes != 0x800:
        errors.append(f"PCIe CSR page bytes {page_bytes} != 0x800")
    for name, (bank, expected_literal) in map_checks.items():
        if bank not in csr_map:
            errors.append(f"litenpu_pcie_csr_map missing bank {bank}")
            continue
        got_map = csr_map[bank] * page_bytes
        if got_map != expected_literal:
            errors.append(f"csr_map[{bank}] -> 0x{got_map:X} expected 0x{expected_literal:X}")
        if name in pci_defs and pci_obj.get(name) != got_map:
            errors.append(f"{name} != litenpu_pcie_csr_map()[{bank}] * page")
    if "NPU_PCI_BAR0_MAP_SIZE" in pci_defs:
        map_size = pci_obj.get("NPU_PCI_BAR0_MAP_SIZE")
        if map_size != 0x10000:
            errors.append(f"NPU_PCI_BAR0_MAP_SIZE=0x{map_size:X} expected 0x10000")
        max_bank_end = max(csr_map.values()) * page_bytes + 0x800
        if max_bank_end > map_size:
            errors.append(f"PCIe CSR map end 0x{max_bank_end:X} exceeds BAR0 map 0x{map_size:X}")
        if (max_bank_end - 0x800) > map_size:
            errors.append("last PCIe CSR bank base exceeds kernel BAR0 map")

    # Target PCIe BAR0 constants and shared csr_map hook (read-only source checks).
    expected_gpio = {
        "xc7k70t_litenpu_pcie.py": "switches",
        "rk_xcku5p_litenpu_pcie.py": "buttons",
        "rk_xcku5p_litenpu_mig_pcie.py": "buttons",
    }
    for fname, text in target_texts.items():
        cleaned = _strip_comments(text)
        sizes = re.findall(r"\bbar0_size\s*=\s*(0x[0-9A-Fa-f_]+|\d+)", cleaned)
        if not sizes:
            errors.append(f"{fname}: missing bar0_size")
        for raw in sizes:
            try:
                val = int(raw.replace("_", ""), 0)
            except ValueError:
                errors.append(f"{fname}: bad bar0_size {raw!r}")
            else:
                if val != 0x10_0000:
                    errors.append(f"{fname}: bar0_size=0x{val:X} expected 0x100000")
        consts = re.findall(
            r'add_constant\(\s*["\']LITENPU_PCIE_BAR0_BYTES["\']\s*,\s*([^)]+?)\s*\)',
            cleaned,
        )
        if not consts:
            errors.append(f"{fname}: missing add_constant LITENPU_PCIE_BAR0_BYTES")
        for raw in consts:
            try:
                val = int(raw.strip().replace("_", ""), 0)
            except ValueError:
                errors.append(f"{fname}: bad LITENPU_PCIE_BAR0_BYTES {raw!r}")
            else:
                if val != 0x10_0000:
                    errors.append(
                        f"{fname}: LITENPU_PCIE_BAR0_BYTES=0x{val:X} expected 0x100000"
                    )
        gm = re.search(
            r"csr_map\s*=\s*litenpu_pcie_csr_map\(\s*board_gpio\s*=\s*[\"'](\w+)[\"']\s*\)",
            cleaned,
        )
        if not gm:
            errors.append(f"{fname}: missing csr_map = litenpu_pcie_csr_map(board_gpio=...)")
        elif fname in expected_gpio and gm.group(1) != expected_gpio[fname]:
            errors.append(
                f"{fname}: board_gpio={gm.group(1)!r} expected {expected_gpio[fname]!r}"
            )
    if "NPU_PCI_BAR0_MAP_SIZE" in pci_defs:
        map_size = pci_obj.get("NPU_PCI_BAR0_MAP_SIZE")
        if map_size > 0x10_0000:
            errors.append("kernel BAR0 map exceeds target 1 MiB BAR0")
        if map_size % 4 != 0:
            errors.append("kernel BAR0 map size must be 32-bit word aligned")

    # Documented contract values (lightweight numeric presence checks).
    if readme_text is not None:
        if "64 KiB BAR0 window" not in readme_text:
            errors.append("README.md missing 64 KiB BAR0 window contract")
        ready_hex = f"0x{_BOOT_MAGIC_EXPECTED['READY']:08x}"
        if ready_hex not in readme_text.lower():
            errors.append(f"README.md missing READY magic {ready_hex}")
    if targets_readme_text is not None:
        if "1 MiB BAR0" not in targets_readme_text:
            errors.append("targets/README.md missing 1 MiB BAR0 contract")
        for token in ("0x2000", "0x5800"):
            if token not in targets_readme_text:
                errors.append(f"targets/README.md missing BAR0 offset {token}")
    if doc_api_text is not None:
        if "0x00..0xF8" not in doc_api_text:
            errors.append("docs/api_fpga.md missing CSR map token 0x00..0xF8")
        for token in ("0x2000", "0x8000", "0x800"):
            if token not in doc_api_text:
                errors.append(f"docs/api_fpga.md missing CSR map token {token}")
    return errors


def _feature_topology_decode_errors(
    abi_text: str,
    hal_text: str,
    cap_text: str,
    hwd_gen_text: str,
    hw_regs_text: str,
    hwfeature_cls,
    common_mod,
    hwd_mod,
) -> list[str]:
    """Pure topology/feature macro parity + decode helper (mutation-testable)."""
    errors: list[str] = []
    abi_defs = _parse_defines(abi_text)
    abi_enums = _parse_enums(abi_text)
    hal_defs = _parse_defines(hal_text)
    hal_enums = _parse_enums(hal_text)
    cap_defs = _parse_defines(cap_text)
    hwd_defs = _parse_defines(hwd_gen_text)
    hw_defs = _parse_defines(hw_regs_text)
    try:
        abi_obj = _CObject({**abi_defs, **abi_enums})
        hal_obj = _CObject({**abi_defs, **abi_enums, **hal_defs, **hal_enums})
        cap_obj = _CObject(cap_defs)
        hwd_obj = _CObject(hwd_defs)
        hw_obj = _CObject(hw_defs)
    except Exception as exc:  # pragma: no cover - defensive parser path
        return [f"feature/topology header parse failed: {exc}"]

    topo_expected = {
        "LITENPU_TOPOLOGY_MEM_LOCAL_BIT": 1,
        "LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT": 1,
        "LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK": 0x7F,
        "LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT": 8,
        "LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK": 0xFF,
        "LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT": 16,
        "LITENPU_TOPOLOGY_MAX_RING_ORDER_MASK": 0x1F,
        "LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT": 21,
        "LITENPU_TOPOLOGY_ONCHIP_KB_MASK": 0x7FF,
    }
    for name, expected in topo_expected.items():
        for tag, obj in (("abi", abi_obj), ("hal", hal_obj), ("hw_regs", hw_obj)):
            try:
                got = obj.get(name)
            except Exception as exc:
                errors.append(f"{tag} {name}: {exc}")
            else:
                if got != expected:
                    errors.append(f"{tag} {name}=0x{got:X} expected 0x{expected:X}")
        common_name = name.removeprefix("LITENPU_")
        if hasattr(common_mod, common_name):
            if int(getattr(common_mod, common_name)) != expected:
                errors.append(f"common.{common_name} != 0x{expected:X}")
    # Sample decode round-trip against independent packing formula.
    for mem_local, bits, depth, ring, kb in (
        (True, 48, 32, 16, 64),
        (False, 32, 2, 5, 0),
        (True, 64, 128, 31, 2047),
    ):
        expected_word = (
            (1 if mem_local else 0)
            | ((bits & 0x7F) << 1)
            | ((depth & 0xFF) << 8)
            | ((ring & 0x1F) << 16)
            | ((kb & 0x7FF) << 21)
        )
        got_word = int(common_mod.pack_topology_info(
            mem_is_device_local=mem_local,
            phys_addr_bits=bits,
            cmdq_fifo_depth=depth,
            max_ring_order=ring,
            onchip_kb=kb,
        ))
        if got_word != expected_word:
            errors.append(f"pack_topology_info=0x{got_word:08X} expected 0x{expected_word:08X}")
        # Decode using parsed ABI macro values (same expressions as boot ROM).
        try:
            dec_mem = 1 if (got_word & abi_obj.get("LITENPU_TOPOLOGY_MEM_LOCAL_BIT")) else 0
            dec_bits = (
                got_word >> abi_obj.get("LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT")
            ) & abi_obj.get("LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK")
            dec_depth = (
                got_word >> abi_obj.get("LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT")
            ) & abi_obj.get("LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK")
            dec_ring = (
                got_word >> abi_obj.get("LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT")
            ) & abi_obj.get("LITENPU_TOPOLOGY_MAX_RING_ORDER_MASK")
            dec_kb = (
                got_word >> abi_obj.get("LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT")
            ) & abi_obj.get("LITENPU_TOPOLOGY_ONCHIP_KB_MASK")
        except Exception as exc:
            errors.append(f"topology decode failed: {exc}")
        else:
            expected_dec = (1 if mem_local else 0, bits, depth, ring, kb)
            if (dec_mem, dec_bits, dec_depth, dec_ring, dec_kb) != expected_dec:
                errors.append(
                    f"topology decode {(dec_mem, dec_bits, dec_depth, dec_ring, dec_kb)} "
                    f"expected {expected_dec}"
                )

    # Feature bits + presets across ABI/HAL/capability/descriptor/generated-python/common.
    for name, expected in _FEATURE_BITS_EXPECTED.items():
        for tag, obj in (("abi", abi_obj), ("hal", hal_obj), ("cap", cap_obj)):
            try:
                got = obj.get(f"LITENPU_FEAT_{name}")
            except Exception as exc:
                errors.append(f"{tag} LITENPU_FEAT_{name}: {exc}")
            else:
                if got != expected:
                    errors.append(f"{tag} LITENPU_FEAT_{name}=0x{got:X} expected 0x{expected:X}")
        hwd_name = f"LP_HWD_FEAT_{name}"
        if hwd_name not in hwd_defs or hwd_obj.get(hwd_name) != expected:
            errors.append(f"generated {hwd_name} != 0x{expected:X}")
        if int(getattr(hwd_mod, f"HWD_FEAT_{name}")) != expected:
            errors.append(f"python HWD_FEAT_{name} != 0x{expected:X}")
        if int(getattr(hwfeature_cls, name)) != expected:
            errors.append(f"HWFeature.{name} != 0x{expected:X}")
        if name == "CORE_BASE":
            continue
        if name not in contract_gen.FEATURE_BITS:
            errors.append(f"contract_gen.FEATURE_BITS missing {name}")
        elif int(contract_gen.FEATURE_BITS[name]) != expected:
            errors.append(
                f"contract_gen.FEATURE_BITS[{name}]=0x{int(contract_gen.FEATURE_BITS[name]):X} "
                f"expected 0x{expected:X}"
            )
    for name, expected in _FEATURE_PRESETS_EXPECTED.items():
        for tag, obj in (("abi", abi_obj), ("hal", hal_obj), ("cap", cap_obj)):
            try:
                got = obj.get(f"LITENPU_FEAT_{name}")
            except Exception as exc:
                errors.append(f"{tag} LITENPU_FEAT_{name}: {exc}")
            else:
                if got != expected:
                    errors.append(f"{tag} LITENPU_FEAT_{name}=0x{got:X} expected 0x{expected:X}")
        if int(contract_gen.FEATURE_PRESETS[name]) != expected:
            errors.append(f"contract_gen.FEATURE_PRESETS[{name}] != 0x{expected:X}")
        if int(getattr(hwfeature_cls, name)) != expected:
            errors.append(f"HWFeature.{name} != 0x{expected:X}")
        parsed = hwfeature_cls.parse(name)
        if int(parsed) != expected:
            errors.append(f"HWFeature.parse({name!r})={int(parsed):#x} expected 0x{expected:X}")
        if hwfeature_cls.format_expr(expected) != name:
            errors.append(
                f"HWFeature.format_expr(0x{expected:X})={hwfeature_cls.format_expr(expected)!r} expected {name!r}"
            )
    if int(hwfeature_cls.CORE_BASE) != 0:
        errors.append("HWFeature.CORE_BASE != 0")
    # Direct expression tokens must decode to the same preset masks.
    expr_cases = {
        "CORE_BASE": 0x00,
        "POINTWISE|SPATIAL2D": 0x03,
        "POINTWISE+TRANSFORMER": 0x05,
        "VIT": 0x07,
        "FULL": 0x0F,
        "LOWBIT+CNN": 0x0B,
        "FULL-LOWBIT": 0x07,
    }
    for expr, expected in expr_cases.items():
        got = int(hwfeature_cls.parse(expr))
        if got != expected:
            errors.append(f"HWFeature.parse({expr!r})=0x{got:X} expected 0x{expected:X}")
    return errors


def _hal_requant_expected(
    acc: int,
    eff_bias: int,
    mult: int,
    rshift: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
) -> int:
    """Independent Python model of `litenpu_requantize_scalar` (HAL semantics)."""
    acc_b = int(acc) + int(eff_bias)
    if rshift > 62:
        prod = 0
        sh = 0
    else:
        prod = acc_b * int(mult)
        sh = int(rshift)
    nudged = prod + (1 << (sh - 1)) if sh > 0 else prod
    shifted = nudged >> sh if sh > 0 else nudged
    scaled = shifted + int(out_zp)
    if scaled < int(clamp_min):
        scaled = int(clamp_min)
    if scaled > int(clamp_max):
        scaled = int(clamp_max)
    return int(scaled)


# Deterministic requantization vectors exercising rshift 0/1/2/7/31/62/63/255, positive/negative
# nudge+floor behavior, clamps/out_zp, and INT32 extremes (effective_bias widened to 64-bit).
_REQUANT_VECTORS = [
    (5, -2, 7, 0, 0, -128, 127),
    (-5, 2, 7, 0, 3, -128, 127),
    (3, 0, 1, 1, 0, -128, 127),
    (-3, 0, 1, 1, 0, -128, 127),
    (1, 0, 1, 1, 0, -128, 127),
    (-1, 0, 1, 1, 0, -128, 127),
    (7, 0, 3, 2, 0, -128, 127),
    (-7, 0, 3, 2, 0, -128, 127),
    (-9, 0, 1, 2, 0, -128, 127),
    (1000, 0, 3, 7, 0, -128, 127),
    (-1000, 0, 3, 7, 0, -128, 127),
    (1, 0, 0x40000000, 31, 0, -128, 127),
    (-1, 0, 0x40000000, 31, 0, -128, 127),
    (2, 0, 0x40000000, 31, 5, -128, 127),
    (2, 0, 0x40000000, 62, 0, -128, 127),
    (-2, 0, 0x40000000, 62, 0, -128, 127),
    (0x7FFFFFFF, 0x7FFFFFFF, 0x40000000, 62, 0, -128, 127),
    (-0x80000000, -0x80000000, 0x40000000, 62, 0, -128, 127),
    (0x7FFFFFFF, 1, 0x7FFFFFFF, 62, 0, -128, 127),
    (0x7FFFFFFF, 0, -1, 0, 0, -128, 127),
    (-0x80000000, 0, 0x7FFFFFFF, 0, 0, -128, 127),
    (123, -45, 99, 63, -5, -128, 127),
    (-123, 45, 99, 63, 17, -128, 127),
    (123, -45, 99, 63, 127, 10, 20),
    (-123, 45, 99, 63, -127, -20, -10),
    (123, -45, 99, 255, 42, -128, 127),
    (-123, 45, 99, 255, -42, -128, 127),
    (123, -45, 99, 255, 127, -128, -100),
    (123, -45, 99, 255, -128, 100, 127),
    (5, 0, 100, 0, 0, -10, 10),
    (-5, 0, 100, 0, 0, -10, 10),
    (0, 0, 0, 0, 120, -128, 127),
    (0, 0, 0, 0, -120, -128, 127),
    (127, 0, 1, 0, 1, -128, 127),
    (-128, 0, 1, 0, -1, -128, 127),
]


def _requant_probe_source(main_text: str) -> str:
    fn = _extract_c_function(main_text, "ref_gemm_tile")
    if fn is None:
        raise AssertionError("could not extract ref_gemm_tile from main.c")
    vec_lines = []
    for idx, (acc, eff, mult, rsh, zp, cmin, cmax) in enumerate(_REQUANT_VECTORS):
        vec_lines.append(
            f"    {{ {acc}, {eff}, {mult}, {rsh}u, {zp}, {cmin}, {cmax} }}, /* {idx} */"
        )
    return (
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        '#include "litenpu_abi.h"\n'
        '#include "litenpu_hal.h"\n\n'
        + fn
        + "\n\n"
        "struct req_vec { int32_t acc; int32_t eff; int32_t mult; uint8_t rshift; int8_t zp; int16_t cmin; int16_t cmax; };\n"
        "static const struct req_vec g_vecs[] = {\n"
        + "\n".join(vec_lines)
        + "\n};\n"
        "static const int8_t g_x[6] = { 3, -4, -7, 5, 2, -1 };\n"
        "static const int8_t g_w[9] = { 1, 2, -3, 4, 5, -6, 7, -8, 9 };\n"
        "static const litenpu_channel_epilogue_t g_epi[3] = {\n"
        "    { 5, 0x40000000, 34u, 0, { 0u, 0u } },\n"
        "    { -17, 99, 1u, 0, { 0u, 0u } },\n"
        "    { 4, 0x7FFFFFFF, 63u, 0, { 0u, 0u } },\n"
        "};\n"
        "int main(void)\n"
        "{\n"
        "    unsigned i;\n"
        "    int8_t y[6];\n"
        "    for (i = 0u; i < (unsigned)(sizeof(g_vecs) / sizeof(g_vecs[0])); ++i) {\n"
        "        const struct req_vec *v = &g_vecs[i];\n"
        "        int r = (int)litenpu_requantize_scalar(v->acc, v->eff, v->mult, v->rshift,\n"
        "                                              v->zp, v->cmin, v->cmax);\n"
        "        printf(\"REQ %u %d\\n\", i, r);\n"
        "    }\n"
        "    ref_gemm_tile(g_x, g_w, g_epi, y, 2u, 3u, 2u, -7, -100, 100);\n"
        "    for (i = 0u; i < 6u; ++i) {\n"
        "        printf(\"GEMM %u %d\\n\", i, (int)y[i]);\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
    )


_C_PROBE_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_abi.h"
#include "litenpu_hal.h"
#include "litenpu_types.h"
#include "litenpu_hw_regs.h"
#include "litenpu_capability_gen.h"
#include "litenpu_plan_contract_gen.h"
#include "litenpu_hw_desc_contract_gen.h"

static int failures = 0;

static void check_eq(const char *name, uint64_t got, uint64_t exp)
{
    if (got != exp) {
        printf("FAIL %s got=0x%llx exp=0x%llx\n", name,
               (unsigned long long)got, (unsigned long long)exp);
        failures += 1;
    }
}

static void print_template(const char *tag, const litenpu_hw_tile_desc_t *d)
{
    uint32_t words[16];
    uint8_t raw[LP_HWD_BYTES];
    uint32_t i;
    lp_hwd_desc_unpack((const uint8_t *)d, words);
    (void)words;
    for (i = 0u; i < LP_HWD_BYTES; ++i) {
        raw[i] = ((const uint8_t *)d)[i];
    }
    printf("%s=", tag);
    for (i = 0u; i < LP_HWD_BYTES; ++i) {
        printf("%02x", (unsigned)raw[i]);
    }
    printf("\n");
}

int main(void)
{
    uint32_t i;
    uint32_t s;
    uint32_t op;
    uint32_t irq;
    uint32_t hash = 0x811C9DC5u;
    uint64_t base = 0x0000000212345678ULL;

    check_eq("sizeof_hwd", sizeof(litenpu_hw_tile_desc_t), LP_HWD_BYTES);
    check_eq("off_flags", offsetof(litenpu_hw_tile_desc_t, flags), LP_HWD_FIELD_FLAGS_OFFSET);
    check_eq("off_in_base", offsetof(litenpu_hw_tile_desc_t, in_base), LP_HWD_FIELD_IN_BASE_OFFSET);
    check_eq("off_weight_base", offsetof(litenpu_hw_tile_desc_t, weight_base), LP_HWD_FIELD_WEIGHT_BASE_OFFSET);
    check_eq("off_epi_base", offsetof(litenpu_hw_tile_desc_t, epi_base), LP_HWD_FIELD_EPI_BASE_OFFSET);
    check_eq("off_out_base", offsetof(litenpu_hw_tile_desc_t, out_base), LP_HWD_FIELD_OUT_BASE_OFFSET);
    check_eq("off_in_row_stride", offsetof(litenpu_hw_tile_desc_t, in_row_stride), LP_HWD_FIELD_IN_ROW_STRIDE_OFFSET);
    check_eq("off_out_row_stride", offsetof(litenpu_hw_tile_desc_t, out_row_stride), LP_HWD_FIELD_OUT_ROW_STRIDE_OFFSET);
    check_eq("off_k_len", offsetof(litenpu_hw_tile_desc_t, k_len), LP_HWD_FIELD_K_LEN_OFFSET);
    check_eq("off_quant_cfg", offsetof(litenpu_hw_tile_desc_t, quant_cfg), LP_HWD_FIELD_QUANT_CFG_OFFSET);
    check_eq("off_in2_base", offsetof(litenpu_hw_tile_desc_t, in2_base), LP_HWD_FIELD_IN2_BASE_OFFSET);
    check_eq("off_in2_stride", offsetof(litenpu_hw_tile_desc_t, in2_stride), LP_HWD_FIELD_IN2_STRIDE_OFFSET);
    check_eq("off_spatial_cfg", offsetof(litenpu_hw_tile_desc_t, spatial_cfg), LP_HWD_FIELD_SPATIAL_CFG_OFFSET);
    check_eq("off_window_cfg", offsetof(litenpu_hw_tile_desc_t, window_cfg), LP_HWD_FIELD_WINDOW_CFG_OFFSET);
    check_eq("off_pad_zp_cfg", offsetof(litenpu_hw_tile_desc_t, pad_zp_cfg), LP_HWD_FIELD_PAD_ZP_CFG_OFFSET);
    check_eq("off_tile_coord", offsetof(litenpu_hw_tile_desc_t, tile_coord), LP_HWD_FIELD_TILE_COORD_OFFSET);
    check_eq("off_addr_space_cfg", offsetof(litenpu_hw_tile_desc_t, addr_space_cfg), LP_HWD_FIELD_ADDR_SPACE_CFG_OFFSET);

    /* Software mirror constants vs generated header constants. */
    check_eq("w15_in_shift", LITENPU_W15_IN_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT);
    check_eq("w15_weight_shift", LITENPU_W15_WEIGHT_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_SHIFT);
    check_eq("w15_epi_shift", LITENPU_W15_EPI_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_EPI_SPACE_SHIFT);
    check_eq("w15_out_shift", LITENPU_W15_OUT_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT);
    check_eq("w15_in2_shift", LITENPU_W15_IN2_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_IN2_SPACE_SHIFT);
    check_eq("w15_lut_shift", LITENPU_W15_LUT_SPACE_SHIFT, LP_HWD_ADDR_SPACE_CFG_LUT_SPACE_SHIFT);
    check_eq("w15_space_mask", LITENPU_W15_SPACE_MASK, LP_HWD_ADDR_SPACE_CFG_IN_SPACE_MASK);
    check_eq("w15_irq", LITENPU_W15_IRQ_FENCE, LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_MASK << LP_HWD_ADDR_SPACE_CFG_IRQ_FENCE_SHIFT);
    check_eq("w15_op_space_shift", LITENPU_W15_OP_SPACE_ID_SHIFT, LP_HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT);
    check_eq("w15_opcode_shift", LITENPU_W15_DESC_OPCODE_SHIFT, LP_HWD_ADDR_SPACE_CFG_OPCODE_SHIFT);
    check_eq("w15_opcode_mask", LITENPU_W15_DESC_OPCODE_MASK, LP_HWD_ADDR_SPACE_CFG_OPCODE_MASK);
    check_eq("flag_accum_init", LITENPU_FLAG_ACCUM_INIT, LP_HWD_FLAGS_ACCUM_INIT_MASK << LP_HWD_FLAGS_ACCUM_INIT_SHIFT);
    check_eq("flag_accum_out", LITENPU_FLAG_ACCUM_OUT, LP_HWD_FLAGS_ACCUM_OUT_MASK << LP_HWD_FLAGS_ACCUM_OUT_SHIFT);
    check_eq("flag_per_channel", LITENPU_FLAG_PER_CHANNEL, LP_HWD_FLAGS_PER_CHANNEL_MASK << LP_HWD_FLAGS_PER_CHANNEL_SHIFT);
    check_eq("flag_fused_lut", LITENPU_FLAG_FUSED_LUT, LP_HWD_FLAGS_FUSED_LUT_MASK << LP_HWD_FLAGS_FUSED_LUT_SHIFT);
    check_eq("flag_asym_w_zp", LITENPU_FLAG_ASYM_W_ZP, LP_HWD_FLAGS_ASYM_W_ZP_MASK << LP_HWD_FLAGS_ASYM_W_ZP_SHIFT);
    check_eq("flag_modifier", LITENPU_FLAG_MODIFIER, LP_HWD_FLAGS_MODIFIER_MASK << LP_HWD_FLAGS_MODIFIER_SHIFT);
    check_eq("flag_spatial_im2col", LITENPU_FLAG_SPATIAL_IM2COL, LP_HWD_FLAGS_SPATIAL_IM2COL_MASK << LP_HWD_FLAGS_SPATIAL_IM2COL_SHIFT);
    check_eq("quant_reuse_epi", LITENPU_QUANT_REUSE_EPI, LP_HWD_QUANT_CFG_REUSE_EPI_MASK << LP_HWD_QUANT_CFG_REUSE_EPI_SHIFT);
    check_eq("quant_sp_cache_reset", LITENPU_QUANT_SP_CACHE_RESET, LP_HWD_QUANT_CFG_SP_CACHE_RESET_MASK << LP_HWD_QUANT_CFG_SP_CACHE_RESET_SHIFT);
    check_eq("quant_tile_blocked_in", LITENPU_QUANT_TILE_BLOCKED_IN, LP_HWD_QUANT_CFG_TILE_BLOCKED_IN_MASK << LP_HWD_QUANT_CFG_TILE_BLOCKED_IN_SHIFT);
    check_eq("quant_reuse_lut", LITENPU_QUANT_REUSE_LUT, LP_HWD_QUANT_CFG_REUSE_LUT_MASK << LP_HWD_QUANT_CFG_REUSE_LUT_SHIFT);
    check_eq("quant_win_sw_hi", LITENPU_QUANT_WIN_SW_HI, LP_HWD_QUANT_CFG_WIN_SW_HI_MASK << LP_HWD_QUANT_CFG_WIN_SW_HI_SHIFT);
    check_eq("quant_win_sh_hi", LITENPU_QUANT_WIN_SH_HI, LP_HWD_QUANT_CFG_WIN_SH_HI_MASK << LP_HWD_QUANT_CFG_WIN_SH_HI_SHIFT);
    check_eq("quant_win_kw_hi", LITENPU_QUANT_WIN_KW_HI, LP_HWD_QUANT_CFG_WIN_KW_HI_MASK << LP_HWD_QUANT_CFG_WIN_KW_HI_SHIFT);
    check_eq("quant_win_kh_hi", LITENPU_QUANT_WIN_KH_HI, LP_HWD_QUANT_CFG_WIN_KH_HI_MASK << LP_HWD_QUANT_CFG_WIN_KH_HI_SHIFT);
    check_eq("dtype_int8", LITENPU_DTYPE_INT8, LP_HWD_DTYPE_INT8);
    check_eq("dtype_uint8", LITENPU_DTYPE_UINT8, LP_HWD_DTYPE_UINT8);
    check_eq("dtype_int16", LITENPU_DTYPE_INT16, LP_HWD_DTYPE_INT16);
    check_eq("dtype_int32", LITENPU_DTYPE_INT32, LP_HWD_DTYPE_INT32);
    check_eq("dtype_int4", LITENPU_DTYPE_INT4, LP_HWD_DTYPE_INT4);
    check_eq("dtype_uint4", LITENPU_DTYPE_UINT4, LP_HWD_DTYPE_UINT4);
    check_eq("dtype_fp16", LITENPU_DTYPE_FP16, LP_HWD_DTYPE_FP16);
    check_eq("dtype_bf16", LITENPU_DTYPE_BF16, LP_HWD_DTYPE_BF16);
    check_eq("dtype_fp32", LITENPU_DTYPE_FP32, LP_HWD_DTYPE_FP32);
    check_eq("space_raw", LITENPU_SPACE_RAW, LP_HWD_SPACE_RAW);
    check_eq("space_weights", LITENPU_SPACE_WEIGHTS, LP_HWD_SPACE_WEIGHTS);
    check_eq("space_arena", LITENPU_SPACE_ARENA, LP_HWD_SPACE_ARENA);
    check_eq("space_input", LITENPU_SPACE_INPUT, LP_HWD_SPACE_INPUT);
    check_eq("space_output", LITENPU_SPACE_OUTPUT, LP_HWD_SPACE_OUTPUT);
    check_eq("space_aux_kv", LITENPU_SPACE_AUX_KV, LP_HWD_SPACE_AUX_KV);
    check_eq("space_lut", LITENPU_SPACE_LUT, LP_HWD_SPACE_LUT);
    check_eq("space_onchip", LITENPU_SPACE_ONCHIP, LP_HWD_SPACE_ONCHIP);
    check_eq("desc_tile", LITENPU_DESC_OP_TILE, LP_HWD_DESC_OPCODE_TILE);
    check_eq("desc_set_base", LITENPU_DESC_OP_SET_BASE, LP_HWD_DESC_OPCODE_OP_SET_BASE);
    check_eq("desc_nop", LITENPU_DESC_OP_NOP_FENCE, LP_HWD_DESC_OPCODE_OP_NOP_FENCE);
    check_eq("hw_op_gemm", LITENPU_HW_OP_GEMM, LP_HWD_OP_MODE_GEMM);
    check_eq("hw_op_dw", LITENPU_HW_OP_DW_CONV, LP_HWD_OP_MODE_DW_CONV);
    check_eq("hw_op_maxpool", LITENPU_HW_OP_MAXPOOL, LP_HWD_OP_MODE_MAXPOOL);
    check_eq("hw_op_avgpool", LITENPU_HW_OP_AVGPOOL, LP_HWD_OP_MODE_AVGPOOL);
    check_eq("hw_op_elem_add", LITENPU_HW_OP_ELEMWISE_ADD, LP_HWD_OP_MODE_ELEMWISE_ADD);
    check_eq("hw_op_elem_mul", LITENPU_HW_OP_ELEMWISE_MUL, LP_HWD_OP_MODE_ELEMWISE_MUL);
    check_eq("hw_op_lut_act", LITENPU_HW_OP_LUT_ACT, LP_HWD_OP_MODE_LUT_ACT);
    check_eq("hw_op_dma2d", LITENPU_HW_OP_DMA_2D_OP, LP_HWD_OP_MODE_DMA_2D_OP);
    check_eq("hw_op_transpose", LITENPU_HW_OP_TRANSPOSE_2D, LP_HWD_OP_MODE_TRANSPOSE_2D);
    check_eq("hw_op_bmm", LITENPU_HW_OP_BMM_DYN, LP_HWD_OP_MODE_BMM_DYN);
    check_eq("hw_op_layernorm", LITENPU_HW_OP_LAYERNORM, LP_HWD_OP_MODE_LAYERNORM);
    check_eq("hw_op_rmsnorm", LITENPU_HW_OP_RMSNORM, LP_HWD_OP_MODE_RMSNORM);
    check_eq("hw_op_row_softmax", LITENPU_HW_OP_ROW_SOFTMAX, LP_HWD_OP_MODE_ROW_SOFTMAX);
    check_eq("dma_copy", LITENPU_DMA_OP_COPY_2D, LP_HWD_DMA_SUBMODE_COPY_2D);
    check_eq("dma_fill", LITENPU_DMA_OP_FILL_CONST, LP_HWD_DMA_SUBMODE_FILL_CONST);
    check_eq("dma_resize", LITENPU_DMA_OP_RESIZE_NN, LP_HWD_DMA_SUBMODE_RESIZE_NN);
    check_eq("dma_gather", LITENPU_DMA_OP_GATHER_ROWS, LP_HWD_DMA_SUBMODE_GATHER_ROWS);
    check_eq("feat_pointwise", LITENPU_FEAT_POINTWISE, LP_HWD_FEAT_POINTWISE);
    check_eq("feat_spatial2d", LITENPU_FEAT_SPATIAL2D, LP_HWD_FEAT_SPATIAL2D);
    check_eq("feat_transformer", LITENPU_FEAT_TRANSFORMER, LP_HWD_FEAT_TRANSFORMER);
    check_eq("feat_lowbit", LITENPU_FEAT_LOWBIT, LP_HWD_FEAT_LOWBIT);
    check_eq("lowbit_group_entry", LITENPU_LOWBIT_GROUP_ENTRY_BYTES, LP_HWD_LOWBIT_GROUP_ENTRY_BYTES);
    check_eq("lowbit_group_max", LITENPU_LOWBIT_GROUP_MAX_MULT, LP_HWD_LOWBIT_GROUP_MAX_MULT);
    check_eq("window_grp_shift_off", LITENPU_WINDOW_GRP_KT_SHIFT(5), 5u << LP_HWD_WINDOW_CFG_GRP_KT_SH_SHIFT);
    check_eq("window_grp_shift_get", LITENPU_WINDOW_GET_GRP_KT_SHIFT(LITENPU_WINDOW_GRP_KT_SHIFT(5)), 5u);
    check_eq("spatial_aux_global", LITENPU_SPATIAL_AUX_GLOBAL_POOL, 1u << 0);
    check_eq("spatial_aux_exclude", LITENPU_SPATIAL_AUX_EXCLUDE_PAD, 1u << 1);
    check_eq("spatial_aux_pool_bypass", LITENPU_SPATIAL_AUX_POOL_BYPASS, 1u << 2);
    check_eq("spatial_aux_cache_reset", LITENPU_SPATIAL_AUX_CACHE_RESET, 1u << 3);
    check_eq("norm_aux_causal", LITENPU_NORM_AUX_CAUSAL_ROW_INC, 1u << 0);

    /* Boot-ROM CSR offsets used by software/pcie_boot_rom/main.c (all 0x00..0xF8 subset). */
    check_eq("reg_caps0", LITENPU_REG_CAPS0, 0x00u);
    check_eq("reg_caps1", LITENPU_REG_CAPS1, 0x04u);
    check_eq("reg_dtype_mask", LITENPU_REG_DTYPE_MASK, 0x08u);
    check_eq("reg_ctrl", LITENPU_REG_CTRL, 0x0Cu);
    check_eq("reg_status", LITENPU_REG_STATUS, 0x10u);
    check_eq("reg_perf_cycles", LITENPU_REG_PERF_CYCLES, 0x38u);
    check_eq("reg_perf_stall", LITENPU_REG_PERF_STALL_CYCLES, 0x3Cu);
    check_eq("reg_feature_mask", LITENPU_REG_FEATURE_MASK, 0x40u);
    check_eq("reg_base_reg0_lo", LITENPU_REG_BASE_REG0_LO, 0x60u);
    check_eq("reg_dma_timeout", LITENPU_REG_DMA_TIMEOUT_CYCLES, 0xA0u);
    check_eq("reg_irq_status", LITENPU_REG_IRQ_STATUS, 0xA4u);
    check_eq("reg_irq_enable", LITENPU_REG_IRQ_ENABLE, 0xA8u);
    check_eq("reg_topology_info", LITENPU_REG_TOPOLOGY_INFO, 0xACu);
    check_eq("reg_vram_bytes_lo", LITENPU_REG_VRAM_BYTES_LO, 0xB0u);
    check_eq("reg_vram_bytes_hi", LITENPU_REG_VRAM_BYTES_HI, 0xB4u);
    check_eq("reg_cmdq_ctrl", LITENPU_REG_CMDQ_CTRL, 0xB8u);
    check_eq("reg_cmdq_status", LITENPU_REG_CMDQ_STATUS, 0xBCu);
    check_eq("reg_cmdq_ring_base_lo", LITENPU_REG_CMDQ_RING_BASE_LO, 0xC0u);
    check_eq("reg_cmdq_ring_base_hi", LITENPU_REG_CMDQ_RING_BASE_HI, 0xC4u);
    check_eq("reg_cmdq_ring_order", LITENPU_REG_CMDQ_RING_ORDER, 0xC8u);
    check_eq("reg_cmdq_wptr", LITENPU_REG_CMDQ_WPTR, 0xCCu);
    check_eq("reg_cmdq_rptr", LITENPU_REG_CMDQ_RPTR, 0xD0u);
    check_eq("reg_cmdq_completed_seq", LITENPU_REG_CMDQ_COMPLETED_SEQ, 0xD4u);
    check_eq("reg_cmdq_err_idx", LITENPU_REG_CMDQ_ERR_IDX, 0xD8u);
    check_eq("reg_info_hw_info", LITENPU_REG_INFO_HW_INFO, 0xDCu);
    check_eq("reg_info_npu_clk_hz", LITENPU_REG_INFO_NPU_CLK_HZ, 0xE0u);
    check_eq("reg_info_sys_clk_hz", LITENPU_REG_INFO_SYS_CLK_HZ, 0xE4u);
    check_eq("reg_info_hw_config_id", LITENPU_REG_INFO_HW_CONFIG_ID, 0xE8u);
    check_eq("reg_total_busy_lo", LITENPU_REG_TOTAL_BUSY_CYCLES_LO, 0xECu);
    check_eq("reg_total_busy_hi", LITENPU_REG_TOTAL_BUSY_CYCLES_HI, 0xF0u);
    check_eq("reg_total_stall_lo", LITENPU_REG_TOTAL_STALL_CYCLES_LO, 0xF4u);
    check_eq("reg_total_stall_hi", LITENPU_REG_TOTAL_STALL_CYCLES_HI, 0xF8u);
    check_eq("reg_bank_bytes", LITENPU_REG_BANK_BYTES, 0xFCu);
    check_eq("core_csr_stride", LITENPU_CORE_CSR_STRIDE_DEFAULT, 0x800u);
    check_eq("info_clocks_valid", LITENPU_INFO_CLOCKS_VALID, 1u);
    check_eq("info_monotonic", LITENPU_INFO_MONOTONIC_TELEMETRY, 2u);
    check_eq("info_clock_async", LITENPU_INFO_CLOCK_DOMAIN_ASYNC, 4u);
    check_eq("info_config_id_valid", LITENPU_INFO_CONFIG_ID_VALID, 8u);
    check_eq("info_abi_shift", LITENPU_INFO_ABI_VERSION_SHIFT, 8u);
    check_eq("info_abi_mask", LITENPU_INFO_ABI_VERSION_MASK, 0xFFu);
    check_eq("info_abi_version", LITENPU_INFO_ABI_VERSION, 1u);

    /* Shared ABI/HAL/status/CMDQ/IRQ/topology/feature decode parity. */
    check_eq("hal_ok", LITENPU_OK, 0u);
    check_eq("hal_err_plan_count", (uint64_t)(int64_t)LITENPU_ERR_PLAN_COUNT, (uint64_t)(int64_t)-28);
    check_eq("hal_ctrl_start", LITENPU_CTRL_START, 1u);
    check_eq("hal_ctrl_reset", LITENPU_CTRL_SOFT_RESET, 2u);
    check_eq("hal_status_timeout", LITENPU_STATUS_DMA_TIMEOUT, 16u);
    check_eq("hal_cmdq_abort", LITENPU_CMDQ_CTRL_ABORT, 1u);
    check_eq("hal_cmdq_status_timeout", LITENPU_CMDQ_STATUS_DMA_TIMEOUT, 32u);
    check_eq("hal_cmdq_depth_shift", LITENPU_CMDQ_STATUS_DEPTH_SHIFT, 8u);
    check_eq("hal_cmdq_onchip_shift", LITENPU_CMDQ_STATUS_ONCHIP_KB_SHIFT, 16u);
    check_eq("hal_hw_desc_bytes", LITENPU_HW_DESC_BYTES, 64u);
    check_eq("hal_hw_desc_words", LITENPU_HW_DESC_WORDS, 16u);
    check_eq("hal_cmd_ring_default_cap", LITENPU_CMD_RING_DEFAULT_CAP, 2048u);
    check_eq("feat_core_base", LITENPU_FEAT_CORE_BASE, 0u);
    check_eq("feat_cnn", LITENPU_FEAT_CNN, LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D);
    check_eq("feat_seq_tf", LITENPU_FEAT_SEQ_TF, LITENPU_FEAT_POINTWISE | LITENPU_FEAT_TRANSFORMER);
    check_eq("feat_vit", LITENPU_FEAT_VIT, LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_TRANSFORMER);
    check_eq("feat_full", LITENPU_FEAT_FULL, LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_TRANSFORMER | LITENPU_FEAT_LOWBIT);
    check_eq("plan_desc_shift", LP_HW_TILE_DESC_OPCODE_SHIFT, LITENPU_W15_DESC_OPCODE_SHIFT);
    check_eq("plan_desc_mask", LP_HW_TILE_DESC_OPCODE_MASK, LITENPU_W15_DESC_OPCODE_MASK);
    check_eq("plan_set_base", LP_HW_TILE_DESC_OP_SET_BASE, LITENPU_DESC_OP_SET_BASE);
    check_eq("plan_nop_fence", LP_HW_TILE_DESC_OP_NOP_FENCE, LITENPU_DESC_OP_NOP_FENCE);
    {
        uint32_t topo = 0x08102061u; /* local=1, bits=48, depth=32, ring=16, onchip_kb=64 */
        uint32_t t_mem = (topo & LITENPU_TOPOLOGY_MEM_LOCAL_BIT) ? 1u : 0u;
        uint32_t t_ab = (topo >> LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) & LITENPU_TOPOLOGY_PHYS_ADDR_BITS_MASK;
        uint32_t t_qd = (topo >> LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT) & LITENPU_TOPOLOGY_CMDQ_DEPTH_MASK;
        uint32_t t_ro = (topo >> LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT) & LITENPU_TOPOLOGY_MAX_RING_ORDER_MASK;
        uint32_t t_kb = (topo >> LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT) & LITENPU_TOPOLOGY_ONCHIP_KB_MASK;
        check_eq("topo_word_expected", topo,
                 (LITENPU_TOPOLOGY_MEM_LOCAL_BIT) |
                 ((uint32_t)48u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT) |
                 ((uint32_t)32u << LITENPU_TOPOLOGY_CMDQ_DEPTH_SHIFT) |
                 ((uint32_t)16u << LITENPU_TOPOLOGY_MAX_RING_ORDER_SHIFT) |
                 ((uint32_t)64u << LITENPU_TOPOLOGY_ONCHIP_KB_SHIFT));
        check_eq("topo_mem", t_mem, 1u);
        check_eq("topo_ab", t_ab, 48u);
        check_eq("topo_qd", t_qd, 32u);
        check_eq("topo_ro", t_ro, 16u);
        check_eq("topo_kb", t_kb, 64u);
    }

    /* Packer equality over deterministic coverage. */
    for (i = 0u; i < 64u; ++i) {
        uint8_t sp[6];
        uint32_t w_sw;
        uint32_t w_gen;
        uint8_t opcode = (uint8_t)(i & 0xFu);
        uint8_t op_space = (uint8_t)((i >> 4) & 0x7u);
        irq = (uint32_t)((i >> 3) & 1u);
        sp[0] = (uint8_t)((i * 3u) & 7u);
        sp[1] = (uint8_t)((i * 5u + 1u) & 7u);
        sp[2] = (uint8_t)((i * 7u + 2u) & 7u);
        sp[3] = (uint8_t)((i * 11u + 3u) & 7u);
        sp[4] = (uint8_t)((i * 13u + 4u) & 7u);
        sp[5] = (uint8_t)((i * 17u + 5u) & 7u);
        w_sw = litenpu_pack_addr_space_cfg(
            sp[0], sp[1], sp[2], sp[3], sp[4], sp[5],
            (uint8_t)irq, op_space, opcode);
        w_gen = lp_hwd_pack_addr_space_cfg(
            sp[0], sp[1], sp[2], sp[3], sp[4], sp[5],
            (uint8_t)irq, op_space, opcode);
        if (w_sw != w_gen) {
            printf("FAIL pack_sample_%u sw=0x%08x gen=0x%08x\n", i, w_sw, w_gen);
            failures += 1;
        }
        hash = (hash ^ w_sw) * 16777619u;
    }
    for (s = 0u; s <= 7u; ++s) {
        for (op = 0u; op <= 15u; ++op) {
            for (irq = 0u; irq <= 1u; ++irq) {
                uint32_t w_sw = litenpu_pack_addr_space_cfg(
                    (uint8_t)s, (uint8_t)(7u - s), (uint8_t)s, (uint8_t)s,
                    (uint8_t)((s + 3u) & 7u), (uint8_t)((s + 5u) & 7u),
                    (uint8_t)irq, (uint8_t)s, (uint8_t)op);
                uint32_t w_gen = lp_hwd_pack_addr_space_cfg(
                    (uint8_t)s, (uint8_t)(7u - s), (uint8_t)s, (uint8_t)s,
                    (uint8_t)((s + 3u) & 7u), (uint8_t)((s + 5u) & 7u),
                    (uint8_t)irq, (uint8_t)s, (uint8_t)op);
                if (w_sw != w_gen) {
                    printf("FAIL pack_grid s=%u op=%u irq=%u\n", s, op, irq);
                    failures += 1;
                }
            }
        }
    }
    printf("pack_hash=0x%08x\n", hash);
    printf("c_probe_failures=%d\n", failures);

    /* Descriptor init helpers vs generated header. */
    for (s = 0u; s <= 6u; ++s) {
        for (irq = 0u; irq <= 1u; ++irq) {
            litenpu_hw_tile_desc_t d;
            uint32_t words[16];
            uint8_t gen_raw[LP_HWD_BYTES];
            uint32_t j;
            litenpu_hw_desc_init_set_base(&d, (uint8_t)s, base, (uint8_t)irq);
            lp_hwd_desc_make_set_base(words, (uint8_t)s, base, (uint8_t)irq);
            lp_hwd_desc_pack(words, gen_raw);
            if (memcmp(&d, gen_raw, LP_HWD_BYTES) != 0) {
                printf("FAIL set_base_%u_%u\n", s, irq);
                failures += 1;
            }
            litenpu_hw_desc_init_nop_fence(&d, (uint8_t)irq);
            lp_hwd_desc_make_nop_fence(words, (uint8_t)irq);
            lp_hwd_desc_pack(words, gen_raw);
            if (memcmp(&d, gen_raw, LP_HWD_BYTES) != 0) {
                printf("FAIL nop_fence_%u\n", irq);
                failures += 1;
            }
            (void)j;
        }
    }

    /* Emit sample templates for Python hwd byte-equality checks. */
    {
        litenpu_hw_tile_desc_t d;
        litenpu_hw_desc_init_set_base(&d, (uint8_t)LITENPU_SPACE_WEIGHTS, base, 1u);
        print_template("set_base_sample", &d);
        litenpu_hw_desc_init_nop_fence(&d, 0u);
        print_template("nop_fence_sample", &d);
    }
    printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
'''


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not gcc:
            raise AssertionError("host C compiler is required (no silent skip)")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found")
    return argv


def _compile_probe() -> Path:
    cc = _find_cc()
    _WORK.mkdir(parents=True, exist_ok=True)
    src = _WORK / "boot_rom_contract_probe.c"
    src.write_text(_C_PROBE_SRC, encoding="utf-8")
    binary = _WORK / "boot_rom_contract_probe"
    cmd = [
        *cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
        "-I", str(_REPO_ROOT / "software" / "include"),
        "-I", str(_REPO_ROOT / "driver" / "include" / "internal"),
        str(src), "-o", str(binary),
    ]
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True,
                          timeout=120, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"probe compile failed:\n{proc.stdout}{proc.stderr}")
    return binary


def _run_requant_probe(main_text: str) -> tuple[int, str]:
    cc = _find_cc()
    _WORK.mkdir(parents=True, exist_ok=True)
    src = _WORK / "boot_rom_requant_probe.c"
    src.write_text(_requant_probe_source(main_text), encoding="utf-8")
    binary = _WORK / "boot_rom_requant_probe"
    cmd = [
        *cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
        "-I", str(_REPO_ROOT / "software" / "include"),
        str(src), "-o", str(binary),
    ]
    proc = subprocess.run(
        cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True,
        timeout=120, check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"requant probe compile failed:\n{proc.stdout}{proc.stderr}")
    run = subprocess.run(
        [str(binary)], cwd=str(_REPO_ROOT), capture_output=True, text=True,
        timeout=120, check=False,
    )
    return run.returncode, run.stdout + run.stderr


def _mem_ready_probe_source(main_text: str) -> str:
    wait_fn = _extract_c_function(main_text, "wait_mem_status_ready")
    magic_fn = _extract_c_function(main_text, "select_final_boot_magic")
    if wait_fn is None or magic_fn is None:
        raise AssertionError(
            "could not extract wait_mem_status_ready/select_final_boot_magic from main.c"
        )
    return (
        "#include <stdint.h>\n"
        "#include <stdio.h>\n\n"
        "#define PCIE_BOOT_MAGIC_READY 0x4C4E5052u\n"
        "#define PCIE_BOOT_MAGIC_DDR_ERR 0x4C4E4544u\n"
        "#define PCIE_BOOT_MAGIC_ST_ERR 0x4C4E4553u\n\n"
        "static uint32_t g_reads;\n"
        "static uint32_t g_ready_after;\n"
        "static uint32_t stub_mem_status_ready_read(void)\n"
        "{\n"
        "    g_reads++;\n"
        "    return (g_ready_after != 0u && g_reads >= g_ready_after) ? 1u : 0u;\n"
        "}\n"
        "#define mem_status_ready_read() stub_mem_status_ready_read()\n\n"
        + wait_fn
        + "\n\n"
        + magic_fn
        + "\n\n"
        "int main(void)\n"
        "{\n"
        "    int failures = 0;\n"
        "    int ok;\n"
        "    g_reads = 0u;\n"
        "    g_ready_after = 0u;\n"
        "    ok = wait_mem_status_ready(4u);\n"
        "    if (ok != 0 || g_reads != 4u) {\n"
        "        printf(\"FAIL timeout ok=%d reads=%u\\n\", ok, (unsigned)g_reads);\n"
        "        failures++;\n"
        "    }\n"
        "    if (select_final_boot_magic(ok, -1) != PCIE_BOOT_MAGIC_DDR_ERR) {\n"
        "        printf(\"FAIL timeout_magic_rc_neg\\n\");\n"
        "        failures++;\n"
        "    }\n"
        "    if (select_final_boot_magic(ok, 0) != PCIE_BOOT_MAGIC_DDR_ERR) {\n"
        "        printf(\"FAIL timeout_magic_rc_zero\\n\");\n"
        "        failures++;\n"
        "    }\n"
        "    g_reads = 0u;\n"
        "    g_ready_after = 3u;\n"
        "    ok = wait_mem_status_ready(10u);\n"
        "    if (ok != 1 || g_reads != 3u) {\n"
        "        printf(\"FAIL ready ok=%d reads=%u\\n\", ok, (unsigned)g_reads);\n"
        "        failures++;\n"
        "    }\n"
        "    if (select_final_boot_magic(ok, 0) != PCIE_BOOT_MAGIC_READY) {\n"
        "        printf(\"FAIL ready_magic\\n\");\n"
        "        failures++;\n"
        "    }\n"
        "    if (select_final_boot_magic(ok, -1) != PCIE_BOOT_MAGIC_ST_ERR) {\n"
        "        printf(\"FAIL st_err_magic\\n\");\n"
        "        failures++;\n"
        "    }\n"
        "    printf(\"mem_ready_probe=%s\\n\", failures == 0 ? \"PASS\" : \"FAIL\");\n"
        "    return failures == 0 ? 0 : 1;\n"
        "}\n"
    )


def _run_mem_ready_probe(main_text: str) -> tuple[int, str]:
    cc = _find_cc()
    _WORK.mkdir(parents=True, exist_ok=True)
    src = _WORK / "boot_rom_mem_ready_probe.c"
    src.write_text(_mem_ready_probe_source(main_text), encoding="utf-8")
    binary = _WORK / "boot_rom_mem_ready_probe"
    cmd = [
        *cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
        str(src), "-o", str(binary),
    ]
    proc = subprocess.run(
        cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True,
        timeout=120, check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"mem-ready probe compile failed:\n{proc.stdout}{proc.stderr}")
    run = subprocess.run(
        [str(binary)], cwd=str(_REPO_ROOT), capture_output=True, text=True,
        timeout=120, check=False,
    )
    return run.returncode, run.stdout + run.stderr


def _bootrom_host_syntax_errors(main_text: str) -> list[str]:
    """Host syntax-only compile of main.c in LiteDRAM and generic memory-ready configs."""
    cc = _find_cc()
    work = Path(_WORK)
    work.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    configs = (
        ("litedram", True, False),
        ("mem_ready", False, True),
    )
    for tag, with_litedram, with_mem_status in configs:
        root = (work / f"host_stub_{tag}").resolve()
        (root / "generated").mkdir(parents=True, exist_ok=True)
        (root / "libbase").mkdir(parents=True, exist_ok=True)
        csr_lines = [
            "#ifndef __GENERATED_CSR_H",
            "#define __GENERATED_CSR_H",
            "#include <stdint.h>",
            "#define CSR_BASE 0xf0000000L",
            "#define CSR_LITENPU_BASE (CSR_BASE + 0x2000L)",
        ]
        if with_litedram:
            csr_lines.append("#define CSR_SDRAM_BASE (CSR_BASE + 0x4000L)")
        if with_mem_status:
            csr_lines.extend([
                "#define CSR_MEM_STATUS_BASE (CSR_BASE + 0xB800L)",
                "static inline uint32_t mem_status_ready_read(void) { return 1u; }",
            ])
        csr_lines.append("#endif")
        (root / "generated" / "csr.h").write_text(
            "\n".join(csr_lines) + "\n", encoding="utf-8",
        )
        (root / "generated" / "mem.h").write_text("/* host stub */\n", encoding="utf-8")
        (root / "generated" / "soc.h").write_text(
            "#define LITENPU_VRAM_BYTES_LO 0u\n"
            "#define LITENPU_VRAM_BYTES_HI 0u\n",
            encoding="utf-8",
        )
        (root / "irq.h").write_text("/* host stub */\n", encoding="utf-8")
        (root / "libbase" / "uart.h").write_text("/* host stub */\n", encoding="utf-8")
        (root / "system.h").write_text(
            "#ifndef __SYSTEM_H\n"
            "#define __SYSTEM_H\n"
            "static inline void flush_cpu_dcache(void) {}\n"
            "#endif\n",
            encoding="utf-8",
        )
        sdram_h = root / "liblitedram" / "sdram.h"
        if with_litedram:
            sdram_h.parent.mkdir(parents=True, exist_ok=True)
            sdram_h.write_text(
                "#ifndef __LIBLITEDRAM_SDRAM_H\n"
                "#define __LIBLITEDRAM_SDRAM_H\n"
                "static inline int sdram_init(void) { return 1; }\n"
                "#endif\n",
                encoding="utf-8",
            )
        elif sdram_h.exists():
            sdram_h.unlink()
        src = (work / f"boot_rom_syntax_{tag}.c").resolve()
        src.write_text(main_text, encoding="utf-8")
        cmd = [
            *cc, "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
            "-I", str(root),
            "-I", str(_REPO_ROOT / "software" / "include"),
            str(src),
        ]
        proc = subprocess.run(
            cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True,
            timeout=120, check=False,
        )
        if proc.returncode != 0:
            errors.append(
                f"{tag} host syntax compile failed:\n{proc.stdout}{proc.stderr}"
            )
    return errors


def _legacy_bootrom_requant_expected(
    acc: int,
    eff_bias: int,
    mult: int,
    rshift: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
) -> int:
    """Original boot-ROM local formula (valid only for rshift <= 62) for equivalence proof."""
    acc_b = int(acc) + int(eff_bias)
    prod = acc_b * int(mult)
    nudge = (1 << (rshift - 1)) if rshift > 0 else 0
    nudged = prod + nudge
    if rshift > 0:
        shifted = (nudged >> rshift) if nudged >= 0 else ~((~nudged) >> rshift)
    else:
        shifted = nudged
    scaled = shifted + int(out_zp)
    if scaled < int(clamp_min):
        scaled = int(clamp_min)
    if scaled > int(clamp_max):
        scaled = int(clamp_max)
    return int(scaled)


class TestBootRomContractParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        abi_defs = _parse_defines(_ABI_H.read_text(encoding="utf-8"))
        hal_defs = _parse_defines(_HAL_H.read_text(encoding="utf-8"))
        gen_defs = _parse_defines(_GEN_H.read_text(encoding="utf-8"))
        cls.abi_consts = _CObject({**abi_defs, **_parse_enums(_ABI_H.read_text(encoding="utf-8"))})
        cls.hal_consts = _CObject({
            **abi_defs, **hal_defs,
            **_parse_enums(_ABI_H.read_text(encoding="utf-8")),
            **_parse_enums(_HAL_H.read_text(encoding="utf-8")),
        })
        cls.gen_consts = _CObject({
            **gen_defs,
            **_parse_enums(_GEN_H.read_text(encoding="utf-8")),
        })
        cls.probe = _compile_probe()
        proc = subprocess.run(
            [str(cls.probe)], cwd=str(_REPO_ROOT), capture_output=True, text=True,
            timeout=120, check=False,
        )
        cls.probe_text = proc.stdout
        if proc.returncode != 0:
            raise AssertionError(
                f"boot-ROM contract probe failed rc={proc.returncode}:\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        cls.probe_fields = dict(
            line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line
        )

    def test_01_w15_dtype_space_desc_feature_enum_parity_python_and_c(self) -> None:
        self.assertEqual(self.probe_fields.get("result"), "PASS", self.probe_text)
        self.assertEqual(int(self.probe_fields["c_probe_failures"]), 0)

        # W15 addr_space_cfg layout.
        abi = self.abi_consts
        gen = self.gen_consts
        pairs = {
            "LITENPU_W15_IN_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT"),
            "LITENPU_W15_WEIGHT_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_SHIFT"),
            "LITENPU_W15_EPI_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_EPI_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_EPI_SPACE_SHIFT"),
            "LITENPU_W15_OUT_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT"),
            "LITENPU_W15_IN2_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_IN2_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_IN2_SPACE_SHIFT"),
            "LITENPU_W15_LUT_SPACE_SHIFT": ("HWD_ADDR_SPACE_CFG_LUT_SPACE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_LUT_SPACE_SHIFT"),
            "LITENPU_W15_SPACE_MASK": ("HWD_ADDR_SPACE_CFG_IN_SPACE_MASK", "LP_HWD_ADDR_SPACE_CFG_IN_SPACE_MASK"),
            "LITENPU_W15_OP_SPACE_ID_SHIFT": ("HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT", "LP_HWD_ADDR_SPACE_CFG_OP_SPACE_ID_SHIFT"),
            "LITENPU_W15_DESC_OPCODE_SHIFT": ("HWD_ADDR_SPACE_CFG_OPCODE_SHIFT", "LP_HWD_ADDR_SPACE_CFG_OPCODE_SHIFT"),
            "LITENPU_W15_DESC_OPCODE_MASK": ("HWD_ADDR_SPACE_CFG_OPCODE_MASK", "LP_HWD_ADDR_SPACE_CFG_OPCODE_MASK"),
        }
        for sw_name, (py_name, c_name) in pairs.items():
            with self.subTest(const=sw_name):
                self.assertEqual(abi.get(sw_name), int(getattr(hwd, py_name)))
                self.assertEqual(gen.get(c_name), int(getattr(hwd, py_name)))
        self.assertEqual(
            abi.get("LITENPU_W15_IRQ_FENCE"),
            int(hwd.HWD_ADDR_SPACE_CFG_IRQ_FENCE_MASK) << int(hwd.HWD_ADDR_SPACE_CFG_IRQ_FENCE_SHIFT),
        )

        # DType, space, desc opcode, feature macros, HW op / DMA submode enums.
        for name, py_name in hwd.HWD_DTYPES.items():
            self.assertEqual(abi.get(f"LITENPU_DTYPE_{name}"), int(py_name))
            self.assertEqual(gen.get(f"LP_HWD_DTYPE_{name}"), int(py_name))
        for name, py_val in hwd.HWD_SPACES.items():
            self.assertEqual(abi.get(f"LITENPU_SPACE_{name}"), int(py_val))
            self.assertEqual(gen.get(f"LP_HWD_SPACE_{name}"), int(py_val))
        self.assertEqual(abi.get("LITENPU_DESC_OP_TILE"), int(hwd.HWD_DESC_OPCODES["TILE"]))
        self.assertEqual(abi.get("LITENPU_DESC_OP_SET_BASE"), int(hwd.HWD_DESC_OPCODES["OP_SET_BASE"]))
        self.assertEqual(abi.get("LITENPU_DESC_OP_NOP_FENCE"), int(hwd.HWD_DESC_OPCODES["OP_NOP_FENCE"]))
        for name, py_val in hwd.HWD_DESC_OPCODES.items():
            self.assertEqual(gen.get(f"LP_HWD_DESC_OPCODE_{name}"), int(py_val))
        for name, py_val in hwd.HWD_OP_MODES.items():
            self.assertEqual(self.hal_consts.get(f"LITENPU_HW_OP_{name}"), int(py_val))
            self.assertEqual(gen.get(f"LP_HWD_OP_MODE_{name}"), int(py_val))
        for name, py_val in hwd.HWD_DMA_SUBMODES.items():
            self.assertEqual(self.hal_consts.get(f"LITENPU_DMA_OP_{name}"), int(py_val))
            self.assertEqual(gen.get(f"LP_HWD_DMA_SUBMODE_{name}"), int(py_val))

        self.assertEqual(abi.get("LITENPU_FEAT_CORE_BASE"), int(hwd.HWD_FEAT_CORE_BASE))
        for name in ("POINTWISE", "SPATIAL2D", "TRANSFORMER", "LOWBIT"):
            self.assertEqual(abi.get(f"LITENPU_FEAT_{name}"), int(hwd.HWD_FEATURES[name]))
            self.assertEqual(gen.get(f"LP_HWD_FEAT_{name}"), int(hwd.HWD_FEATURES[name]))
        for name in ("CNN", "SEQ_TF", "VIT", "FULL"):
            self.assertEqual(abi.get(f"LITENPU_FEAT_{name}"), int(contract_gen.FEATURE_PRESETS[name]))
        self.assertEqual(abi.get("LITENPU_FEAT_FULL"), int(hwd.HWD_FEATURE_FULL))
        self.assertEqual(int(HWFeature.FULL), int(hwd.HWD_FEATURE_FULL))

    def test_02_flags_quant_spatial_window_abi_constant_parity(self) -> None:
        abi = self.abi_consts
        hal = self.hal_consts
        gen = self.gen_consts
        flag_map = {
            "LITENPU_FLAG_ACCUM_INIT": "ACCUM_INIT",
            "LITENPU_FLAG_ACCUM_OUT": "ACCUM_OUT",
            "LITENPU_FLAG_PER_CHANNEL": "PER_CHANNEL",
            "LITENPU_FLAG_FUSED_LUT": "FUSED_LUT",
            "LITENPU_FLAG_ASYM_W_ZP": "ASYM_W_ZP",
            "LITENPU_FLAG_MODIFIER": "MODIFIER",
            "LITENPU_FLAG_SPATIAL_IM2COL": "SPATIAL_IM2COL",
        }
        for sw_name, bf in flag_map.items():
            exp = int(getattr(hwd, f"HWD_FLAGS_{bf}_MASK")) << int(
                getattr(hwd, f"HWD_FLAGS_{bf}_SHIFT")
            )
            with self.subTest(flag=sw_name):
                self.assertEqual(hal.get(sw_name), exp)
                self.assertEqual(
                    gen.get(f"LP_HWD_FLAGS_{bf}_MASK") << gen.get(f"LP_HWD_FLAGS_{bf}_SHIFT"),
                    exp,
                )
        quant_map = {
            "LITENPU_QUANT_REUSE_EPI": "REUSE_EPI",
            "LITENPU_QUANT_SP_CACHE_RESET": "SP_CACHE_RESET",
            "LITENPU_QUANT_TILE_BLOCKED_IN": "TILE_BLOCKED_IN",
            "LITENPU_QUANT_REUSE_LUT": "REUSE_LUT",
            "LITENPU_QUANT_WIN_SW_HI": "WIN_SW_HI",
            "LITENPU_QUANT_WIN_SH_HI": "WIN_SH_HI",
            "LITENPU_QUANT_WIN_KW_HI": "WIN_KW_HI",
            "LITENPU_QUANT_WIN_KH_HI": "WIN_KH_HI",
        }
        for sw_name, bf in quant_map.items():
            exp = int(getattr(hwd, f"HWD_QUANT_CFG_{bf}_MASK")) << int(
                getattr(hwd, f"HWD_QUANT_CFG_{bf}_SHIFT")
            )
            with self.subTest(quant=sw_name):
                self.assertEqual(hal.get(sw_name), exp)
                self.assertEqual(
                    gen.get(f"LP_HWD_QUANT_CFG_{bf}_MASK") << gen.get(f"LP_HWD_QUANT_CFG_{bf}_SHIFT"),
                    exp,
                )

        # Spatial / window generated bitfields match Python contract tables.
        for field, names in (
            ("SPATIAL_CFG", ("LO16", "HI16", "IN_W_OR_ROWS", "IN_H_OR_CVALID")),
            ("WINDOW_CFG", ("AUX", "DW", "DH", "SW_LO", "SH_LO", "KW_LO", "KH_LO", "GRP_KT_SH")),
            ("TILE_COORD", ("LO16", "HI16", "REQ_N", "MAX_C_VALID", "OUT_W", "VOCAB_ROWS")),
        ):
            for name in names:
                py_shift = int(getattr(hwd, f"HWD_{field}_{name}_SHIFT"))
                py_mask = int(getattr(hwd, f"HWD_{field}_{name}_MASK"))
                self.assertEqual(gen.get(f"LP_HWD_{field}_{name}_SHIFT"), py_shift)
                self.assertEqual(gen.get(f"LP_HWD_{field}_{name}_MASK"), py_mask)
        # Spatial aux / norm aux mirrors match compiler public constants.
        self.assertEqual(hal.get("LITENPU_SPATIAL_AUX_GLOBAL_POOL"), int(common.SPATIAL_AUX_GLOBAL_POOL))
        self.assertEqual(hal.get("LITENPU_SPATIAL_AUX_EXCLUDE_PAD"), int(common.SPATIAL_AUX_EXCLUDE_PAD))
        self.assertEqual(hal.get("LITENPU_SPATIAL_AUX_POOL_BYPASS"), int(common.SPATIAL_AUX_POOL_BYPASS))
        self.assertEqual(hal.get("LITENPU_SPATIAL_AUX_CACHE_RESET"), int(common.SPATIAL_AUX_CACHE_RESET))
        self.assertEqual(hal.get("LITENPU_NORM_AUX_CAUSAL_ROW_INC"), int(common.NORM_AUX_CAUSAL_ROW_INC))
        self.assertEqual(hal.get("LITENPU_LOWBIT_GROUP_ENTRY_BYTES"), int(hwd.HWD_LOWBIT_GROUP_ENTRY_BYTES))
        self.assertEqual(hal.get("LITENPU_LOWBIT_GROUP_MAX_MULT"), int(hwd.HWD_LOWBIT_GROUP_MAX_MULT))
        self.assertEqual(
            gen.get("LP_HWD_WINDOW_CFG_GRP_KT_SH_SHIFT"),
            int(common.LOWBIT_WIN_GRP_KT_SHIFT_OFF),
        )
        self.assertEqual(
            gen.get("LP_HWD_WINDOW_CFG_GRP_KT_SH_MASK"),
            int(common.LOWBIT_WIN_GRP_KT_SHIFT_MASK),
        )

        # ABI/plan constants shared with generated contract/capability artifacts.
        self.assertEqual(abi.get("LITENPU_PKG_MAGIC"), int(contract_gen.PKG_MAGIC))
        self.assertEqual(abi.get("LITENPU_HW_ABI_VERSION"), int(contract_gen.HW_ABI_VERSION))
        self.assertEqual(abi.get("LITENPU_PKG_ABI_VERSION"), int(contract_gen.PKG_ABI_VERSION))
        self.assertEqual(abi.get("LITENPU_ALIGN_BYTES"), int(contract_gen.GEOMETRY_DEFAULT_ALIGN_BYTES))
        self.assertEqual(abi.get("LITENPU_PHYS_ADDR_BITS"), int(contract_gen.GEOMETRY_DEFAULT_PHYS_ADDR_BITS))
        self.assertEqual(abi.get("LITENPU_DMA_TIMEOUT_DEFAULT"), int(contract_gen.GEOMETRY_DEFAULT_DMA_TIMEOUT))
        self.assertEqual(abi.get("LITENPU_PAD64_MIN_STRIDE"), int(contract_gen.GEOMETRY_DEFAULT_PAD64_MIN_STRIDE))
        self.assertEqual(abi.get("LITENPU_PAD64_CONFLICT_MOD"), int(contract_gen.GEOMETRY_DEFAULT_PAD64_CONFLICT_MOD))
        self.assertEqual(abi.get("LITENPU_PAD64_EXTRA_BYTES"), int(contract_gen.GEOMETRY_DEFAULT_PAD64_EXTRA_BYTES))

    def test_03_packer_and_descriptor_init_equality_c_and_python(self) -> None:
        self.assertEqual(self.probe_fields.get("result"), "PASS", self.probe_text)
        # Python hwd packer samples vs C probe's software packer hash.
        sample_hash = 0x811C9DC5
        golden = 0x0000000212345678
        for i in range(64):
            opcode = i & 0xF
            op_space = (i >> 4) & 0x7
            irq = (i >> 3) & 1
            spaces = [
                (i * 3) & 7, (i * 5 + 1) & 7, (i * 7 + 2) & 7,
                (i * 11 + 3) & 7, (i * 13 + 4) & 7, (i * 17 + 5) & 7,
            ]
            word = int(hwd.pack_addr_space_cfg(
                spaces[0], spaces[1], spaces[2], spaces[3], spaces[4], spaces[5],
                irq, op_space, opcode,
            ))
            sample_hash = ((sample_hash ^ word) * 16777619) & 0xFFFFFFFF
        self.assertEqual(int(self.probe_fields["pack_hash"], 16), sample_hash)

        # C software descriptor init bytes match Python hwd words/packing.
        set_base_hex = self.probe_fields["set_base_sample"]
        expected_set_base = hwd.pack_hwd_bytes(
            hwd.make_set_base_words(int(hwd.HWD_SPACE_WEIGHTS), golden, 1)
        )
        self.assertEqual(set_base_hex, expected_set_base.hex())
        nop_hex = self.probe_fields["nop_fence_sample"]
        expected_nop = hwd.pack_hwd_bytes(hwd.make_nop_fence_words(0))
        self.assertEqual(nop_hex, expected_nop.hex())
        # Also compare with struct bytes emitted by Python common helper (if same layout).
        self.assertEqual(len(bytes.fromhex(set_base_hex)), int(hwd.HWD_BYTES))
        self.assertEqual(len(bytes.fromhex(nop_hex)), int(hwd.HWD_BYTES))

    def test_04_bootrom_csr_offsets_match_hw_regs_and_generated_contract(self) -> None:
        main_text = _MAIN_C.read_text(encoding="utf-8")
        hw_text = _HW_REGS_H.read_text(encoding="utf-8")
        errors = _bootrom_csr_offset_errors(main_text, hw_text)
        self.assertEqual(errors, [], "\n".join(errors))
        self.assertEqual(len(_BOOTROM_REG_MAP), 24)
        self.assertEqual(
            sorted(exp for _, exp in _BOOTROM_REG_MAP.values()),
            [0x00, 0x04, 0x08, 0x0C, 0x10, 0x38, 0x3C, 0x40, 0x60,
             0xA0, 0xA4, 0xA8, 0xAC, 0xB0, 0xB4, 0xB8, 0xBC,
             0xC0, 0xC4, 0xC8, 0xCC, 0xD0, 0xD4, 0xD8],
        )
        # Strict C probe includes hw_regs + generated headers and checks all bootrom offsets.
        self.assertEqual(self.probe_fields.get("result"), "PASS", self.probe_text)
        self.assertEqual(int(self.probe_fields["c_probe_failures"]), 0)
        # hw_regs consumes the generated descriptor/plan/capability contracts.
        for hdr in (
            "litenpu_hw_desc_contract_gen.h",
            "litenpu_plan_contract_gen.h",
            "litenpu_capability_gen.h",
        ):
            self.assertIn(f'#include "{hdr}"', hw_text)
            self.assertTrue((_REPO_ROOT / "driver" / "include" / "internal" / hdr).is_file())

    def test_05_bootrom_hal_requant_source_and_behavior_boundaries(self) -> None:
        main_text = _MAIN_C.read_text(encoding="utf-8")
        source_errors = _bootrom_requant_source_errors(main_text)
        self.assertEqual(source_errors, [], "\n".join(source_errors))
        rc, output = _run_requant_probe(main_text)
        self.assertEqual(rc, 0, output)
        req_vals: dict[int, int] = {}
        gemm_vals: dict[int, int] = {}
        for line in output.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] == "REQ":
                req_vals[int(parts[1])] = int(parts[2])
            elif len(parts) == 3 and parts[0] == "GEMM":
                gemm_vals[int(parts[1])] = int(parts[2])
        self.assertEqual(len(req_vals), len(_REQUANT_VECTORS))
        for idx, vec in enumerate(_REQUANT_VECTORS):
            expected = _hal_requant_expected(*vec)
            self.assertEqual(req_vals[idx], expected, f"requant vector {idx} {vec}")
            if vec[3] <= 62:
                # Original bootrom local formula equivalence for all valid rshift <= 62.
                self.assertEqual(
                    _legacy_bootrom_requant_expected(*vec),
                    expected,
                    f"legacy formula equivalence vector {idx} {vec}",
                )
        # Self-check non-vacuous boundary expectations (rshift 63/255 => prod=0, sh=0, out_zp).
        self.assertEqual(_hal_requant_expected(123, -45, 99, 63, -5, -128, 127), -5)
        self.assertEqual(_hal_requant_expected(123, -45, 99, 255, 42, -128, 127), 42)
        self.assertEqual(_hal_requant_expected(123, -45, 99, 63, 127, 10, 20), 20)
        self.assertEqual(_hal_requant_expected(123, -45, 99, 255, -128, 100, 127), 100)
        self.assertEqual(req_vals[21], -5)
        self.assertEqual(req_vals[22], 17)
        self.assertEqual(req_vals[23], 20)
        self.assertEqual(req_vals[24], -20)
        self.assertEqual(req_vals[25], 42)
        self.assertEqual(req_vals[26], -42)
        self.assertEqual(req_vals[27], -100)
        self.assertEqual(req_vals[28], 100)
        self.assertEqual(_hal_requant_expected(5, -2, 7, 0, 0, -128, 127), 21)
        self.assertEqual(_hal_requant_expected(-3, 0, 1, 1, 0, -128, 127), -1)
        self.assertEqual(_hal_requant_expected(-7, 0, 3, 2, 0, -128, 127), -5)
        self.assertEqual(_hal_requant_expected(0x7FFFFFFF, 0x7FFFFFFF, 0x40000000, 62, 0, -128, 127), 1)
        self.assertEqual(_hal_requant_expected(-0x80000000, -0x80000000, 0x40000000, 62, 0, -128, 127), -1)

        # Extract exact `ref_gemm_tile` from main.c and compare behavior to independent model.
        x = [3, -4, -7, 5, 2, -1]
        w = [1, 2, -3, 4, 5, -6, 7, -8, 9]
        epi = [(5, 0x40000000, 34), (-17, 99, 1), (4, 0x7FFFFFFF, 63)]
        tm, tn, tk = 2, 3, 2
        self.assertEqual(len(gemm_vals), tm * tn)
        for m in range(tm):
            for n in range(tn):
                acc = sum(x[m * tk + k] * w[n * tk + k] for k in range(tk))
                eff, mult, rsh = epi[n]
                expected = _hal_requant_expected(acc, eff, mult, rsh, -7, -100, 100)
                self.assertEqual(gemm_vals[m * tn + n], expected, f"gemm [{m},{n}]")

    def test_06_boot_magic_bar_csr_map_parity(self) -> None:
        main_text = _MAIN_C.read_text(encoding="utf-8")
        npu_text = _NPU_PCI_C.read_text(encoding="utf-8")
        targets = {
            name: path.read_text(encoding="utf-8") for name, path in _PCIE_TARGETS.items()
        }
        csr_map = litenpu_pcie_csr_map()
        errors = _boot_magic_bar_errors(
            main_text,
            npu_text,
            targets,
            csr_map,
            LITENPU_PCIE_CSR_PAGE_BYTES,
            readme_text=_README_MD.read_text(encoding="utf-8"),
            targets_readme_text=_TARGETS_README_MD.read_text(encoding="utf-8"),
            doc_api_text=_DOC_API_FPGA_MD.read_text(encoding="utf-8"),
        )
        self.assertEqual(errors, [], "\n".join(errors))
        # Independent ASCII magic sanity.
        self.assertEqual(_BOOT_MAGIC_EXPECTED["BOOTING"], 0x4C4E4230)
        self.assertEqual(_BOOT_MAGIC_EXPECTED["READY"], 0x4C4E5052)
        self.assertEqual(_BOOT_MAGIC_EXPECTED["DDR_ERR"], 0x4C4E4544)
        self.assertEqual(_BOOT_MAGIC_EXPECTED["ST_ERR"], 0x4C4E4553)
        # Kernel map is a 64 KiB window inside the targets' 1 MiB BAR0.
        self.assertEqual(csr_map["litenpu"] * LITENPU_PCIE_CSR_PAGE_BYTES, 0x2000)
        self.assertEqual(csr_map["pcie_dma0"] * LITENPU_PCIE_CSR_PAGE_BYTES, 0x2800)
        self.assertEqual(csr_map["vram_dma"] * LITENPU_PCIE_CSR_PAGE_BYTES, 0x5800)

    def test_07_negative_fixture_mutations_detected(self) -> None:
        main_text = _MAIN_C.read_text(encoding="utf-8")
        hw_text = _HW_REGS_H.read_text(encoding="utf-8")
        npu_text = _NPU_PCI_C.read_text(encoding="utf-8")
        targets = {
            name: path.read_text(encoding="utf-8") for name, path in _PCIE_TARGETS.items()
        }
        abi_text = _ABI_H.read_text(encoding="utf-8")
        hal_text = _HAL_H.read_text(encoding="utf-8")
        cap_text = _CAP_GEN_H.read_text(encoding="utf-8")
        gen_text = _GEN_H.read_text(encoding="utf-8")

        # Bootrom CSR offset drift must fail.
        mut_main = re.sub(
            r"(#define\s+REG_CAPS0_OFF\s+)0x00u", r"\g<1>0x04u", main_text, count=1
        )
        self.assertNotEqual(mut_main, main_text)
        self.assertNotEqual(_bootrom_csr_offset_errors(mut_main, hw_text), [])
        # hw_regs offset drift must fail even if main.c is unchanged.
        mut_hw = re.sub(
            r"(#define\s+LITENPU_REG_IRQ_STATUS\s+)0xA4u", r"\g<1>0xA0u", hw_text, count=1
        )
        self.assertNotEqual(mut_hw, hw_text)
        self.assertNotEqual(_bootrom_csr_offset_errors(main_text, mut_hw), [])

        # Boot magic / BAR0 mutation detection.
        csr_map = litenpu_pcie_csr_map()
        docs = {
            "readme_text": _README_MD.read_text(encoding="utf-8"),
            "targets_readme_text": _TARGETS_README_MD.read_text(encoding="utf-8"),
            "doc_api_text": _DOC_API_FPGA_MD.read_text(encoding="utf-8"),
        }
        self.assertEqual(
            _boot_magic_bar_errors(
                main_text, npu_text, targets, csr_map,
                LITENPU_PCIE_CSR_PAGE_BYTES, **docs,
            ),
            [],
        )
        mut_magic = main_text.replace("0x4C4E5052u", "0x4C4E5053u", 1)
        self.assertNotEqual(mut_magic, main_text)
        self.assertNotEqual(
            _boot_magic_bar_errors(
                mut_magic, npu_text, targets, csr_map,
                LITENPU_PCIE_CSR_PAGE_BYTES, **docs,
            ),
            [],
        )
        mut_kernel_magic = npu_text.replace("0x4C4E4544u", "0x4C4E4545u", 1)
        self.assertNotEqual(mut_kernel_magic, npu_text)
        self.assertNotEqual(
            _boot_magic_bar_errors(
                main_text, mut_kernel_magic, targets, csr_map,
                LITENPU_PCIE_CSR_PAGE_BYTES, **docs,
            ),
            [],
        )
        mut_map_size = npu_text.replace("0x10000UL", "0x20000UL", 1)
        self.assertNotEqual(mut_map_size, npu_text)
        self.assertNotEqual(
            _boot_magic_bar_errors(
                main_text, mut_map_size, targets, csr_map,
                LITENPU_PCIE_CSR_PAGE_BYTES, **docs,
            ),
            [],
        )
        mut_targets = dict(targets)
        first = next(iter(mut_targets))
        mut_targets[first] = mut_targets[first].replace("0x10_0000", "0x20_0000", 1)
        self.assertNotEqual(mut_targets[first], targets[first])
        self.assertNotEqual(
            _boot_magic_bar_errors(
                main_text, npu_text, mut_targets, csr_map,
                LITENPU_PCIE_CSR_PAGE_BYTES, **docs,
            ),
            [],
        )

        # Local requant copy / call drift must fail source scan.
        self.assertEqual(_bootrom_requant_source_errors(main_text), [])
        mut_call = main_text.replace("litenpu_requantize_scalar(", "ref_requant_elem(", 1)
        self.assertNotEqual(mut_call, main_text)
        self.assertNotEqual(_bootrom_requant_source_errors(mut_call), [])
        mut_math = main_text.replace(
            "int32_t acc = 0;", "int32_t acc = 0; int64_t prod = 0;", 1
        )
        self.assertNotEqual(mut_math, main_text)
        self.assertNotEqual(_bootrom_requant_source_errors(mut_math), [])

        # Feature/topology macro drift in ABI and capability generated header must fail.
        self.assertEqual(
            _feature_topology_decode_errors(
                abi_text, hal_text, cap_text, gen_text, hw_text,
                HWFeature, common, hwd,
            ),
            [],
        )
        mut_abi_feat = re.sub(
            r"(#define\s+LITENPU_FEAT_CNN\s+)\([^\n]+\)",
            r"\g<1>(LITENPU_FEAT_POINTWISE | LITENPU_FEAT_TRANSFORMER)",
            abi_text,
            count=1,
        )
        self.assertNotEqual(mut_abi_feat, abi_text)
        self.assertNotEqual(
            _feature_topology_decode_errors(
                mut_abi_feat, hal_text, cap_text, gen_text, hw_text,
                HWFeature, common, hwd,
            ),
            [],
        )
        mut_abi_topo = re.sub(
            r"(#define\s+LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT\s+)1u",
            r"\g<1>2u",
            abi_text,
            count=1,
        )
        self.assertNotEqual(mut_abi_topo, abi_text)
        self.assertNotEqual(
            _feature_topology_decode_errors(
                mut_abi_topo, hal_text, cap_text, gen_text, hw_text,
                HWFeature, common, hwd,
            ),
            [],
        )
        mut_cap = re.sub(
            r"(#define\s+LITENPU_FEAT_LOWBIT\s+)\(1u\s*<<\s*3\)",
            r"\g<1>(1u << 4)",
            cap_text,
            count=1,
        )
        self.assertNotEqual(mut_cap, cap_text)
        self.assertNotEqual(
            _feature_topology_decode_errors(
                abi_text, hal_text, mut_cap, gen_text, hw_text,
                HWFeature, common, hwd,
            ),
            [],
        )

    def test_08_topology_feature_decode_parity(self) -> None:
        abi_text = _ABI_H.read_text(encoding="utf-8")
        hal_text = _HAL_H.read_text(encoding="utf-8")
        cap_text = _CAP_GEN_H.read_text(encoding="utf-8")
        gen_text = _GEN_H.read_text(encoding="utf-8")
        hw_text = _HW_REGS_H.read_text(encoding="utf-8")
        errors = _feature_topology_decode_errors(
            abi_text, hal_text, cap_text, gen_text, hw_text,
            HWFeature, common, hwd,
        )
        self.assertEqual(errors, [], "\n".join(errors))
        self.assertEqual(self.probe_fields.get("result"), "PASS", self.probe_text)
        # Python/common sample topology word matches C probe decode sample.
        topo_word = int(common.pack_topology_info(
            mem_is_device_local=True,
            phys_addr_bits=48,
            cmdq_fifo_depth=32,
            max_ring_order=16,
            onchip_kb=64,
        ))
        self.assertEqual(topo_word, 0x08102061)
        for name, expected in _FEATURE_PRESETS_EXPECTED.items():
            self.assertEqual(int(getattr(HWFeature, name)), expected)
            self.assertEqual(HWFeature.parse(name), HWFeature(expected))
            self.assertEqual(HWFeature.format_expr(expected), name)

    def test_09_generic_mem_ready_source_guard_and_negative_mutations(self) -> None:
        main_text = _MAIN_C.read_text(encoding="utf-8")
        errors = _bootrom_mem_ready_source_errors(main_text)
        self.assertEqual(errors, [], "\n".join(errors))

        # Mutation: unconditional liblitedram include must fail.
        mut_uncond = main_text.replace(
            "#ifdef CSR_SDRAM_BASE\n#include <liblitedram/sdram.h>\n#endif",
            "#include <liblitedram/sdram.h>",
            1,
        )
        self.assertNotEqual(mut_uncond, main_text)
        self.assertNotEqual(_bootrom_mem_ready_source_errors(mut_uncond), [])

        # Mutation: adding a new REG_*_OFF macro must fail.
        mut_off = main_text.replace(
            "#define POLL_LIMIT_CYCLES      20000000UL",
            "#define POLL_LIMIT_CYCLES      20000000UL\n"
            "#define REG_MEM_STATUS_OFF 0xB800u",
            1,
        )
        self.assertNotEqual(mut_off, main_text)
        self.assertNotEqual(
            _bootrom_csr_offset_errors(
                mut_off, _HW_REGS_H.read_text(encoding="utf-8")
            ),
            [],
        )
        self.assertNotEqual(_bootrom_mem_ready_source_errors(mut_off), [])

        # Mutation: non-allowed mem_status accessor / CSR macro must fail.
        mut_acc = main_text.replace(
            "mem_status_ready_read()", "mem_status_status_read()", 1
        )
        self.assertNotEqual(mut_acc, main_text)
        self.assertNotEqual(_bootrom_mem_ready_source_errors(mut_acc), [])
        mut_macro = main_text.replace("CSR_MEM_STATUS_BASE", "CSR_MEMSTAT_BASE")
        self.assertNotEqual(mut_macro, main_text)
        self.assertNotEqual(_bootrom_mem_ready_source_errors(mut_macro), [])

        # Mutation: timeout/failure must map to DDR_ERR, not ST_ERR.
        mut_magic = main_text.replace(
            "return (!sdr_ok) ? PCIE_BOOT_MAGIC_DDR_ERR : PCIE_BOOT_MAGIC_ST_ERR;",
            "return PCIE_BOOT_MAGIC_ST_ERR;",
            1,
        )
        self.assertNotEqual(mut_magic, main_text)
        self.assertNotEqual(_bootrom_mem_ready_source_errors(mut_magic), [])

        # Mutation: removing the sdr_ok gate around the self-test must fail.
        mut_gate = main_text.replace(
            "    if (sdr_ok) {\n        st_rc = verify_csrs_and_run_selftest();\n    }",
            "    if (1) {\n        st_rc = verify_csrs_and_run_selftest();\n    }",
            1,
        )
        self.assertNotEqual(mut_gate, main_text)
        self.assertNotEqual(_bootrom_mem_ready_source_errors(mut_gate), [])

    def test_10_generic_mem_ready_probe_and_host_syntax_compile(self) -> None:
        main_text = _MAIN_C.read_text(encoding="utf-8")
        rc, output = _run_mem_ready_probe(main_text)
        self.assertEqual(rc, 0, output)
        self.assertIn("mem_ready_probe=PASS", output)
        syntax_errors = _bootrom_host_syntax_errors(main_text)
        self.assertEqual(syntax_errors, [], "\n".join(syntax_errors))


if __name__ == "__main__":
    unittest.main()
