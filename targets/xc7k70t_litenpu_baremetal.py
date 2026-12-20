#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU Bare-Metal FPGA SoC Target for HyVision System HVS PCIe-OPT01 REV.F (XC7K70T-FBG676-1).
#
# Pairs a 100 MHz VexRiscv + 32-bit DDR2-800 (128-bit LiteDRAMNativePort) SoC with the
# parameterizable LiteNPU Output-Stationary Tile Engine, Strided Burst TensorDMA, On-Chip
# Synchronous Block-RAM Scratchpad, and optional asynchronous high-frequency `cd_npu` (Unit U7).
#

import importlib.util
import math
import os
import re
import sys
from collections import deque

_LITENPU_ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_LITEX_TEST_DIR = os.path.abspath(os.path.join(_LITENPU_ROOT, ".."))
if _LITEX_TEST_DIR not in sys.path:
    sys.path.insert(0, _LITEX_TEST_DIR)
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", os.path.join(_LITENPU_ROOT, "__init__.py"), submodule_search_locations=[_LITENPU_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from migen import *

from litex.gen import *

from litex.build.generic_platform import Pins, IOStandard, Subsignal, Misc

from litex_boards.platforms import hyvision_pcie_opt01_revf

from litex.soc.integration.soc import *
from litex.soc.integration.builder import *

from litex.soc.cores.clock import *
from litex.soc.cores.dna import S7DNA
from litex.soc.cores.gpio import GPIOIn
from litex.soc.cores.led import LedChaser
from litex.soc.cores.xadc import S7SystemMonitor

from litedram.common import PHYPadsReducer
from litedram.core.controller import ControllerSettings
from litedram.modules import K4T1G164QGBCE7
from litedram.phy import s7ddrphy

from litenpu.soc import add_litenpu, add_litenpu_jtag_cable, add_litenpu_sysmon_constants

# Constants ----------------------------------------------------------------------------------------

# `openFPGALoader` cable of the external Digilent-compatible JTAG probe (exported as `LITENPU_JTAG_CABLE`).
_JTAG_CABLE = "digilent_hs2"

# Phase 1 CDC XDC Helpers --------------------------------------------------------------------------

def _period_floor_ps(freq_hz):
    if freq_hz is None or float(freq_hz) <= 0.0:
        raise ValueError("LiteNPU CDC constraints require positive clock frequencies.")
    return int(math.floor(1e9 / float(freq_hz) * 1000.0))

def _format_period_ps(period_ps):
    return f"{period_ps // 1000}.{period_ps % 1000:03d}"

def _cell_query(names):
    terms = " || ".join(f"NAME =~ *{name}_reg*" for name in names)
    return f"[get_cells -hierarchical -filter {{IS_SEQUENTIAL == 1 && ({terms} )}}]"

_VERILOG_KEYWORDS = frozenset({
    "always", "assign", "begin", "case", "casex", "casez", "default", "else", "end",
    "for", "if", "negedge", "posedge", "reg", "while", "wire",
})

def _verilog_ids(expr):
    expr = re.sub(r"\d+'[bdhoBDHO][0-9a-fA-FxXzZ_]+", " ", expr)
    expr = re.sub(r'"[^"]*"', " ", expr)
    return [
        m.group(1) for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_$]*)\b", expr)
        if m.group(1) not in _VERILOG_KEYWORDS
    ]

def _build_verilog_signal_graph(text):
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines = text.splitlines()
    fanout = {}
    seq_clock = {}

    def add_edges(rhs_ids, dst):
        for src in rhs_ids:
            if src != dst:
                fanout.setdefault(src, set()).add(dst)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("assign "):
            body = stripped[7:].rstrip(";")
            lhs, sep, rhs = body.partition("=")
            if sep:
                for dst in _verilog_ids(lhs):
                    add_edges(_verilog_ids(rhs), dst)
            i += 1
            continue
        mseq = re.match(
            r"^\s*always\s*@\s*\(\s*(?:posedge|negedge)\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\)\s*begin\s*$",
            line,
        )
        mcomb = re.match(r"^\s*always\s*@\s*\(\s*\*\s*\)\s*begin\s*$", line)
        if mseq is None and mcomb is None:
            i += 1
            continue
        depth = 1
        j = i + 1
        while j < n and depth > 0:
            depth += len(re.findall(r"\bbegin\b", lines[j]))
            depth -= len(re.findall(r"\bend\b", lines[j]))
            j += 1
        body = "\n".join(lines[i + 1:j])
        for stmt in body.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            if mseq is not None:
                targets = list(re.finditer(
                    r"([A-Za-z_][A-Za-z0-9_$]*)\s*(?:\[[^\]]*\])?\s*<=",
                    stmt,
                ))
                if not targets:
                    continue
                target = targets[-1]
                lhs_name = target.group(1)
                if lhs_name in _VERILOG_KEYWORDS:
                    continue
                seq_clock.setdefault(lhs_name, mseq.group(1))
                add_edges(_verilog_ids(stmt[target.end():]), lhs_name)
            else:
                ops = list(re.finditer(r"(?<![=!<>])=(?!=)", stmt))
                if not ops:
                    continue
                op = ops[-1]
                lm = re.search(
                    r"([A-Za-z_][A-Za-z0-9_$]*)\s*(?:\[[^\]]*\])?\s*$",
                    stmt[:op.start()],
                )
                if lm is None:
                    continue
                lhs_name = lm.group(1)
                if lhs_name in _VERILOG_KEYWORDS:
                    continue
                add_edges(_verilog_ids(stmt[op.end():]), lhs_name)
        i = j
    return fanout, seq_clock

def _cdc_clock_domain(clock_name):
    if clock_name.startswith("sys"):
        return "sys"
    if "npu" in clock_name:
        return "npu"
    return None

def _trace_verilog_consumers(fanout, seq_clock, start, dest_domain, v_file):
    queue = deque([start])
    seen = {start}
    endpoints = set()
    while queue:
        node = queue.popleft()
        if node in seq_clock and node != start:
            clk_name = seq_clock[node]
            if _cdc_clock_domain(clk_name) != dest_domain:
                raise RuntimeError(
                    f"LiteNPU CDC: async-FIFO consumer {node} of {start} is clocked by "
                    f"{clk_name}, expected {dest_domain} domain in {v_file}"
                )
            endpoints.add(node)
            continue
        for nxt in fanout.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return sorted(endpoints)

def _parse_async_fifo_memories(text, v_file, core_count):
    lines = text.splitlines()
    header_re = re.compile(
        r"^// Memory ([A-Za-z_][A-Za-z0-9_$]*): (\d+)-words x (\d+)-bit\s*$"
    )
    headers = [idx for idx, line in enumerate(lines) if header_re.match(line)]
    memories = []
    for pos, idx in enumerate(headers):
        hm = header_re.match(lines[idx])
        name = hm.group(1)
        depth = int(hm.group(2))
        width = int(hm.group(3))
        end = headers[pos + 1] if pos + 1 < len(headers) else len(lines)
        block_end = None
        for j in range(idx + 1, min(end, idx + 80)):
            if lines[j].strip().startswith("assign ") and f"= {name}_dat1;" in lines[j]:
                block_end = j + 1
                break
        if block_end is None:
            continue
        block = lines[idx + 1:block_end]
        write_clk = dat0_clk = dat1_clk = None
        cur_clk = None
        for line in block:
            ma = re.match(
                r"^\s*always\s*@\s*\(\s*posedge\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\)",
                line,
            )
            if ma is not None:
                cur_clk = ma.group(1)
                continue
            if cur_clk is None:
                continue
            if re.match(rf"^\s*{re.escape(name)}\s*\[[^\]]*\]\s*<=", line):
                write_clk = write_clk or cur_clk
            elif re.match(rf"^\s*{re.escape(name)}_dat0\s*<=", line):
                dat0_clk = dat0_clk or cur_clk
            elif re.match(rf"^\s*{re.escape(name)}_dat1\s*<=", line):
                dat1_clk = dat1_clk or cur_clk
        if write_clk is None or dat1_clk is None or write_clk == dat1_clk:
            continue
        wr_dom = _cdc_clock_domain(write_clk)
        rd_dom = _cdc_clock_domain(dat1_clk)
        if wr_dom is None and rd_dom is None:
            continue
        if wr_dom is None or rd_dom is None:
            raise RuntimeError(
                f"LiteNPU CDC: memory {name} crosses unexpected clocks "
                f"{write_clk} -> {dat1_clk} in {v_file}"
            )
        if wr_dom == rd_dom:
            continue
        btxt = "\n".join(block)
        if "_cdc_cdc_wrport_" not in btxt or "_cdc_cdc_rdport_" not in btxt:
            raise RuntimeError(
                f"LiteNPU CDC: unhandled dual-clock sys<->npu memory {name} in {v_file}"
            )
        mdecl = re.search(
            rf"^\s*reg\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*{re.escape(name)}\s*"
            rf"\[\s*0\s*:\s*(\d+)\s*\]\s*;",
            btxt,
            re.M,
        )
        if mdecl is None:
            raise RuntimeError(f"LiteNPU CDC: cannot parse declaration for memory {name} in {v_file}")
        if abs(int(mdecl.group(1)) - int(mdecl.group(2))) + 1 != width or int(mdecl.group(3)) + 1 != depth:
            raise RuntimeError(f"LiteNPU CDC: memory {name} declaration/header mismatch in {v_file}")
        for suffix in ("_dat0", "_dat1"):
            md = re.search(
                rf"^\s*reg\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*{re.escape(name)}{suffix}\s*;",
                btxt,
                re.M,
            )
            if md is None or abs(int(md.group(1)) - int(md.group(2))) + 1 != width:
                raise RuntimeError(
                    f"LiteNPU CDC: memory {name}{suffix} declaration mismatch in {v_file}"
                )
        if dat0_clk != write_clk:
            raise RuntimeError(
                f"LiteNPU CDC: memory {name} write/dat0 clock mismatch in {v_file}"
            )
        mwr = re.search(
            rf"^\s*assign\s+([A-Za-z_][A-Za-z0-9_$]*)_cdc_cdc_wrport_dat_r\d*\s*=\s*"
            rf"{re.escape(name)}_dat0\s*;",
            btxt,
            re.M,
        )
        mrd = re.search(
            rf"^\s*assign\s+([A-Za-z_][A-Za-z0-9_$]*)_cdc_cdc_rdport_dat_r\d*\s*=\s*"
            rf"{re.escape(name)}_dat1\s*;",
            btxt,
            re.M,
        )
        if mwr is None or mrd is None or mwr.group(1) != mrd.group(1):
            raise RuntimeError(
                f"LiteNPU CDC: cannot resolve async-FIFO port names for memory {name} in {v_file}"
            )
        base = mwr.group(1)
        if base.endswith("_cmd"):
            role = "cmd"
        elif base.endswith("_rdata"):
            role = "rdata"
        elif base.endswith("_wdata"):
            role = "wdata"
        else:
            raise RuntimeError(
                f"LiteNPU CDC: unexpected async-FIFO port {base} for memory {name} in {v_file}"
            )
        expected_dirs = ("sys", "npu") if role == "rdata" else ("npu", "sys")
        if (wr_dom, rd_dom) != expected_dirs:
            raise RuntimeError(
                f"LiteNPU CDC: unexpected async-FIFO direction {wr_dom}->{rd_dom} "
                f"for {role} memory {name} in {v_file}"
            )
        memories.append({
            "name": name,
            "role": role,
            "write_domain": wr_dom,
            "read_domain": rd_dom,
            "dat1": f"{name}_dat1",
            "width": width,
            "depth": depth,
        })
    expected_count = 4 * core_count
    if len(memories) != expected_count:
        raise RuntimeError(
            f"LiteNPU CDC: expected {expected_count} dual-clock async-FIFO memories, "
            f"found {len(memories)} in {v_file}"
        )
    role_counts = {
        role: sum(1 for m in memories if m["role"] == role)
        for role in ("cmd", "rdata", "wdata")
    }
    expected_roles = {"cmd": 2 * core_count, "rdata": core_count, "wdata": core_count}
    if role_counts != expected_roles:
        raise RuntimeError(
            f"LiteNPU CDC: incomplete async-FIFO role set {role_counts}, "
            f"expected {expected_roles} in {v_file}"
        )
    return memories

def _parse_generated_cdc_cells(v_file):
    with open(v_file, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    widths = {}
    for m in re.finditer(
        r"(?m)^\s*reg\s*(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s+)?([A-Za-z_][A-Za-z0-9_$]*)\s*(?:=|;)",
        text,
    ):
        hi = int(m.group(1)) if m.group(1) is not None else 0
        lo = int(m.group(2)) if m.group(2) is not None else 0
        widths[m.group(3)] = abs(hi - lo) + 1
    if not widths:
        raise RuntimeError(f"LiteNPU CDC: failed to parse register declarations from {v_file}")

    reg_clock = {}
    current_clock = None
    for line in text.splitlines():
        mclk = re.match(r"^\s*always\s*@\s*\(\s*posedge\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\)", line)
        if mclk is not None:
            current_clock = mclk.group(1)
            continue
        if current_clock is None:
            continue
        mass = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_$]*)\s*<=", line)
        if mass is not None:
            reg_clock.setdefault(mass.group(1), current_clock)

    def clock_domain(clock_name):
        if clock_name.startswith("sys"):
            return "sys"
        if "npu" in clock_name:
            return "npu"
        raise RuntimeError(f"LiteNPU CDC: unexpected clock {clock_name} in {v_file}")

    gray_pairs = []
    seen_gray = set()
    for m in re.finditer(
        r"(?m)^\s*([A-Za-z_][A-Za-z0-9_$]*)\s*<=\s*([A-Za-z_][A-Za-z0-9_$]*)\s*;",
        text,
    ):
        dst, src = m.group(1), m.group(2)
        if not re.search(r"xilinxmultiregimpl\d+_regs0$", dst):
            continue
        if not re.search(r"graycounter\d+_q$", src):
            continue
        if dst not in widths or src not in widths:
            raise RuntimeError(f"LiteNPU CDC: undeclared Gray synchronizer pair {src} -> {dst} in {v_file}")
        if widths[dst] != widths[src]:
            raise RuntimeError(
                f"LiteNPU CDC: Gray synchronizer width mismatch {src}[{widths[src]}] -> {dst}[{widths[dst]}] in {v_file}"
            )
        if widths[src] != 16:
            continue
        key = (src, dst)
        if key in seen_gray:
            continue
        seen_gray.add(key)
        src_clock = reg_clock.get(src)
        dst_clock = reg_clock.get(dst)
        if src_clock is None or dst_clock is None:
            raise RuntimeError(f"LiteNPU CDC: cannot resolve clock domains for {src} -> {dst} in {v_file}")
        gray_pairs.append((src, dst, clock_domain(src_clock), clock_domain(dst_clock)))

    cfg_sources = {}
    for name in widths:
        m = re.match(r"^(.*?)engine_cdc_sys_cfg(\d+)$", name)
        if m is None:
            continue
        prefix, idx = m.group(1), int(m.group(2))
        if not (0 <= idx < 16):
            raise RuntimeError(f"LiteNPU CDC: unexpected cdc_sys_cfg index {idx} in {v_file}")
        cfg_sources.setdefault(prefix, {})[idx] = name
    if not cfg_sources:
        raise RuntimeError(f"LiteNPU CDC: no engine_cdc_sys_cfg registers found in {v_file}")

    def prefix_sort_key(prefix):
        m = re.match(r"^litenpucore(\d+)_$", prefix)
        if m is not None:
            return (1, int(m.group(1)), prefix)
        if prefix == "main_":
            return (0, 0, prefix)
        return (2, 0, prefix)

    prefixes = sorted(cfg_sources, key=prefix_sort_key)

    def need(prefix, suffix, expected_width=None):
        name = f"{prefix}engine_{suffix}"
        if name not in widths:
            raise RuntimeError(f"LiteNPU CDC: missing expected register {name} in {v_file}")
        if expected_width is not None and widths[name] != expected_width:
            raise RuntimeError(
                f"LiteNPU CDC: register {name} width {widths[name]} != expected {expected_width} in {v_file}"
            )
        return name

    cores = []
    for prefix in prefixes:
        indices = sorted(cfg_sources[prefix])
        if indices != list(range(16)):
            raise RuntimeError(f"LiteNPU CDC: incomplete cdc_sys_cfg set for {prefix} in {v_file}")
        cfg_src = [need(prefix, f"cdc_sys_cfg{i}", 32) for i in range(16)]
        cfg_dst = [need(prefix, f"cdc_npu_cfg{i}", 32) for i in range(16)]

        rbase_src = need(prefix, "fwd_rbase_hold")
        rbase_dst = need(prefix, "npu_rbase_reg")
        if widths[rbase_src] != widths[rbase_dst] or not (32 <= widths[rbase_src] <= 64):
            raise RuntimeError(
                f"LiteNPU CDC: inconsistent rbase widths for {prefix} in {v_file}"
            )
        fwd_src = [
            need(prefix, "fwd_wptr_hold", 32),
            rbase_src,
            need(prefix, "fwd_rovf_hold", 1),
            need(prefix, "fwd_rord_hold", 8),
            need(prefix, "fwd_rord_ovf_hold", 1),
            need(prefix, "fwd_wd_hold", 32),
            need(prefix, "fwd_bwe_hold", 1),
            need(prefix, "fwd_bidx_hold", 4),
            need(prefix, "fwd_bval_hold", 32),
        ]
        fwd_dst = [
            need(prefix, "npu_wptr_reg", 32),
            rbase_dst,
            need(prefix, "npu_rovf_reg", 1),
            need(prefix, "npu_rord_reg", 8),
            need(prefix, "npu_rord_ovf_reg", 1),
            need(prefix, "npu_wd_reg", 32),
            need(prefix, "npu_bwe_pulse", 1),
            need(prefix, "npu_bidx_reg", 4),
            need(prefix, "npu_bdat_reg", 32),
        ]
        if sum(widths[n] for n in fwd_src) != sum(widths[n] for n in fwd_dst):
            raise RuntimeError(f"LiteNPU CDC: fwd hold bus width mismatch for {prefix} in {v_file}")

        snap_ecnt_hold = need(prefix, "snap_ecnt_hold", 16)
        snap_seq_hold = need(prefix, "snap_seq_hold", 32)
        snap_src = [
            need(prefix, "snap_rptr_hold", 32),
            snap_seq_hold,
            need(prefix, "snap_eidx_hold", 32),
            snap_ecnt_hold,
            need(prefix, "snap_sts_hold", 6),
            need(prefix, "snap_cyc_hold", 32),
            need(prefix, "snap_stl_hold", 32),
        ]
        snap_dst = [
            need(prefix, "sys_rptr", 32),
            need(prefix, "sys_completed_seq", 32),
            need(prefix, "sys_err_idx", 32),
            need(prefix, "sys_err_cnt", 16),
            need(prefix, "sys_cmdq_busy_snap", 1),
            need(prefix, "sys_cmdq_err", 1),
            need(prefix, "sys_cmdq_derr", 1),
            need(prefix, "sys_cmdq_cerr", 1),
            need(prefix, "sys_cmdq_terr", 1),
            need(prefix, "sys_cmdq_cyc", 32),
            need(prefix, "sys_cmdq_stl", 32),
        ]
        if sum(widths[n] for n in snap_dst) != sum(widths[n] for n in snap_src) - 1:
            raise RuntimeError(f"LiteNPU CDC: snap hold bus width mismatch for {prefix} in {v_file}")

        opb_src = [
            need(prefix, "opb_space_hold", 3),
            need(prefix, "opb_lo_hold", 32),
            need(prefix, "opb_hi_hold", 32),
        ]
        opb_dst = [need(prefix, f"cdc_sys_ebase_{k}", 32) for k in range(14)]
        if sum(widths[n] for n in opb_src) != 67:
            raise RuntimeError(f"LiteNPU CDC: opb hold bus width mismatch for {prefix} in {v_file}")

        tile_wd_src = [need(prefix, "tile_wd_hold", 32)]
        tile_wd_dst = [need(prefix, "npu_wd_reg", 32)]

        npu_tile_derr = need(prefix, "npu_tile_derr", 1)
        npu_tile_cerr = need(prefix, "npu_tile_cerr", 1)
        npu_tile_terr = need(prefix, "npu_tile_terr", 1)
        npu_tile_src = [
            npu_tile_derr,
            npu_tile_cerr,
            npu_tile_terr,
            need(prefix, "npu_tile_cyc", 32),
            need(prefix, "npu_tile_stl", 32),
        ]
        npu_tile_dst = [
            need(prefix, "tile_derr_sys", 1),
            need(prefix, "tile_cerr_sys", 1),
            need(prefix, "tile_terr_sys", 1),
            need(prefix, "tile_cyc_sys", 32),
            need(prefix, "tile_stl_sys", 32),
        ]
        if sum(widths[n] for n in npu_tile_src) != sum(widths[n] for n in npu_tile_dst):
            raise RuntimeError(f"LiteNPU CDC: npu_tile hold bus width mismatch for {prefix} in {v_file}")

        # Derived sys-domain combinational consumers of hold-bus sources (same source
        # bus registers, additional exact capture registers in the sys domain).
        err_pending = need(prefix, "err_pending", 1)
        fence_pending = need(prefix, "fence_pending", 1)
        derived_buses = [
            ("snap_err_consumer", [snap_ecnt_hold], [err_pending]),
            ("snap_fence_consumer", [snap_seq_hold], [fence_pending]),
            ("npu_tile_err_consumer", [npu_tile_derr, npu_tile_cerr, npu_tile_terr], [err_pending]),
        ]
        for src_name, dst_name, src_dom, dst_dom in (
            (snap_ecnt_hold, err_pending, "npu", "sys"),
            (snap_seq_hold, fence_pending, "npu", "sys"),
            (npu_tile_derr, err_pending, "npu", "sys"),
            (npu_tile_cerr, err_pending, "npu", "sys"),
            (npu_tile_terr, err_pending, "npu", "sys"),
        ):
            for name, expected_dom in ((src_name, src_dom), (dst_name, dst_dom)):
                clk_name = reg_clock.get(name)
                if clk_name is None:
                    raise RuntimeError(
                        f"LiteNPU CDC: cannot resolve clock domain for derived consumer {src_name} -> {dst_name} ({name}) in {v_file}"
                    )
                if clock_domain(clk_name) != expected_dom:
                    raise RuntimeError(
                        f"LiteNPU CDC: unexpected clock domain {clock_domain(clk_name)} for derived consumer {src_name} -> {dst_name} ({name}) in {v_file}"
                    )

        rst_src = [
            need(prefix, "rst_req_srst_sys", 1),
            need(prefix, "rst_req_abrt_sys", 1),
        ]
        rst_dst = [
            need(prefix, "soft_rst_npu_buf", 1),
            need(prefix, "cmdq_abrt_npu_buf", 1),
        ]
        if sum(widths[n] for n in rst_src) != sum(widths[n] for n in rst_dst):
            raise RuntimeError(f"LiteNPU CDC: rst_req hold bus width mismatch for {prefix} in {v_file}")

        core_gray = []
        for src, dst, src_dom, dst_dom in gray_pairs:
            m = re.match(r"^(.*?)graycounter\d+_q$", src)
            if m is not None and m.group(1) == prefix:
                core_gray.append((src, dst, src_dom, dst_dom))
        if len(core_gray) != 2:
            raise RuntimeError(
                f"LiteNPU CDC: expected 2 16-bit Gray synchronizer pairs for {prefix}, found {len(core_gray)} in {v_file}"
            )
        if len({p[0] for p in core_gray}) != 2 or len({p[1] for p in core_gray}) != 2:
            raise RuntimeError(f"LiteNPU CDC: duplicate Gray synchronizer pair for {prefix} in {v_file}")

        cores.append({
            "prefix": prefix,
            "gray": core_gray,
            "buses": [
                ("cfg", cfg_src, cfg_dst),
                ("fwd", fwd_src, fwd_dst),
                ("snap", snap_src, snap_dst),
                ("opb", opb_src, opb_dst),
                ("tile_wd", tile_wd_src, tile_wd_dst),
                ("npu_tile", npu_tile_src, npu_tile_dst),
                ("rst_req", rst_src, rst_dst),
            ],
            "derived_buses": derived_buses,
        })

    remaining = set(gray_pairs) - {p for core in cores for p in core["gray"]}
    if remaining:
        raise RuntimeError(f"LiteNPU CDC: unmatched 16-bit Gray synchronizer pair(s) in {v_file}")

    async_fifo_memories = _parse_async_fifo_memories(text, v_file, len(cores))
    fanout, seq_clock = _build_verilog_signal_graph(text)
    for mem in async_fifo_memories:
        consumers = _trace_verilog_consumers(
            fanout, seq_clock, mem["dat1"], mem["read_domain"], v_file,
        )
        if not consumers:
            raise RuntimeError(
                f"LiteNPU CDC: failed to resolve destination capture cells for "
                f"async-FIFO memory {mem['name']} in {v_file}"
            )
        mem["dest_names"] = [mem["dat1"]] + consumers
    return {"cores": cores, "async_fifo_memories": async_fifo_memories}

def _build_npu_cdc_xdc_lines(cells, sys_clk_freq, npu_clk_freq):
    t_sys = _period_floor_ps(sys_clk_freq)
    t_npu = _period_floor_ps(npu_clk_freq)
    t_min = min(t_sys, t_npu)
    lines = ["# LiteNPU Phase 1 CDC constraints (derived from elaborated gateware)"]
    for core in cells["cores"]:
        for src, dst, _src_dom, dst_dom in core["gray"]:
            q_from = _cell_query([src])
            q_to = _cell_query([dst])
            lines.append(
                f"set_max_delay {_format_period_ps(t_min)} -datapath_only "
                f"-from {q_from} -to {q_to}"
            )
            t_dest = t_npu if dst_dom == "npu" else t_sys
            lines.append(
                f"set_bus_skew {_format_period_ps(t_dest)} -from {q_from} -to {q_to}"
            )
        for _bus_name, src_names, dst_names in core["buses"] + core["derived_buses"]:
            lines.append(
                f"set_max_delay {_format_period_ps(t_min)} -datapath_only "
                f"-from {_cell_query(src_names)} -to {_cell_query(dst_names)}"
            )
    if cells["async_fifo_memories"]:
        lines.append("# LiteNPU async-FIFO dual-clock memory crossings (data bus, max_delay only)")
        for mem in cells["async_fifo_memories"]:
            lines.append(
                f"set_max_delay {_format_period_ps(t_min)} -datapath_only "
                f"-from {_cell_query([mem['name']])} -to {_cell_query(mem['dest_names'])}"
            )
    return lines

def _rewrite_npu_mr_ff_false_path(platform, cells):
    named_regs = []
    for core in cells["cores"]:
        for src, dst, _src_dom, _dst_dom in core["gray"]:
            named_regs.append(src)
            named_regs.append(dst)
        for _bus_name, src_names, dst_names in core["buses"] + core["derived_buses"]:
            named_regs.extend(src_names)
            named_regs.extend(dst_names)
    for mem in cells["async_fifo_memories"]:
        named_regs.append(mem["name"])
        named_regs.extend(mem["dest_names"])
    patterns = [f"*{name}_reg*" for name in dict.fromkeys(named_regs)]
    cmds = platform.constraint_manager.platform_commands
    matches = [
        idx for idx, (tmpl, _args) in enumerate(cmds)
        if isinstance(tmpl, str) and "mr_ff == TRUE" in tmpl and "NAME !~" not in tmpl
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"LiteNPU CDC: expected exactly one blanket mr_ff false path command, found {len(matches)}"
        )
    idx = matches[0]
    cond = "mr_ff == TRUE" + "".join(f" && NAME !~ {pat}" for pat in patterns)
    template = f"set_false_path -quiet -to [get_cells -hierarchical -filter {{{{{cond}}}}}]"
    cmds[idx] = (template, cmds[idx][1])

def _rewrite_pcie_clock_groups(platform, toolchain):
    cmds = platform.constraint_manager.platform_commands
    vns = getattr(toolchain, "_vns", None)
    pre_opt = getattr(toolchain, "pre_optimize_commands", None)
    for idx, (tmpl, args) in enumerate(list(cmds)):
        if not isinstance(tmpl, str):
            continue
        if "set_clock_groups" not in tmpl or "-asynchronous" not in tmpl:
            continue
        if args and vns is not None:
            resolved = tmpl.format(**{k: vns.get_name(sig) for k, sig in args.items() if sig is not None})
        else:
            resolved = tmpl.format(**{})
        if "pcie_clk" not in resolved:
            continue
        if pre_opt is None:
            raise RuntimeError("LiteNPU CDC: Vivado toolchain lacks pre_optimize_commands")
        quiet_line = resolved.replace("set_clock_groups ", "set_clock_groups -quiet ", 1)
        quiet_line = re.sub(r"\[get_clocks\s+", "[get_clocks -quiet ", quiet_line)
        quiet_line = re.sub(r"\[get_nets\s+", "[get_nets -quiet ", quiet_line)
        quiet_tmpl = quiet_line.replace("{", "{{").replace("}", "}}")
        cmds[idx] = (quiet_tmpl, {})
        if resolved not in list(pre_opt):
            pre_opt.append(resolved)

def _install_npu_cdc_xdc(platform, sys_clk_freq, npu_clk_freq):
    tc = platform.toolchain
    if getattr(tc, "_litenpu_npu_cdc_xdc_installed", False):
        return
    orig_finalize = tc.finalize

    def _finalize():
        orig_finalize()
        build_name = getattr(tc, "_build_name", None)
        if not build_name:
            raise RuntimeError("LiteNPU CDC: Vivado toolchain build name unavailable during finalize")
        v_file = build_name + ".v"
        cells = _parse_generated_cdc_cells(v_file)
        _rewrite_npu_mr_ff_false_path(platform, cells)
        _rewrite_pcie_clock_groups(platform, tc)
        tc.additional_xdc_commands.extend(_build_npu_cdc_xdc_lines(cells, sys_clk_freq, npu_clk_freq))

    tc.finalize = _finalize
    tc._litenpu_npu_cdc_xdc_installed = True

# CRG ----------------------------------------------------------------------------------------------

class _CRG(LiteXModule):
    def __init__(self, platform, sys_clk_freq, npu_clk_freq=None):
        self.rst          = Signal()
        self.cd_sys       = ClockDomain()
        self.cd_sys2x     = ClockDomain()
        self.cd_sys2x_dqs = ClockDomain()
        self.cd_idelay    = ClockDomain()

        has_npu_cd = (
            npu_clk_freq is not None and
            int(round(float(npu_clk_freq))) != int(round(float(sys_clk_freq)))
        )
        self.has_npu_cd = has_npu_cd
        vivado_toolchain = hasattr(getattr(platform, "toolchain", None), "additional_xdc_commands")
        if has_npu_cd:
            self.cd_npu     = ClockDomain()
            self.cd_npu_raw = ClockDomain()

        # # #

        clk200 = platform.request("clk200")

        self.pll = pll = S7MMCM(speedgrade=-1)
        self.comb += pll.reset.eq(self.rst)
        pll.register_clkin(clk200, 200e6)
        pll.create_clkout(self.cd_sys,       sys_clk_freq, margin=1e-3)
        pll.create_clkout(self.cd_sys2x,     2 * sys_clk_freq, margin=1e-3)
        pll.create_clkout(self.cd_sys2x_dqs, 2 * sys_clk_freq, phase=90, margin=1e-3)
        pll.create_clkout(self.cd_idelay,    200e6, margin=1e-3)
        platform.add_false_path_constraints(self.cd_sys.clk, pll.clkin)

        if has_npu_cd:
            pll.create_clkout(self.cd_npu_raw, float(npu_clk_freq), margin=1e-2)
            # Two-stage replicable fabric reset pipeline (`max_fanout = 32`) isolating
            # `AsyncResetSynchronizer` `FDPE` (`fo = 1`) with full placement travel across `cd_npu`.
            npu_rst_s1  = Signal(reset=1)
            npu_rst_buf = Signal(reset=1)
            npu_rst_buf.attr.add(("max_fanout", "32"))
            self.sync.npu_raw += [
                npu_rst_s1.eq(0),
                npu_rst_buf.eq(npu_rst_s1),
            ]
            self.comb += [
                self.cd_npu.clk.eq(self.cd_npu_raw.clk),
                self.cd_npu.rst.eq(npu_rst_buf),
            ]
            if vivado_toolchain:
                # Phase 1 CDC surface: Gray counters and hold buses are constrained explicitly
                # (see ``_install_npu_cdc_xdc``) instead of a coarse sys<->npu clock group.
                platform.add_false_path_constraints(self.cd_npu_raw.clk, pll.clkin)
                _install_npu_cdc_xdc(platform, sys_clk_freq, float(npu_clk_freq))
            else:
                platform.add_false_path_constraints(self.cd_sys.clk, self.cd_npu_raw.clk)
                platform.add_false_path_constraints(self.cd_npu_raw.clk, pll.clkin)

        self.idelayctrl = S7IDELAYCTRL(self.cd_idelay)

# LiteNPUSoC ---------------------------------------------------------------------------------------

class LiteNPUSoC(SoCCore):
    def __init__(
        self,
        toolchain        = "vivado",
        sys_clk_freq     = 100e6,
        npu_clk_freq     = None,
        ddram_width      = 32,
        num_cores        = 1,
        litenpu_mode     = "auto",
        features         = "CNN",
        tile_m           = 16,
        tile_n           = 16,
        tile_k           = 16,
        simd_k           = 8,
        lanes_n          = 8,
        dma_fifo_depth   = 32,
        onchip_arena_kb  = 64,
        phys_addr_width  = 48,
        w4_dsp_lanes           = 8,
        small_ram_style        = "block",
        norm_max_row_bytes     = 4096,
        resize_max_pixel_bytes = 1024,
        with_litenpu_irq       = False,
        with_dna         = False,
        with_xadc        = True,
        with_led_chaser  = True,
        with_switches    = False,
        with_spi_flash   = False,
        **kwargs,
    ):
        if ddram_width not in (16, 32):
            raise ValueError(f"Unsupported ddram_width={ddram_width}; expected 16 or 32.")
        if isinstance(num_cores, bool) or not (1 <= int(num_cores) <= 8):
            raise ValueError(f"Unsupported num_cores={num_cores}; expected 1..8.")
        num_cores = int(num_cores)

        platform     = hyvision_pcie_opt01_revf.Platform(toolchain=toolchain)
        # Board resources not present in upstream `litex-boards` platform:
        # - J7 pins 37/38 (DTX/DRX) double as a 3.3 V, 115200 8N1 console.
        # - Second DDR2 chip CS#/ODT (AB12/AA12) for 256 MiB 32-bit mode (upstream only wires chip 0).
        # - Single-bit SPI flash for `--with-spi-flash` (upstream only exposes `spiflash2x`).
        platform.add_extension([
            ("serial", 0,
                Subsignal("tx", Pins("T19"), IOStandard("LVCMOS33")),
                Subsignal("rx", Pins("U19"), IOStandard("LVCMOS33")),
            ),
            ("ddram_chip1", 0,
                Subsignal("cs_n", Pins("AB12"), IOStandard("SSTL18_II")),
                Subsignal("odt",  Pins("AA12"), IOStandard("SSTL18_II")),
                Misc("SLEW=FAST"),
            ),
            ("spiflash", 0,
                Subsignal("cs_n", Pins("C23")),
                Subsignal("mosi", Pins("B24")),
                Subsignal("miso", Pins("A25")),
                IOStandard("LVCMOS33"),
            ),
        ])
        eff_npu_freq = float(npu_clk_freq) if npu_clk_freq is not None else float(sys_clk_freq)

        # CRG --------------------------------------------------------------------------------------
        self.crg = _CRG(platform, sys_clk_freq, npu_clk_freq=npu_clk_freq)
        npu_cd   = "npu" if self.crg.has_npu_cd else "sys"

        # SoCCore ----------------------------------------------------------------------------------
        kwargs.setdefault("uart_name", "serial")
        npu_tag = f" NPU-{eff_npu_freq/1e6:.1f}MHz" if self.crg.has_npu_cd else ""
        kwargs.setdefault(
            "ident",
            f"LiteNPU SoC on XC7K70T ({sys_clk_freq/1e6:.1f}MHz DDR2-{ddram_width}b{npu_tag})",
        )
        SoCCore.__init__(
            self,
            platform,
            sys_clk_freq,
            **kwargs,
        )
        add_litenpu_jtag_cable(self, _JTAG_CABLE)

        # XADC (Enabled by default for live die temperature & VCCINT telemetry) -------------------
        if with_xadc:
            self.xadc = S7SystemMonitor()
            add_litenpu_sysmon_constants(self)

        # DNA --------------------------------------------------------------------------------------
        if with_dna:
            self.dna = S7DNA()
            self.dna.add_timing_constraints(platform, sys_clk_freq, self.crg.cd_sys.clk)

        # DDR2 SDRAM (High-Bandwidth Tuned Controller) ---------------------------------------------
        if not self.integrated_main_ram_size:
            ddram_pads = platform.request("ddram")
            chip1_pads = platform.request("ddram_chip1")
            if ddram_width == 16:
                phy_pads = PHYPadsReducer(ddram_pads, [0, 1])
            else:
                phy_pads = ddram_pads

            self.ddrphy = s7ddrphy.K7DDRPHY(
                pads         = phy_pads,
                memtype      = "DDR2",
                nphases      = 2,
                sys_clk_freq = sys_clk_freq,
            )

            controller_settings = ControllerSettings(
                cmd_buffer_depth    = 16,
                cmd_buffer_buffered = False,
                read_time           = 128,
                write_time          = 64,
                refresh_postponing  = 4,
                with_auto_precharge = True,
            )

            # Disable Wishbone L2 cache by default (`l2_size=0`, overridable via `--l2-size`):
            # TileEngine accesses DDR2 through dedicated 128-bit LiteDRAMNativePorts (bypassing
            # Wishbone L2), while VexRiscv already includes 4 KiB L1 I$/D$; disabling Wishbone L2
            # eliminates L2 cache-flush overhead, avoids write-allocate thrashing on large im2col
            # buffers, saves 9 BRAM36 tiles, and improves 100 MHz timing slack.
            self.add_sdram(
                "sdram",
                phy                    = self.ddrphy,
                module                 = K4T1G164QGBCE7(sys_clk_freq, "1:2", speedgrade="800"),
                l2_cache_size          = kwargs.get("l2_size", 0),
                l2_cache_bursting      = True,
                l2_cache_refill_bypass = True,
                controller_settings    = controller_settings,
            )

            if ddram_width == 16:
                self.comb += [
                    chip1_pads.cs_n.eq(1),
                    chip1_pads.odt.eq(0),
                ]
            else:
                ck_rst   = ResetSignal("sys") | self.ddrphy._rst.storage
                cdly_rst = self.ddrphy._cdly_rst.wr_stb | self.ddrphy._rst.storage
                cdly_inc = self.ddrphy._cdly_inc.wr_stb
                for sig_name in ("cs_n", "odt"):
                    pad = getattr(chip1_pads, sig_name)
                    p0  = getattr(self.ddrphy.dfi.phases[0], sig_name)[0]
                    p1  = getattr(self.ddrphy.dfi.phases[1], sig_name)[0]
                    oq  = Signal()
                    self.specials += Instance(
                        "OSERDESE2",
                        p_SERDES_MODE    = "MASTER",
                        p_DATA_WIDTH     = 4,
                        p_TRISTATE_WIDTH = 1,
                        p_DATA_RATE_OQ   = "DDR",
                        p_DATA_RATE_TQ   = "BUF",
                        i_RST            = ck_rst,
                        i_CLK            = ClockSignal("sys2x"),
                        i_CLKDIV         = ClockSignal("sys"),
                        i_D1             = p0,
                        i_D2             = p0,
                        i_D3             = p1,
                        i_D4             = p1,
                        i_D5             = 0,
                        i_D6             = 0,
                        i_D7             = 0,
                        i_D8             = 0,
                        i_OCE            = 1,
                        o_OQ             = oq,
                    )
                    self.specials += Instance(
                        "ODELAYE2",
                        p_SIGNAL_PATTERN        = "DATA",
                        p_DELAY_SRC             = "ODATAIN",
                        p_CINVCTRL_SEL          = "FALSE",
                        p_HIGH_PERFORMANCE_MODE = "TRUE",
                        p_PIPE_SEL              = "FALSE",
                        p_REFCLK_FREQUENCY      = 200.0,
                        p_ODELAY_TYPE           = "VARIABLE",
                        p_ODELAY_VALUE          = 0,
                        i_C                     = ClockSignal("sys"),
                        i_LD                    = cdly_rst,
                        i_LDPIPEEN              = 0,
                        i_CE                    = cdly_inc,
                        i_INC                   = 1,
                        o_ODATAIN               = oq,
                        o_DATAOUT               = pad,
                    )

        # LiteNPU Hardware Tile Engine(s) + Strided TensorDMA + On-Chip Scratchpad -----------------
        self.litenpu_cores = []
        for core_idx in range(num_cores):
            core_name = "litenpu" if core_idx == 0 else f"litenpu{core_idx}"
            core = add_litenpu(
                self,
                name            = core_name,
                mode            = litenpu_mode,
                features        = features,
                tile_m          = tile_m,
                tile_n          = tile_n,
                tile_k          = tile_k,
                simd_k          = simd_k,
                lanes_n         = lanes_n,
                fifo_depth      = dma_fifo_depth,
                onchip_arena_kb = onchip_arena_kb,
                phys_addr_width = phys_addr_width,
                clock_domain    = npu_cd,
                npu_clk_freq    = eff_npu_freq,
                with_irq        = with_litenpu_irq,
                w4_dsp_lanes           = w4_dsp_lanes,
                small_ram_style        = small_ram_style,
                norm_max_row_bytes     = norm_max_row_bytes,
                resize_max_pixel_bytes = resize_max_pixel_bytes,
            )
            self.litenpu_cores.append(core)
        self.litenpu = self.litenpu_cores[0]
        self.add_constant("LITENPU_NUM_CORES", num_cores)

        # SPI Flash --------------------------------------------------------------------------------
        if with_spi_flash:
            from litespi.modules import N25Q064A
            from litespi.opcodes import SpiNorFlashOpCodes as Codes
            self.add_spi_flash(mode="1x", module=N25Q064A(Codes.READ_1_1_1))

        # Leds -------------------------------------------------------------------------------------
        if with_led_chaser:
            self.leds = LedChaser(
                pads         = platform.request_all("user_led"),
                sys_clk_freq = sys_clk_freq,
            )

        # Switches ---------------------------------------------------------------------------------
        if with_switches:
            self.switches = GPIOIn(pads=platform.request_all("user_sw"))

# Build --------------------------------------------------------------------------------------------

def main():
    from litex.build.parser import LiteXArgumentParser
    parser = LiteXArgumentParser(platform=hyvision_pcie_opt01_revf.Platform, description="LiteNPU Bare-Metal SoC on XC7K70T (HyVision PCIe-OPT01 REV.F).")
    parser.add_target_argument("--sys-clk-freq",           default=100e6, type=float,                                   help="System clock frequency.")
    parser.add_target_argument("--npu-clk-freq",           default=None, type=float,                                    help="Optional independent TileEngine clock frequency in Hz.")
    parser.add_target_argument("--ddram-width",            default=32, type=int, choices=[16, 32],                      help="DDR2 data width in bits (16=128MB, 32=256MB).")
    parser.add_target_argument("--num-cores",              default=1, type=int,                                         help="Number of independent LiteNPUCore instances (1..8).")
    parser.add_target_argument("--litenpu-mode",           default="auto", choices=["auto", "native", "wishbone"],      help="LiteNPU TensorDMA backend mode.")
    parser.add_target_argument("--features",               default="CNN", type=str,                                     help="LiteNPU HWFeature expression (e.g. CNN, CORE_BASE, FULL).")
    parser.add_target_argument("--tile-m",                 default=16, type=int,                                        help="TileEngine output-stationary M tile height.")
    parser.add_target_argument("--tile-n",                 default=16, type=int,                                        help="TileEngine output-stationary N tile width.")
    parser.add_target_argument("--tile-k",                 default=16, type=int,                                        help="TileEngine reduction K sub-tile depth.")
    parser.add_target_argument("--simd-k",                 default=8, type=int,                                         help="SIMD INT8 dot-product width per PE lane.")
    parser.add_target_argument("--lanes-n",                default=8, type=int,                                         help="Number of parallel output-channel PE lanes.")
    parser.add_target_argument("--dma-fifo-depth",         default=32, type=int,                                        help="TensorDMA read/write stream FIFO depth.")
    parser.add_target_argument("--onchip-arena-kb",        default=64, type=int,                                        help="LiteNPU on-chip Block-RAM activation scratchpad in KiB.")
    parser.add_target_argument("--phys-addr-width",        default=48, type=int,                                        help="Physical DMA byte address width in bits (32..64).")
    parser.add_target_argument("--w4-dsp-lanes",           default="8", type=str,                                       help="High-half W4A8 DSP lane count ('auto' or 0..lanes_n).")
    parser.add_target_argument("--small-ram-style",        default="block", choices=["auto", "block", "distributed"],   help="Synthesis ram_style for small <=2-port synchronous RAMs.")
    parser.add_target_argument("--norm-max-row-bytes",     default=4096, type=int,                                      help="NormReduceEngine maximum row buffer size in bytes.")
    parser.add_target_argument("--resize-max-pixel-bytes", default=1024, type=int,                                      help="DMA2DOpEngine RESIZE_NN maximum pixel buffer size in bytes.")
    parser.add_target_argument("--with-litenpu-irq",       action="store_true",                                         help="Attach LiteNPU completion IRQ.")
    parser.add_target_argument("--with-dna",               action="store_true",                                         help="Enable 7-Series DNA.")
    parser.add_target_argument("--with-xadc",              action="store_true",                                         help="Enable 7-Series XADC (enabled by default).")
    parser.add_target_argument("--without-xadc",           action="store_true",                                         help="Disable 7-Series XADC.")
    parser.add_target_argument("--with-switches",          action="store_true",                                         help="Enable DIP switches (SW1/SW2).")
    parser.add_target_argument("--with-spi-flash",         action="store_true",                                         help="Enable memory-mapped SPI Flash (N25Q064A).")

    parser.set_defaults(
        uart_name                            = "serial",
        l2_size                              = 0,
        vivado_opt_directive                 = "Explore",
        vivado_place_directive               = "Explore",
        vivado_post_place_phys_opt_directive = "Explore",
        vivado_route_directive               = "Explore",
        vivado_post_route_phys_opt_directive = "Explore",
    )
    args = parser.parse_args()

    soc = LiteNPUSoC(
        toolchain              = args.toolchain,
        sys_clk_freq           = args.sys_clk_freq,
        npu_clk_freq           = args.npu_clk_freq,
        ddram_width            = args.ddram_width,
        num_cores              = args.num_cores,
        litenpu_mode           = args.litenpu_mode,
        features               = args.features,
        tile_m                 = args.tile_m,
        tile_n                 = args.tile_n,
        tile_k                 = args.tile_k,
        simd_k                 = args.simd_k,
        lanes_n                = args.lanes_n,
        dma_fifo_depth         = args.dma_fifo_depth,
        onchip_arena_kb        = args.onchip_arena_kb,
        phys_addr_width        = args.phys_addr_width,
        w4_dsp_lanes           = args.w4_dsp_lanes,
        small_ram_style        = args.small_ram_style,
        norm_max_row_bytes     = args.norm_max_row_bytes,
        resize_max_pixel_bytes = args.resize_max_pixel_bytes,
        with_litenpu_irq       = args.with_litenpu_irq,
        with_dna               = args.with_dna,
        with_xadc              = (not args.without_xadc),
        with_switches          = args.with_switches,
        with_spi_flash         = args.with_spi_flash,
        **parser.soc_argdict,
    )
    builder = Builder(soc, **parser.builder_argdict)
    if args.build:
        builder.build(**parser.toolchain_argdict)

    if args.load:
        prog = soc.platform.create_programmer()
        prog.load_bitstream(builder.get_bitstream_filename(mode="sram"))


if __name__ == "__main__":
    main()
