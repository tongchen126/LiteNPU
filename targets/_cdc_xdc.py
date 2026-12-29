#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Phase 1 CDC XDC constraint helpers shared by the Vivado board targets (enabled by default;
# disable with `--no-cdc-xdc`).
#
# Derives Gray-counter/hold-bus `set_max_delay`/`set_bus_skew` and dual-clock async-FIFO
# constraints from the elaborated gateware netlist. Board-agnostic; only invoked for targets
# that instantiate an asynchronous `cd_npu` (and/or multi-domain AXI CDC) with a Vivado toolchain.
#
# Multi-domain API (for targets with e.g. a MIG `ui_clk` AXI fabric and AXI async FIFOs):
#   `_install_npu_cdc_xdc(platform, sys_clk_freq, npu_clk_freq, extra_clk_domains=None, *,
#                         ui_clk_freq=None, mem_clk_freq=None, pcie_clk_freq=None,
#                         quiet_clock_groups=None)`
#   (`_install_npu_cdc_xdc(platform, sys_clk_freq, npu_clk_freq)` remains compatible).
#   `_install_target_cdc_xdc(...)` is a thin alias with the same signature. `extra_clk_domains`
#   accepts `{domain: freq_hz}` or `{domain: {"freq_hz": ..., "period_ps": ...,
#   "clock_names": [...], "clock_patterns": [...]}}`; `"mem"` is an alias of `"ui"`.
#   Recognized extra clock-net names include `ui_clk`/`*_ui_clk`/`mem_clk` (`ui` domain) and
#   `pcie_clk` (`pcie` domain); explicit `clock_names` (exact net names) and `clock_patterns`
#   (fullmatch regexes) can be supplied for custom domains. Extra domains use their provided
#   clock period (or the conservative minimum provided period when omitted). Extended mode
#   accepts legacy `cmd/rdata/wdata` native CDC FIFOs (all-or-none per core) plus arbitrary
#   recognized AXI async-FIFO channels (`aw/w/b/ar/r`) and any other standard dual-clock
#   async-FIFO memory crossing recognized domains; unknown/unexpected clock crossings still
#   raise. `quiet_clock_groups` optionally adds clock names whose `set_clock_groups
#   -asynchronous` platform commands should be rewritten to `-quiet` + pre-optimize copies
#   (the existing `pcie_clk` group rewrite remains active by default).
#

import math
import re
from collections import deque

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

class _CdcClockConfig:
    """Clock-domain resolver/config for legacy (`sys`/`npu`) and extra CDC domains."""

    _EXTRA_SPEC_KEYS = frozenset({
        "freq_hz", "freq", "frequency", "clk_freq", "clk_freq_hz",
        "period_ps", "clock_names", "names", "aliases",
        "clock_patterns", "patterns",
    })
    _DOMAIN_ALIASES = {
        "mem": "ui",
        "memory": "ui",
        "ui_clk": "ui",
        "mem_clk": "ui",
        "pcie_clk": "pcie",
    }

    def __init__(
        self,
        sys_clk_freq=None,
        npu_clk_freq=None,
        extra_clk_domains=None,
        ui_clk_freq=None,
        mem_clk_freq=None,
        pcie_clk_freq=None,
    ):
        self.freqs = {}
        self.periods_ps = {}
        self.specs = {}
        if sys_clk_freq is not None:
            self._set_domain_freq("sys", sys_clk_freq)
        if npu_clk_freq is not None:
            self._set_domain_freq("npu", npu_clk_freq)

        if extra_clk_domains is not None:
            if hasattr(extra_clk_domains, "items"):
                items = list(extra_clk_domains.items())
            else:
                try:
                    items = list(extra_clk_domains)
                except TypeError as exc:
                    raise ValueError(
                        "LiteNPU CDC: extra_clk_domains must be a mapping or (domain, spec) iterable."
                    ) from exc
            for item in items:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise ValueError(
                        "LiteNPU CDC: extra_clk_domains entries must be (domain, spec) pairs."
                    )
                raw_name, raw_spec = item
                if not isinstance(raw_name, str):
                    raise ValueError(
                        f"LiteNPU CDC: extra clock domain name must be a string, got {raw_name!r}."
                    )
                dom = self._canonical_domain(raw_name)
                if dom in ("sys", "npu"):
                    raise ValueError(
                        f"LiteNPU CDC: extra_clk_domains must not redefine legacy domain {dom!r}."
                    )
                if dom in self.specs:
                    raise ValueError(
                        f"LiteNPU CDC: duplicate extra CDC clock domain {dom!r}."
                    )
                self.specs[dom] = self._parse_extra_spec(dom, raw_spec)

        for dom, freq in (
            ("ui", ui_clk_freq),
            ("ui", mem_clk_freq),
            ("pcie", pcie_clk_freq),
        ):
            if freq is not None:
                self._apply_explicit_freq(dom, freq)

        self._explicit_names = {}
        self._compiled_patterns = []
        for dom, spec in self.specs.items():
            for name in spec["clock_names"]:
                if name.startswith("sys") or "npu" in name:
                    raise ValueError(
                        f"LiteNPU CDC: explicit clock name {name!r} for domain {dom!r} "
                        "conflicts with legacy sys/npu recognition."
                    )
                if name in self._explicit_names and self._explicit_names[name] != dom:
                    raise ValueError(
                        f"LiteNPU CDC: clock name {name!r} assigned to multiple domains "
                        f"({self._explicit_names[name]!r}, {dom!r})."
                    )
                self._explicit_names[name] = dom
            for pat in spec["clock_patterns"]:
                try:
                    rx = re.compile(pat)
                except re.error as exc:
                    raise ValueError(
                        f"LiteNPU CDC: invalid clock pattern {pat!r} for domain {dom!r}: {exc}"
                    ) from exc
                self._compiled_patterns.append((dom, rx))

        self.extra_domains = tuple(self.specs.keys())
        self.extended = bool(self.specs)

    def _canonical_domain(self, name):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"LiteNPU CDC: invalid extra clock domain name {name!r}.")
        return self._DOMAIN_ALIASES.get(name, name)

    def _set_domain_freq(self, dom, freq):
        if isinstance(freq, bool) or not isinstance(freq, (int, float)):
            raise ValueError(
                f"LiteNPU CDC: clock frequency for domain {dom!r} must be numeric, got {freq!r}."
            )
        period_ps = _period_floor_ps(freq)
        self.freqs[dom] = float(freq)
        self.periods_ps[dom] = period_ps
        return period_ps

    def _parse_extra_spec(self, dom, raw):
        spec = {
            "freq_hz": None,
            "period_ps": None,
            "clock_names": (),
            "clock_patterns": (),
        }
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            period_ps = self._set_domain_freq(dom, raw)
            spec["freq_hz"] = float(raw)
            spec["period_ps"] = period_ps
            return spec
        if isinstance(raw, (list, tuple, set, frozenset)):
            raw = {"clock_names": list(raw)}
        if not isinstance(raw, dict):
            raise ValueError(
                f"LiteNPU CDC: extra clock domain {dom!r} spec must be a frequency or dict."
            )
        unknown = set(raw) - self._EXTRA_SPEC_KEYS
        if unknown:
            raise ValueError(
                f"LiteNPU CDC: unknown key(s) {sorted(unknown)} for extra clock domain {dom!r}."
            )

        freq_values = []
        for key in ("freq_hz", "freq", "frequency", "clk_freq", "clk_freq_hz"):
            if key in raw:
                value = raw[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        f"LiteNPU CDC: {key} for domain {dom!r} must be numeric, got {value!r}."
                    )
                freq_values.append(float(value))
        if len(set(freq_values)) > 1:
            raise ValueError(f"LiteNPU CDC: conflicting frequencies for domain {dom!r}.")
        if freq_values:
            period_ps = self._set_domain_freq(dom, freq_values[0])
            spec["freq_hz"] = freq_values[0]
            spec["period_ps"] = period_ps

        if "period_ps" in raw:
            value = raw["period_ps"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0:
                raise ValueError(
                    f"LiteNPU CDC: period_ps for domain {dom!r} must be positive, got {value!r}."
                )
            period_ps = int(math.floor(float(value)))
            if spec["period_ps"] is not None and spec["period_ps"] != period_ps:
                raise ValueError(
                    f"LiteNPU CDC: conflicting frequency/period for domain {dom!r} "
                    f"({spec['period_ps']} vs {period_ps} ps)."
                )
            spec["period_ps"] = period_ps
            self.periods_ps[dom] = period_ps

        names = []
        for key in ("clock_names", "names", "aliases"):
            if key in raw:
                value = raw[key]
                if isinstance(value, str):
                    value = [value]
                else:
                    try:
                        value = list(value)
                    except TypeError as exc:
                        raise ValueError(
                            f"LiteNPU CDC: {key} for domain {dom!r} must be a string or iterable."
                        ) from exc
                for name in value:
                    if not isinstance(name, str) or not name:
                        raise ValueError(
                            f"LiteNPU CDC: invalid clock name {name!r} for domain {dom!r}."
                        )
                    names.append(name)
        spec["clock_names"] = tuple(dict.fromkeys(names))

        patterns = []
        for key in ("clock_patterns", "patterns"):
            if key in raw:
                value = raw[key]
                if isinstance(value, str):
                    value = [value]
                else:
                    try:
                        value = list(value)
                    except TypeError as exc:
                        raise ValueError(
                            f"LiteNPU CDC: {key} for domain {dom!r} must be a string or iterable."
                        ) from exc
                for pattern in value:
                    if not isinstance(pattern, str) or not pattern:
                        raise ValueError(
                            f"LiteNPU CDC: invalid clock pattern {pattern!r} for domain {dom!r}."
                        )
                    patterns.append(pattern)
        spec["clock_patterns"] = tuple(dict.fromkeys(patterns))
        return spec

    def _apply_explicit_freq(self, dom, freq):
        if dom not in self.specs:
            self.specs[dom] = {
                "freq_hz": None,
                "period_ps": None,
                "clock_names": (),
                "clock_patterns": (),
            }
        spec = self.specs[dom]
        period_ps = self._set_domain_freq(dom, freq)
        if spec["period_ps"] is not None and spec["period_ps"] != period_ps:
            raise ValueError(
                f"LiteNPU CDC: conflicting clock frequency for CDC domain {dom!r}."
            )
        spec["freq_hz"] = float(freq)
        spec["period_ps"] = period_ps

    @staticmethod
    def _builtin_matches(dom, clock_name):
        if dom == "ui":
            if clock_name in ("ui", "mem"):
                return True
            return re.search(r"(?:^|_)(?:ui|mem)_clk(?:_|$)", clock_name) is not None
        if dom == "pcie":
            return re.search(r"(?:^|_)pcie_clk(?:_|$)", clock_name) is not None
        return re.search(
            rf"(?:^|_){re.escape(dom)}_clk(?:_|$)", clock_name
        ) is not None

    def resolve(self, clock_name):
        if clock_name.startswith("sys"):
            return "sys"
        if "npu" in clock_name:
            return "npu"
        if not self.extended:
            return None
        if clock_name in self._explicit_names:
            return self._explicit_names[clock_name]
        matches = set()
        for dom, rx in self._compiled_patterns:
            if rx.fullmatch(clock_name):
                matches.add(dom)
        if not matches:
            for dom in self.extra_domains:
                if self._builtin_matches(dom, clock_name):
                    matches.add(dom)
        if len(matches) > 1:
            raise RuntimeError(
                f"LiteNPU CDC: ambiguous clock domain for {clock_name}: {sorted(matches)}"
            )
        if matches:
            return next(iter(matches))
        return None


def _coerce_clock_config(
    clock_config=None,
    *,
    sys_clk_freq=None,
    npu_clk_freq=None,
    extra_clk_domains=None,
    ui_clk_freq=None,
    mem_clk_freq=None,
    pcie_clk_freq=None,
):
    if clock_config is not None:
        if isinstance(clock_config, _CdcClockConfig):
            return clock_config
        if isinstance(clock_config, dict) and extra_clk_domains is None and not any(
            v is not None for v in (ui_clk_freq, mem_clk_freq, pcie_clk_freq)
        ):
            extra_clk_domains = clock_config
            clock_config = None
        else:
            raise TypeError("LiteNPU CDC: clock_config must be a _CdcClockConfig instance.")
    if any(v is not None for v in (
        extra_clk_domains, ui_clk_freq, mem_clk_freq, pcie_clk_freq,
    )):
        return _CdcClockConfig(
            sys_clk_freq=sys_clk_freq,
            npu_clk_freq=npu_clk_freq,
            extra_clk_domains=extra_clk_domains,
            ui_clk_freq=ui_clk_freq,
            mem_clk_freq=mem_clk_freq,
            pcie_clk_freq=pcie_clk_freq,
        )
    if sys_clk_freq is not None or npu_clk_freq is not None:
        return _CdcClockConfig(sys_clk_freq=sys_clk_freq, npu_clk_freq=npu_clk_freq)
    return None

def _cdc_clock_domain(
    clock_name,
    extra_clk_domains=None,
    *,
    clock_config=None,
    ui_clk_freq=None,
    mem_clk_freq=None,
    pcie_clk_freq=None,
):
    if clock_config is None and any(v is not None for v in (
        extra_clk_domains, ui_clk_freq, mem_clk_freq, pcie_clk_freq,
    )):
        clock_config = _CdcClockConfig(
            extra_clk_domains=extra_clk_domains,
            ui_clk_freq=ui_clk_freq,
            mem_clk_freq=mem_clk_freq,
            pcie_clk_freq=pcie_clk_freq,
        )
    if clock_config is not None:
        return clock_config.resolve(clock_name)
    if clock_name.startswith("sys"):
        return "sys"
    if "npu" in clock_name:
        return "npu"
    return None

def _trace_verilog_consumers(fanout, seq_clock, start, dest_domain, v_file, clock_config=None):
    queue = deque([start])
    seen = {start}
    endpoints = set()
    while queue:
        node = queue.popleft()
        if node in seq_clock and node != start:
            clk_name = seq_clock[node]
            if _cdc_clock_domain(clk_name, clock_config=clock_config) != dest_domain:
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

_LEGACY_ASYNC_FIFO_ROLES = ("cmd", "rdata", "wdata")
_AXI_ASYNC_FIFO_ROLES = ("aw", "w", "b", "ar", "r")

def _async_fifo_port_role(base):
    m = re.search(r"(?:^|_)(cmd|rdata|wdata|aw|ar|w|b|r)(?:\d+)?$", base)
    return m.group(1) if m is not None else None

def _parse_async_fifo_memories(
    text,
    v_file,
    core_count,
    extra_clk_domains=None,
    *,
    clock_config=None,
    ui_clk_freq=None,
    mem_clk_freq=None,
    pcie_clk_freq=None,
):
    clock_config = _coerce_clock_config(
        clock_config,
        extra_clk_domains=extra_clk_domains,
        ui_clk_freq=ui_clk_freq,
        mem_clk_freq=mem_clk_freq,
        pcie_clk_freq=pcie_clk_freq,
    )
    extended = clock_config is not None and clock_config.extended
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
        wr_dom = _cdc_clock_domain(write_clk, clock_config=clock_config)
        rd_dom = _cdc_clock_domain(dat1_clk, clock_config=clock_config)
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
        if not re.search(r"(?:_cdc)+_wrport_", btxt) or not re.search(r"(?:_cdc)+_rdport_", btxt):
            pair_name = "sys<->npu" if {wr_dom, rd_dom} == {"sys", "npu"} else f"{wr_dom}<->{rd_dom}"
            raise RuntimeError(
                f"LiteNPU CDC: unhandled dual-clock {pair_name} memory {name} in {v_file}"
            )
        mdecl = re.search(
            rf"^\s*(?:\(\*[^\n]*?\*\)\s*)*reg\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*{re.escape(name)}\s*"
            rf"\[\s*0\s*:\s*(\d+)\s*\]\s*;",
            btxt,
            re.M,
        )
        if mdecl is None:
            raise RuntimeError(f"LiteNPU CDC: cannot parse declaration for memory {name} in {v_file}")
        if abs(int(mdecl.group(1)) - int(mdecl.group(2))) + 1 != width or int(mdecl.group(3)) + 1 != depth:
            raise RuntimeError(f"LiteNPU CDC: memory {name} declaration/header mismatch in {v_file}")
        mram = re.search(
            rf'\(\*[^\n]*?\bram_style\s*=\s*"([A-Za-z_][A-Za-z0-9_]*)"[^\n]*?\*\)\s*(?:\r?\n\s*|\s+)'
            rf'(?:\(\*[^\n]*?\*\)\s*(?:\r?\n\s*|\s+))*reg\s*\[\s*\d+\s*:\s*\d+\s*\]\s*{re.escape(name)}\s*\[',
            btxt,
            re.M,
        )
        ram_style = mram.group(1).lower() if mram is not None else None
        for suffix in ("_dat0", "_dat1"):
            md = re.search(
                rf"^\s*(?:\(\*[^\n]*?\*\)\s*)*reg\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*{re.escape(name)}{suffix}\s*;",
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
            rf"^\s*assign\s+([A-Za-z_][A-Za-z0-9_$]*?)(?:_cdc)+_wrport_dat_r\d*\s*=\s*"
            rf"{re.escape(name)}_dat0\s*;",
            btxt,
            re.M,
        )
        mrd = re.search(
            rf"^\s*assign\s+([A-Za-z_][A-Za-z0-9_$]*?)(?:_cdc)+_rdport_dat_r\d*\s*=\s*"
            rf"{re.escape(name)}_dat1\s*;",
            btxt,
            re.M,
        )
        if mwr is None or mrd is None or mwr.group(1) != mrd.group(1):
            raise RuntimeError(
                f"LiteNPU CDC: cannot resolve async-FIFO port names for memory {name} in {v_file}"
            )
        base = mwr.group(1)
        role = _async_fifo_port_role(base)
        if not extended:
            if role not in _LEGACY_ASYNC_FIFO_ROLES:
                raise RuntimeError(
                    f"LiteNPU CDC: unexpected async-FIFO port {base} for memory {name} in {v_file}"
                )
        elif role is None:
            # Extended mode: arbitrary standard dual-clock async-FIFO port names are accepted
            # across recognized domains (AXI channels retain their channel role above).
            role = base.rsplit("_", 1)[-1] or "fifo"
        if role in _LEGACY_ASYNC_FIFO_ROLES:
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
            "ram_style": ram_style,
        })
    expected_roles = {"cmd": 2 * core_count, "rdata": core_count, "wdata": core_count}
    if not extended:
        expected_count = 4 * core_count
        if len(memories) != expected_count:
            raise RuntimeError(
                f"LiteNPU CDC: expected {expected_count} dual-clock async-FIFO memories, "
                f"found {len(memories)} in {v_file}"
            )
        role_counts = {
            role: sum(1 for m in memories if m["role"] == role)
            for role in _LEGACY_ASYNC_FIFO_ROLES
        }
        if role_counts != expected_roles:
            raise RuntimeError(
                f"LiteNPU CDC: incomplete async-FIFO role set {role_counts}, "
                f"expected {expected_roles} in {v_file}"
            )
    else:
        legacy_memories = [m for m in memories if m["role"] in _LEGACY_ASYNC_FIFO_ROLES]
        if legacy_memories:
            role_counts = {
                role: sum(1 for m in legacy_memories if m["role"] == role)
                for role in _LEGACY_ASYNC_FIFO_ROLES
            }
            if role_counts != expected_roles:
                raise RuntimeError(
                    f"LiteNPU CDC: incomplete async-FIFO role set {role_counts}, "
                    f"expected {expected_roles} in {v_file}"
                )
    return memories

def _parse_generated_cdc_cells(
    v_file,
    extra_clk_domains=None,
    *,
    ui_clk_freq=None,
    mem_clk_freq=None,
    pcie_clk_freq=None,
    clock_config=None,
    sys_clk_freq=None,
    npu_clk_freq=None,
):
    clock_config = _coerce_clock_config(
        clock_config,
        sys_clk_freq=sys_clk_freq,
        npu_clk_freq=npu_clk_freq,
        extra_clk_domains=extra_clk_domains,
        ui_clk_freq=ui_clk_freq,
        mem_clk_freq=mem_clk_freq,
        pcie_clk_freq=pcie_clk_freq,
    )
    extended = clock_config is not None and clock_config.extended
    with open(v_file, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    widths = {}
    for m in re.finditer(
        r"(?m)^\s*(?:\(\*[^\n]*?\*\)\s*)*reg\s*(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s+)?([A-Za-z_][A-Za-z0-9_$]*)\s*(?:=|;)",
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
        dom = _cdc_clock_domain(clock_name, clock_config=clock_config)
        if dom is None:
            raise RuntimeError(f"LiteNPU CDC: unexpected clock {clock_name} in {v_file}")
        return dom

    gray_pairs = []
    extra_sync_pairs = []
    seen_gray = set()
    seen_extra_sync = set()

    def add_extra_sync_pair(src, dst, src_domain, dst_domain, width):
        key = (src, dst)
        if key in seen_extra_sync:
            return
        seen_extra_sync.add(key)
        extra_sync_pairs.append({
            "src": src,
            "dst": dst,
            "src_domain": src_domain,
            "dst_domain": dst_domain,
            "width": width,
        })

    for m in re.finditer(
        r"(?m)^\s*([A-Za-z_][A-Za-z0-9_$]*)\s*<=\s*([A-Za-z_][A-Za-z0-9_$]*)\s*;",
        text,
    ):
        dst, src = m.group(1), m.group(2)
        if not re.search(r"xilinxmultiregimpl\d+_regs0$", dst):
            continue
        if re.search(r"graycounter\d+_q$", src):
            pass
        elif extended and re.search(r"graycounter\d+_q\d*$", src):
            pass
        else:
            continue
        if dst not in widths or src not in widths:
            raise RuntimeError(f"LiteNPU CDC: undeclared Gray synchronizer pair {src} -> {dst} in {v_file}")
        if widths[dst] != widths[src]:
            raise RuntimeError(
                f"LiteNPU CDC: Gray synchronizer width mismatch {src}[{widths[src]}] -> {dst}[{widths[dst]}] in {v_file}"
            )
        if widths[src] == 16:
            key = (src, dst)
            if key in seen_gray:
                continue
            seen_gray.add(key)
            src_clock = reg_clock.get(src)
            dst_clock = reg_clock.get(dst)
            if src_clock is None or dst_clock is None:
                raise RuntimeError(f"LiteNPU CDC: cannot resolve clock domains for {src} -> {dst} in {v_file}")
            gray_pairs.append((src, dst, clock_domain(src_clock), clock_domain(dst_clock)))
            continue
        if not extended:
            continue
        key = (src, dst)
        if key in seen_gray:
            continue
        seen_gray.add(key)
        src_clock = reg_clock.get(src)
        dst_clock = reg_clock.get(dst)
        if src_clock is None or dst_clock is None:
            raise RuntimeError(f"LiteNPU CDC: cannot resolve clock domains for {src} -> {dst} in {v_file}")
        src_dom = _cdc_clock_domain(src_clock, clock_config=clock_config)
        dst_dom = _cdc_clock_domain(dst_clock, clock_config=clock_config)
        if src_dom is None and dst_dom is None:
            continue
        if src_dom is None or dst_dom is None:
            bad_clock = src_clock if src_dom is None else dst_clock
            raise RuntimeError(f"LiteNPU CDC: unexpected clock {bad_clock} in {v_file}")
        if src_dom == dst_dom:
            continue
        add_extra_sync_pair(src, dst, src_dom, dst_dom, widths[src])

    cfg_sources = {}
    for name in widths:
        m = re.match(r"^(.*?)engine_cdc_sys_cfg(\d+)$", name)
        if m is None:
            continue
        prefix, idx = m.group(1), int(m.group(2))
        if not (0 <= idx < 16):
            raise RuntimeError(f"LiteNPU CDC: unexpected cdc_sys_cfg index {idx} in {v_file}")
        cfg_sources.setdefault(prefix, {})[idx] = name
    if not cfg_sources and not extended:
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
            need(prefix, "snap_wptr_hold", 32),
            need(prefix, "snap_total_busy_lo_hold", 32),
            need(prefix, "snap_total_busy_hi_hold", 32),
            need(prefix, "snap_total_stall_lo_hold", 32),
            need(prefix, "snap_total_stall_hi_hold", 32),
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
            need(prefix, "sys_perf_wptr", 32),
            need(prefix, "sys_total_busy_lo", 32),
            need(prefix, "sys_total_busy_hi", 32),
            need(prefix, "sys_total_stall_lo", 32),
            need(prefix, "sys_total_stall_hi", 32),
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
            m = re.match(r"^(.*?)(?:wr_cdc_drain_)?graycounter\d+_q$", src)
            if m is not None and m.group(1) == prefix:
                core_gray.append((src, dst, src_dom, dst_dom))
        if extended:
            # AXI-only cores have no native-port Gray drain tracker; their AXI async-FIFO
            # Gray pointers are handled below as extra synchronizer pairs.
            if len(core_gray) not in (0, 2):
                raise RuntimeError(
                    f"LiteNPU CDC: expected 0 or 2 16-bit Gray synchronizer pairs for {prefix}, "
                    f"found {len(core_gray)} in {v_file}"
                )
        elif len(core_gray) != 2:
            raise RuntimeError(
                f"LiteNPU CDC: expected 2 16-bit Gray synchronizer pairs for {prefix}, found {len(core_gray)} in {v_file}"
            )
        if len(core_gray) == 2 and (
            len({p[0] for p in core_gray}) != 2 or len({p[1] for p in core_gray}) != 2
        ):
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
    if extended:
        for src, dst, src_dom, dst_dom in gray_pairs:
            if (src, dst, src_dom, dst_dom) in remaining:
                add_extra_sync_pair(src, dst, src_dom, dst_dom, widths.get(src, 16))
    elif remaining:
        raise RuntimeError(f"LiteNPU CDC: unmatched 16-bit Gray synchronizer pair(s) in {v_file}")

    if extended:
        for m in re.finditer(
            r"(?m)^\s*([A-Za-z_][A-Za-z0-9_$]*)\s*<=\s*([A-Za-z_][A-Za-z0-9_$]*)\s*;",
            text,
        ):
            dst, src = m.group(1), m.group(2)
            if not re.search(r"xilinxmultiregimpl\d+_regs0$", dst):
                continue
            if re.search(r"graycounter\d+_q\d*$", src):
                continue
            if (src, dst) in seen_extra_sync:
                continue
            src_clock = reg_clock.get(src)
            dst_clock = reg_clock.get(dst)
            if src_clock is None or dst_clock is None:
                continue
            src_dom = _cdc_clock_domain(src_clock, clock_config=clock_config)
            dst_dom = _cdc_clock_domain(dst_clock, clock_config=clock_config)
            if src_dom is None or dst_dom is None or src_dom == dst_dom:
                continue
            if src in widths and dst in widths and widths[src] != widths[dst]:
                raise RuntimeError(
                    f"LiteNPU CDC: synchronizer width mismatch {src}[{widths[src]}] -> {dst}[{widths[dst]}] in {v_file}"
                )
            add_extra_sync_pair(
                src, dst, src_dom, dst_dom, widths.get(src, widths.get(dst, 1)),
            )

    async_fifo_memories = _parse_async_fifo_memories(
        text, v_file, len(cores), clock_config=clock_config,
    )
    fanout, seq_clock = _build_verilog_signal_graph(text)
    for mem in async_fifo_memories:
        consumers = _trace_verilog_consumers(
            fanout, seq_clock, mem["dat1"], mem["read_domain"], v_file,
            clock_config=clock_config,
        )
        if not consumers:
            raise RuntimeError(
                f"LiteNPU CDC: failed to resolve destination capture cells for "
                f"async-FIFO memory {mem['name']} in {v_file}"
            )
        mem["dest_names"] = [mem["dat1"]] + consumers
    cells = {"cores": cores, "async_fifo_memories": async_fifo_memories}
    if extended:
        cells["extra_sync_pairs"] = extra_sync_pairs
        cells["clock_config"] = clock_config
    return cells

def _build_npu_cdc_xdc_lines(
    cells,
    sys_clk_freq,
    npu_clk_freq,
    clock_config=None,
    *,
    extra_clk_domains=None,
    ui_clk_freq=None,
    mem_clk_freq=None,
    pcie_clk_freq=None,
):
    t_sys = _period_floor_ps(sys_clk_freq)
    t_npu = _period_floor_ps(npu_clk_freq)
    t_min = min(t_sys, t_npu)
    if clock_config is not None or any(v is not None for v in (
        extra_clk_domains, ui_clk_freq, mem_clk_freq, pcie_clk_freq,
    )):
        cfg = _coerce_clock_config(
            clock_config,
            sys_clk_freq=sys_clk_freq,
            npu_clk_freq=npu_clk_freq,
            extra_clk_domains=extra_clk_domains,
            ui_clk_freq=ui_clk_freq,
            mem_clk_freq=mem_clk_freq,
            pcie_clk_freq=pcie_clk_freq,
        )
    else:
        cfg = cells.get("clock_config")
    extra_sync_pairs = cells.get("extra_sync_pairs", ())
    extended = bool(cfg is not None and getattr(cfg, "extended", False)) or bool(extra_sync_pairs)
    periods = {"sys": t_sys, "npu": t_npu}
    if cfg is not None:
        for dom in getattr(cfg, "extra_domains", ()):
            if dom in cfg.periods_ps:
                periods[dom] = cfg.periods_ps[dom]
    fallback_ps = min(periods.values())

    def period_of(dom):
        return periods.get(dom, fallback_ps)

    lines = ["# LiteNPU Phase 1 CDC constraints (derived from elaborated gateware)"]
    for core in cells["cores"]:
        for src, dst, _src_dom, dst_dom in core["gray"]:
            q_from = _cell_query([src])
            q_to = _cell_query([dst])
            lines.append(
                f"set_max_delay {_format_period_ps(t_min)} -datapath_only "
                f"-from {q_from} -to {q_to}"
            )
            t_dest = period_of(dst_dom)
            lines.append(
                f"set_bus_skew {_format_period_ps(t_dest)} -from {q_from} -to {q_to}"
            )
        for _bus_name, src_names, dst_names in core["buses"] + core["derived_buses"]:
            lines.append(
                f"set_max_delay {_format_period_ps(t_min)} -datapath_only "
                f"-from {_cell_query(src_names)} -to {_cell_query(dst_names)}"
            )
    if cells["async_fifo_memories"]:
        if extended:
            lines.append("# LiteNPU async-FIFO dual-clock memory crossings (data bus, max_delay + bus_skew)")
        else:
            lines.append("# LiteNPU async-FIFO dual-clock memory crossings (data bus, max_delay only)")
        for mem in cells["async_fifo_memories"]:
            if mem.get("ram_style") in ("block", "ultra"):
                # Dual-clock synchronous-read BRAM/URAM async-FIFO (`AsyncFIFOBuffered` with
                # `ram_style="block"/"ultra"`) synthesizes to `RAMB36E2`/`RAMB18E2` whose read
                # output is clocked purely by the read clock (`CLKARDCLK`), with no write->read
                # STA arc. Applying `set_max_delay -datapath_only` to `storage -> dout` would
                # either match 0 absorbed cells or over-constrain a same-clock BRAM->FF path;
                # CDC safety is governed by the Gray-pointer synchronizer constraints below.
                lines.append(
                    f"# LiteNPU dual-clock BRAM/URAM async-FIFO {mem['name']} "
                    f"({mem['role']}, {mem.get('write_domain')}->{mem.get('read_domain')}, "
                    f"ram_style={mem['ram_style']}): isolated in synchronous dual-clock RAM; "
                    "CDC constrained via Gray-pointer synchronizers"
                )
                continue
            q_from = _cell_query([mem["name"]])
            q_to = _cell_query(mem["dest_names"])
            write_domain = mem.get("write_domain")
            read_domain = mem.get("read_domain")
            if write_domain is None or read_domain is None:
                t_cross = t_min
                t_skew = fallback_ps
            else:
                t_cross = min(period_of(write_domain), period_of(read_domain))
                t_skew = period_of(read_domain)
            lines.append(
                f"set_max_delay {_format_period_ps(t_cross)} -datapath_only "
                f"-from {q_from} -to {q_to}"
            )
            if extended:
                lines.append(
                    f"set_bus_skew {_format_period_ps(t_skew)} -from {q_from} -to {q_to}"
                )
    if extra_sync_pairs:
        lines.append("# LiteNPU multi-domain synchronizer crossings (Pointer / MultiReg)")
        for pair in extra_sync_pairs:
            q_from = _cell_query([pair["src"]])
            q_to = _cell_query([pair["dst"]])
            t_cross = min(period_of(pair["src_domain"]), period_of(pair["dst_domain"]))
            lines.append(
                f"set_max_delay {_format_period_ps(t_cross)} -datapath_only "
                f"-from {q_from} -to {q_to}"
            )
            width = pair.get("width", 1)
            if width is None or width > 1:
                lines.append(
                    f"set_bus_skew {_format_period_ps(period_of(pair['dst_domain']))} "
                    f"-from {q_from} -to {q_to}"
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
    for pair in cells.get("extra_sync_pairs", ()):
        named_regs.append(pair["src"])
        named_regs.append(pair["dst"])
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

def _rewrite_pcie_clock_groups(
    platform,
    toolchain,
    extra_clock_names=None,
    *,
    quiet_clock_groups=None,
):
    if quiet_clock_groups is not None:
        if extra_clock_names is not None:
            raise ValueError(
                "LiteNPU CDC: pass either extra_clock_names or quiet_clock_groups, not both."
            )
        extra_clock_names = quiet_clock_groups
    match_clocks = ["pcie_clk"]
    if extra_clock_names is not None:
        if isinstance(extra_clock_names, str):
            extra_clock_names = (extra_clock_names,)
        for name in extra_clock_names:
            if not isinstance(name, str) or not name:
                raise ValueError("LiteNPU CDC: quiet_clock_groups entries must be non-empty strings.")
            if name not in match_clocks:
                match_clocks.append(name)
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
        if not any(name in resolved for name in match_clocks):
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

def _install_npu_cdc_xdc(
    platform,
    sys_clk_freq,
    npu_clk_freq,
    extra_clk_domains=None,
    *,
    ui_clk_freq=None,
    mem_clk_freq=None,
    pcie_clk_freq=None,
    quiet_clock_groups=None,
):
    """Install the Vivado finalize hook generating CDC XDC constraints from the netlist.

    Backward-compatible legacy call: `_install_npu_cdc_xdc(platform, sys_clk_freq, npu_clk_freq)`.
    Multi-domain call (e.g. MIG AXI target):
        `_install_target_cdc_xdc(platform, sys_clk_freq, eff_npu_freq, ui_clk_freq=333.25e6)`
    or pass `extra_clk_domains={"ui": 333.25e6, "pcie": 250e6}` and optional
    `quiet_clock_groups=("ui_clk",)` for extra `set_clock_groups` quieting.
    """
    tc = platform.toolchain
    if getattr(tc, "_litenpu_npu_cdc_xdc_installed", False):
        return
    has_extra_domains = any(v is not None for v in (
        extra_clk_domains, ui_clk_freq, mem_clk_freq, pcie_clk_freq,
    ))
    eff_npu_freq = npu_clk_freq
    if has_extra_domains and (
        npu_clk_freq is None or float(npu_clk_freq) <= 0.0
    ):
        # Multi-domain targets may only have the MIG `ui` domain active even when `cd_npu`
        # is disabled; fall back to the sys period for an unused legacy `npu` domain.
        eff_npu_freq = float(sys_clk_freq)
    clock_config = _CdcClockConfig(
        sys_clk_freq=sys_clk_freq,
        npu_clk_freq=eff_npu_freq,
        extra_clk_domains=extra_clk_domains,
        ui_clk_freq=ui_clk_freq,
        mem_clk_freq=mem_clk_freq,
        pcie_clk_freq=pcie_clk_freq,
    )
    orig_finalize = tc.finalize

    def _finalize():
        orig_finalize()
        build_name = getattr(tc, "_build_name", None)
        if not build_name:
            raise RuntimeError("LiteNPU CDC: Vivado toolchain build name unavailable during finalize")
        v_file = build_name + ".v"
        cells = _parse_generated_cdc_cells(v_file, clock_config=clock_config)
        _rewrite_npu_mr_ff_false_path(platform, cells)
        _rewrite_pcie_clock_groups(platform, tc, extra_clock_names=quiet_clock_groups)
        tc.additional_xdc_commands.extend(
            _build_npu_cdc_xdc_lines(cells, sys_clk_freq, eff_npu_freq, clock_config=clock_config)
        )

    tc.finalize = _finalize
    tc._litenpu_npu_cdc_xdc_installed = True

def _install_target_cdc_xdc(
    platform,
    sys_clk_freq,
    npu_clk_freq,
    extra_clk_domains=None,
    *,
    ui_clk_freq=None,
    mem_clk_freq=None,
    pcie_clk_freq=None,
    quiet_clock_groups=None,
):
    """Preferred multi-domain target entry point (same behavior/signature as `_install_npu_cdc_xdc`)."""
    return _install_npu_cdc_xdc(
        platform,
        sys_clk_freq,
        npu_clk_freq,
        extra_clk_domains=extra_clk_domains,
        ui_clk_freq=ui_clk_freq,
        mem_clk_freq=mem_clk_freq,
        pcie_clk_freq=pcie_clk_freq,
        quiet_clock_groups=quiet_clock_groups,
    )

