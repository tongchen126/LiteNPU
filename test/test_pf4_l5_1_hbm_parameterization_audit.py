#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF4 (L5.1) read-only HBM parameterization audit & contract verification suite.

Programmatically verifies all five read-only HBM readiness pillars without modifying
any production RTL/driver/compiler code and without slow Python `migen.sim` loops:

  - Pillar 1: AXI4 address-width parameterization (`32..64-bit`) at `data_width=256`
              for `TensorDMAAXI`, `LiteNPUAXIClockDomainCrossing`, `TileEngine`,
              `CommandRingCSR`, and `HardwareConfig`, plus sync-read BRAM FIFO invariants.
  - Pillar 2: `VRAMDMAAXIBridge` fixed 128-bit PCIe DMA contract + `128->256`
              `AXIUpConverter` boundary preserving full `32..64-bit` address width and
              sync-read BRAM FIFOs.
  - Pillar 3: `>4 GiB` BO and 64-bit userspace/UAPI/relocation addressability across
              `driver/include/litenpu.h`, `driver/include/litenpu_hw_info.h`,
              `driver/kernel/include/uapi/litenpu.h`, `spec/plan_contract.json`,
              `driver/include/internal/litenpu_reloc_binding.h`, `backend_mock.c`, and
              `npu_pci.c`.
  - Pillar 4: Generic-layer purity — zero board-specific, HBM, Xilinx MIG, UltraScale,
              or 7-Series hardcoded conditionals in `core/`, `frontend/`, `compiler/`,
              `driver/common/`, or `adapters/` (and zero LiteDRAM outside `frontend/`
              `TensorDMANative`).
  - Pillar 5: Real RK-XCKU5P Build-B single-channel DDR4 saturation motivation,
              honest `NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL` HBM gate checklist in
              `docs/api_fpga.md` (and `build/verify/pf4/l5_1_hbm_audit.json` when present),
              and 14-doc root test count / `GENERATED_RELS=11` consistency.
"""

from __future__ import annotations

import ast
import io
import json
import re
import shutil
import subprocess
import tempfile
import tokenize
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ADDR_WIDTHS = (32, 36, 40, 48, 64)
GIB_4 = 4 * 1024 * 1024 * 1024
GIB_8 = 8 * 1024 * 1024 * 1024

# Canonical 14 registered documentation files (matching build/verify/stage0/doc_count_registry.json).
REGISTERED_14_DOCS = (
    "AGENTS.md",
    "bench/README.md",
    "docs/README.md",
    "docs/api_fpga.md",
    "docs/api_software.md",
    "docs/deployment_workflow.md",
    "docs/feature_compatibility_matrix.md",
    "docs/operator_support.md",
    "docs/software_stack_cleanup_audit.md",
    "docs/verification_guide.md",
    "test/README.md",
    "test/golden/README.md",
    "test/model_matrix/README.md",
    "test/profiling/README.md",
)

# 13 of the 14 registered docs record the current-tree root test count (`docs/api_software.md` does not).
ROOT_TEST_COUNT_DOCS = tuple(p for p in REGISTERED_14_DOCS if p != "docs/api_software.md")

# Docs carrying live `GENERATED_RELS=11` / `11 generated` contract counts.
GENERATED_RELS_DOCS = (
    "AGENTS.md",
    "bench/README.md",
    "docs/README.md",
    "docs/api_fpga.md",
    "docs/api_software.md",
    "docs/deployment_workflow.md",
    "docs/operator_support.md",
    "docs/software_stack_cleanup_audit.md",
    "docs/verification_guide.md",
    "test/README.md",
    "test/profiling/README.md",
)

GENERIC_PURITY_DIRS = ("core", "frontend", "compiler", "driver/common", "adapters")

BOARD_HBM_MIG_TOKEN_RE = re.compile(
    r"(?i)\b("
    r"xc7k70t|xc7a50t|rk_xcku5p|xcku5p|hyvision|i9plus|zynq|alveo|u280|u50|vcu128|"
    r"hbm|hbm2|hbm2e|hbm_pc|axi_hbm|axi3_hbm|"
    r"mig|mig_axi|migaxiadapter|migfairaxiinterconnect|"
    r"ultrascale|7series"
    r")\b"
)
LITEDRAM_TOKEN_RE = re.compile(r"(?i)\blitedram\b")

_ABS_PATH_RE = re.compile(r"(?:/root/|/home/|/Users/|[A-Za-z]:\\\\)")


def _strip_c_comments(text: str) -> str:
    """Strip C // and /* */ comments while preserving string/char literals and line numbers."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = text[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(text[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == quote:
                    break
        elif c == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _py_executable_tokens(path: Path) -> list[tuple[int, str]]:
    """Return `(lineno, token_text)` for Python source excluding comments and docstrings."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=path.as_posix())
    docstring_starts: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_starts.add((node.body[0].value.lineno, node.body[0].value.col_offset))
    tokens: list[tuple[int, str]] = []
    skip_types = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
    }
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in skip_types:
            continue
        if tok.type == tokenize.STRING and tok.start in docstring_starts:
            continue
        tokens.append((tok.start[0], tok.string))
    return tokens


def _assert_memories_sync_read_bram(tc: unittest.TestCase, memories: list, label: str) -> None:
    """Assert at least one Migen Memory exists with `('ram_style', 'block')` and `async_read=False`."""
    tc.assertTrue(len(memories) > 0, f"Expected >= 1 backing Memory for {label}.")
    for mem in memories:
        attrs = getattr(mem, "attr", set())
        tc.assertIn(
            ("ram_style", "block"),
            attrs,
            f"Memory {getattr(mem, 'name_override', mem)!r} in {label} missing ('ram_style', 'block').",
        )
        ports = getattr(mem, "ports", ())
        tc.assertTrue(len(ports) > 0, f"Memory in {label} has no ports.")
        for idx, port in enumerate(ports):
            tc.assertFalse(
                bool(getattr(port, "async_read", False)),
                f"Memory port {idx} in {label} has async_read=True (LUTRAM degradation risk).",
            )


class TestPF4L51HBMParameterizationAudit(unittest.TestCase):
    """Read-only Stage PF4 (L5.1) HBM parameterization audit across all five pillars."""

    # ------------------------------------------------------------------
    # Pillar 1: AXI4 Address-Width Parameterization (`32..64-bit`)
    # ------------------------------------------------------------------

    def test_pillar1_tensor_dma_axi_and_cdc_address_widths_32_to_64(self) -> None:
        from litex.soc.interconnect.axi.axi_full import AXIInterface

        from litenpu.common import HWFeature, HWTileDesc, HardwareConfig, AddrSpaceID
        from litenpu.core.engine import TileEngine
        from litenpu.frontend.dma import TensorDMAAXI, _collect_module_memories
        from litenpu.soc.integration import (
            CommandRingCSR,
            LiteNPUAXIClockDomainCrossing,
            _collect_fifo_memories,
        )

        # Bounds check on HardwareConfig.phys_addr_width ([32..64]).
        with self.assertRaises(ValueError):
            HardwareConfig(phys_addr_width=31).validate()
        with self.assertRaises(ValueError):
            HardwareConfig(phys_addr_width=65).validate()

        for aw in ADDR_WIDTHS:
            vram = GIB_8 if aw >= 36 else (2 * 1024 * 1024 * 1024)
            dma_off = GIB_4 if aw >= 36 else 0

            # 1a. TensorDMAAXI pipelined + fallback at data_width=256.
            for pipelined in (True, False):
                dma = TensorDMAAXI(
                    data_width=256,
                    phys_addr_width=aw,
                    fifo_depth=64,
                    vram_bytes=vram,
                    dma_phys_offset=dma_off,
                    pipelined_issue=pipelined,
                )
                self.assertEqual(dma.data_width, 256)
                self.assertEqual(dma.phys_addr_width, aw)
                self.assertEqual(dma.m_axi.data_width, 256)
                self.assertEqual(dma.m_axi.address_width, aw)
                self.assertEqual(len(dma.m_axi.ar.addr), aw)
                self.assertEqual(len(dma.m_axi.aw.addr), aw)
                self.assertEqual(len(dma.rd_cmd.base), aw)
                self.assertEqual(len(dma.wr_cmd.base), aw)
                self.assertEqual(dma.vram_bytes, vram)
                self.assertEqual(dma.dma_phys_offset, dma_off)
                self.assertEqual(dma.rd_fifo_ram_style, "block")
                self.assertEqual(dma.wr_fifo_ram_style, "block")
                _assert_memories_sync_read_bram(
                    self,
                    _collect_module_memories(dma.rd_fifo),
                    f"TensorDMAAXI(aw={aw}, pipelined={pipelined}).rd_fifo",
                )
                _assert_memories_sync_read_bram(
                    self,
                    _collect_module_memories(dma.wr_fifo),
                    f"TensorDMAAXI(aw={aw}, pipelined={pipelined}).wr_fifo",
                )

            # 1b. LiteNPUAXIClockDomainCrossing across 32..64-bit at data_width=256.
            m_axi = AXIInterface(
                data_width=256,
                address_width=aw,
                addressing="byte",
                id_width=1,
                version="axi4",
                clock_domain="npu",
            )
            s_axi = AXIInterface(
                data_width=256,
                address_width=aw,
                addressing="byte",
                id_width=1,
                version="axi4",
                clock_domain="ui",
            )
            cdc = LiteNPUAXIClockDomainCrossing(
                master=m_axi,
                slave=s_axi,
                cd_from="npu",
                cd_to="ui",
                role="core",
                bram_fifo=True,
            )
            self.assertEqual(cdc.data_width, 256)
            self.assertEqual(cdc.address_width, aw)
            self.assertEqual(len(cdc.ar_cdc.sink.addr), aw)
            self.assertEqual(len(cdc.ar_cdc.source.addr), aw)
            self.assertEqual(len(cdc.aw_cdc.sink.addr), aw)
            self.assertEqual(len(cdc.aw_cdc.source.addr), aw)
            self.assertEqual(cdc.data_ram_style, "block")
            for ch_name in ("w_cdc", "r_cdc"):
                found = _collect_fifo_memories(getattr(cdc, ch_name))
                _assert_memories_sync_read_bram(
                    self,
                    [mem for mem, _ in found],
                    f"LiteNPUAXIClockDomainCrossing(aw={aw}).{ch_name}",
                )

            # 1c. TileEngine + CommandRingCSR carry full phys_addr_width and 64-bit BASE_REG / vram_bytes.
            cfg = HardwareConfig(
                tile_m=32,
                tile_n=32,
                tile_k=32,
                simd_k=16,
                lanes_n=16,
                dma_bus_width=256,
                phys_addr_width=aw,
                vram_bytes=vram,
                dma_phys_offset=dma_off,
                mem_is_device_local=True,
                features=HWFeature.CORE_BASE,
            )
            self.assertEqual(cfg.vram_bytes_lo, vram & 0xFFFFFFFF)
            self.assertEqual(cfg.vram_bytes_hi, (vram >> 32) & 0xFFFFFFFF)
            self.assertEqual(cfg.dma_phys_offset_lo, dma_off & 0xFFFFFFFF)
            self.assertEqual(cfg.dma_phys_offset_hi, (dma_off >> 32) & 0xFFFFFFFF)
            self.assertEqual((cfg.topology_info_word >> 1) & 0x7F, aw)

            eng = TileEngine(cfg)
            cmdq = CommandRingCSR(eng, onchip_kb=cfg.onchip_arena_kb)
            self.assertEqual(len(eng.rd_cmd.base), aw)
            self.assertEqual(len(eng.wr_cmd.base), aw)
            self.assertEqual(len(eng.cmd_ring.ring_base), aw)
            self.assertEqual(len(eng.base_reg_pairs), 8)
            self.assertTrue(hasattr(cmdq, "ring_base_lo"))
            self.assertTrue(hasattr(cmdq, "ring_base_hi"))

        # 1d. 64-bit OP_SET_BASE descriptor encoding preserves addresses >4 GiB and up to 64-bit.
        for base64 in (0x0000_0001_0000_0040, 0x0000_0002_1234_5640, 0xFFFF_FFFF_FFFF_FFC0):
            desc = HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, base64)
            words = desc.to_words()
            self.assertEqual(words[1], base64 & 0xFFFFFFFF)
            self.assertEqual(words[2], (base64 >> 32) & 0xFFFFFFFF)
            self.assertEqual((words[15] >> 28) & 0xF, 1)  # OP_SET_BASE
            self.assertEqual((words[15] >> 25) & 0x7, int(AddrSpaceID.WEIGHTS))

        # 1e. Verify 256-bit 4 KiB burst split math preserves all upper address bits (no [:32] truncation).
        dma_src = (REPO_ROOT / "frontend" / "dma.py").read_text(encoding="utf-8")
        self.assertIn("next_4k_addr = Cat(Constant(0, 12), (cur_addr[12:] + 1)[:calc_bits - 12])", dma_src)
        self.assertIn("ar_addr_reg.eq(rd_cur_addr[:addr_bits])", dma_src)
        self.assertIn("aw_addr_reg.eq(wr_cur_addr[:addr_bits])", dma_src)
        # 256-bit = 32 B/beat -> max 128 beats per 4 KiB page (<= 256 AXI4 burst limit, AxLEN <= 127).
        bytes_per_beat = 256 // 8
        beats_per_4k = 4096 // bytes_per_beat
        self.assertEqual(beats_per_4k, 128)
        self.assertLessEqual(beats_per_4k, 256)

    # ------------------------------------------------------------------
    # Pillar 2: VRAMDMAAXIBridge Fixed 128-bit + 128->256 AXIUpConverter
    # ------------------------------------------------------------------

    def test_pillar2_vram_dma_axi_bridge_128_and_upconverter_256_boundary(self) -> None:
        from litex.soc.interconnect.axi.axi_full import AXIInterface, AXIUpConverter

        from litenpu.soc.pcie_bridge import (
            VRAMDMAAXIBridge,
            _collect_module_memories as pcie_collect_memories,
        )

        # Fixed 128-bit contract: non-128 widths must be rejected explicitly.
        for bad_dw in (32, 64, 256):
            with self.assertRaises(ValueError):
                VRAMDMAAXIBridge(data_width=bad_dw)

        for aw in ADDR_WIDTHS:
            vram = GIB_8 if aw >= 36 else 0
            axi_128 = AXIInterface(
                data_width=128,
                address_width=aw,
                addressing="byte",
                id_width=1,
                version="axi4",
            )
            axi_256 = AXIInterface(
                data_width=256,
                address_width=aw,
                addressing="byte",
                id_width=1,
                version="axi4",
            )
            bridge = VRAMDMAAXIBridge(
                m_axi=axi_128,
                fifo_depth=32,
                fifo_ram_style="auto",
                vram_bytes=vram,
            )
            up = AXIUpConverter(axi_128, axi_256, merge_bursts=True)
            self.assertIsNotNone(up)
            self.assertEqual(bridge.data_width, 128)
            self.assertEqual(bridge.beat_bytes, 16)
            self.assertEqual(bridge.address_width, aw)
            self.assertEqual(bridge.vram_bytes, vram)
            self.assertEqual(len(axi_128.ar.addr), aw)
            self.assertEqual(len(axi_128.aw.addr), aw)
            self.assertEqual(len(axi_256.ar.addr), aw)
            self.assertEqual(len(axi_256.aw.addr), aw)
            self.assertEqual(len(axi_128.r.data), 128)
            self.assertEqual(len(axi_256.r.data), 256)
            self.assertTrue(hasattr(bridge, "h2c_base_lo"))
            self.assertTrue(hasattr(bridge, "h2c_base_hi"))
            self.assertTrue(hasattr(bridge, "c2h_base_lo"))
            self.assertTrue(hasattr(bridge, "c2h_base_hi"))
            self.assertTrue(bridge.h2c_fifo_buffered)
            self.assertTrue(bridge.c2h_fifo_buffered)
            self.assertEqual(bridge.h2c_fifo_ram_style, "block")
            self.assertEqual(bridge.c2h_fifo_ram_style, "block")
            _assert_memories_sync_read_bram(
                self,
                pcie_collect_memories(bridge.h2c_fifo),
                f"VRAMDMAAXIBridge(aw={aw}).h2c_fifo",
            )
            _assert_memories_sync_read_bram(
                self,
                pcie_collect_memories(bridge.c2h_fifo),
                f"VRAMDMAAXIBridge(aw={aw}).c2h_fifo",
            )

    # ------------------------------------------------------------------
    # Pillar 3: >4 GiB BO & 64-bit Userspace / UAPI / Reloc / Mock Audit
    # ------------------------------------------------------------------

    def test_pillar3_gt_4gib_bo_and_64bit_uapi_reloc_mock_addressability(self) -> None:
        # 3a. spec/plan_contract.json OP_SET_BASE width64 & honest single-package limits.
        plan_spec = json.loads((REPO_ROOT / "spec" / "plan_contract.json").read_text(encoding="utf-8"))
        hw_desc = plan_spec["hw_tile_desc"]
        self.assertEqual(hw_desc["bytes"], 64)
        self.assertEqual(hw_desc["opcode_set_base"], 1)
        self.assertEqual(hw_desc["reloc64_set_base_offset"], 4)
        self.assertEqual(hw_desc["max_set_base_space_id"], 6)
        self.assertEqual(plan_spec["limits"]["max_constants_bytes"], 2 * 1024 * 1024 * 1024)

        # 3b. Verify mock backend and kernel PCIe bridge preserve 64-bit VRAM addressing.
        mock_src = (REPO_ROOT / "driver" / "backends" / "backend_mock.c").read_text(encoding="utf-8")
        self.assertIn("uint64_t vram_end = ctx->dev_base_addr + ctx->vram_bytes;", mock_src)
        self.assertIn("(ctx->phys_addr_bits < 64u && (cand + size) > (1ULL << ctx->phys_addr_bits))", mock_src)

        pci_src = (REPO_ROOT / "driver" / "kernel" / "bus" / "npu_pci.c").read_text(encoding="utf-8")
        self.assertIn("npu_pci_wr(priv, NPU_PCI_VDMA_H2C_BASE_LO, lower_32_bits(vram_addr));", pci_src)
        self.assertIn("npu_pci_wr(priv, NPU_PCI_VDMA_H2C_BASE_HI, upper_32_bits(vram_addr));", pci_src)
        self.assertIn("npu_pci_wr(priv, NPU_PCI_VDMA_C2H_BASE_LO, lower_32_bits(vram_addr));", pci_src)
        self.assertIn("npu_pci_wr(priv, NPU_PCI_VDMA_C2H_BASE_HI, upper_32_bits(vram_addr));", pci_src)

        # 3c. Strict C99 compile + runtime >4 GiB / 8 GiB / 48-bit / 64-bit struct & reloc probe.
        gcc = shutil.which("gcc")
        self.assertIsNotNone(gcc, "Host gcc is required for C99 64-bit ABI & reloc audit probe.")

        probe_c = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu.h"
#include "uapi/litenpu.h"
#include "litenpu_reloc_binding.h"

#define CHECK_U64_FIELD(tag, type, field) \
    typedef char chk_u64_##tag[(sizeof(((type *)0)->field) == 8u) ? 1 : -1]

CHECK_U64_FIELD(hw_vram,        litenpu_hw_info_t,                vram_bytes);
CHECK_U64_FIELD(hw_mem_total,   litenpu_hw_info_t,                mem_total_bytes);
CHECK_U64_FIELD(hw_oc_core,     litenpu_hw_info_t,                onchip_per_core_bytes);
CHECK_U64_FIELD(hw_oc_total,    litenpu_hw_info_t,                onchip_total_bytes);
CHECK_U64_FIELD(dev_mem_total,  litenpu_device_info_t,            mem_total_bytes);
CHECK_U64_FIELD(dev_mem_free,   litenpu_device_info_t,            mem_free_bytes);
CHECK_U64_FIELD(tv_bo_offset,   litenpu_tensor_view_t,            bo_offset);
CHECK_U64_FIELD(caps_max_alloc, litenpu_bo_alloc_caps_t,          max_alloc_bytes);
CHECK_U64_FIELD(mdl_arena,      litenpu_model_info_t,             total_arena_bytes);
CHECK_U64_FIELD(diag_req,       litenpu_load_diag_t,              required_bytes);
CHECK_U64_FIELD(diag_avail,     litenpu_load_diag_t,              available_bytes);
CHECK_U64_FIELD(u_bo_size,      struct npu_ioc_bo_create,         size);
CHECK_U64_FIELD(u_bo_align,     struct npu_ioc_bo_create,         align);
CHECK_U64_FIELD(u_map_off,      struct npu_ioc_bo_map,            mmap_offset);
CHECK_U64_FIELD(u_map_size,     struct npu_ioc_bo_map,            size);
CHECK_U64_FIELD(u_sync_off,     struct npu_ioc_bo_sync,           offset);
CHECK_U64_FIELD(u_sync_size,    struct npu_ioc_bo_sync,           size);
CHECK_U64_FIELD(u_rw_off,       struct npu_ioc_bo_rw,             bo_offset);
CHECK_U64_FIELD(u_rw_uptr,      struct npu_ioc_bo_rw,             user_ptr);
CHECK_U64_FIELD(u_rw_size,      struct npu_ioc_bo_rw,             size);
CHECK_U64_FIELD(u_q_size,       struct npu_ioc_bo_query,          size);
CHECK_U64_FIELD(u_q_alloc,      struct npu_ioc_bo_query,          alloc_size);
CHECK_U64_FIELD(u_q_align,      struct npu_ioc_bo_query,          align);
CHECK_U64_FIELD(u_up_uptr,      struct npu_ioc_bo_import_userptr, user_ptr);
CHECK_U64_FIELD(u_up_size,      struct npu_ioc_bo_import_userptr, size);
CHECK_U64_FIELD(u_hw_vram,      struct npu_ioc_hw_info,           vram_bytes);
CHECK_U64_FIELD(u_hw_mem,       struct npu_ioc_hw_info,           mem_total_bytes);
CHECK_U64_FIELD(u_reloc_off,    struct npu_graph_reloc_v2,        offset);
CHECK_U64_FIELD(u_bind_off,     struct npu_space_binding,         offset);

int main(void) {
    const uint64_t gib4    = 0x100000000ULL;
    const uint64_t gib6    = 0x180000000ULL;
    const uint64_t gib8    = 0x200000000ULL;
    const uint64_t addr_hi = 0x0000000212345640ULL;
    uint64_t val = 0ULL;
    uint32_t words[LP_HWD_FIELD_COUNT];
    uint8_t  tpl[LP_HWD_BYTES];
    uint32_t lo = 0u, hi = 0u;
    int rc;

    /* 1. 64-bit reloc resolution above 4 GiB without 32-bit wrap */
    rc = lp_reloc_binding_resolve_value(
        (uint8_t)LP_RELOC_WIDTH_64,
        (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET,
        gib4,
        gib4 + 0x40ULL,
        0,
        &val);
    if (rc != LP_RELOC_BINDING_OK || val != (gib8 + 0x40ULL)) {
        return 1;
    }

    /* 2. Negative: width32 TILE offset must reject >4 GiB rather than silently wrap */
    rc = lp_reloc_binding_resolve_value(
        (uint8_t)LP_RELOC_WIDTH_32,
        (uint8_t)LP_RELOC_KIND_BASE_PLUS_OFFSET,
        gib4,
        0x40ULL,
        0,
        &val);
    if (rc != LP_RELOC_BINDING_ERR_BOUNDS) {
        return 2;
    }

    /* 3. OP_SET_BASE width64 encoding preserves full 64-bit physical base */
    memset(words, 0, sizeof(words));
    lp_reloc_binding_emit_set_base(words, (uint8_t)LP_HWD_SPACE_WEIGHTS, addr_hi, 0u);
    if (words[1] != 0x12345640u || words[2] != 0x00000002u) {
        return 3;
    }
    memset(tpl, 0, sizeof(tpl));
    rc = lp_reloc_binding_store_template_value(
        tpl, (uint32_t)sizeof(tpl), (uint32_t)LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET,
        (uint8_t)LP_RELOC_WIDTH_64, addr_hi);
    if (rc != LP_RELOC_BINDING_OK) {
        return 4;
    }
    lo = lp_hwd_load_le32(tpl + 4u);
    hi = lp_hwd_load_le32(tpl + 8u);
    if (lo != 0x12345640u || hi != 0x00000002u) {
        return 5;
    }

    /* 4. Address-fit checks across 32, 36, 40, 48, 64 phys_addr_bits */
    if (lp_reloc_binding_addr_fits(gib4, 4096ULL, 32u) != 0) return 6;
    if (lp_reloc_binding_addr_fits(gib4, 4096ULL, 36u) != 1) return 7;
    if (lp_reloc_binding_addr_fits(gib8, gib4, 36u) != 1) return 8;
    if (lp_reloc_binding_addr_fits(0x0000FFFFFFFFF000ULL, 4096ULL, 48u) != 1) return 9;
    if (lp_reloc_binding_addr_fits(0x0000FFFFFFFFF000ULL, 8192ULL, 48u) != 0) return 10;
    if (lp_reloc_binding_addr_fits(0x0000FFFFFFFFF000ULL, 8192ULL, 64u) != 1) return 11;
    if (lp_reloc_binding_addr_fits(0xFFFFFFFFFFFFF000ULL, 4096ULL, 64u) != 1) return 12;
    if (lp_reloc_binding_addr_fits(0xFFFFFFFFFFFFF000ULL, 8192ULL, 64u) != 0) return 13;

    /* 5. 8 GiB BO bounds check: 6 GiB + 1 GiB + 1 GiB == 8 GiB (fits); +64B overflows */
    if (lp_reloc_binding_bounds_check(gib6, gib8, 0x40000000ULL, 0x40000000ULL) != LP_RELOC_BINDING_OK) return 14;
    if (lp_reloc_binding_bounds_check(gib6, gib8, 0x40000000ULL, 0x40000040ULL) != LP_RELOC_BINDING_ERR_BOUNDS) return 15;

    printf("C99_64BIT_AUDIT_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "hbm_64bit_probe.c"
            exe = tmp / "hbm_64bit_probe"
            src.write_text(probe_c, encoding="utf-8")
            cmd = [
                gcc,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{REPO_ROOT / 'driver' / 'include'}",
                f"-I{REPO_ROOT / 'driver' / 'include' / 'internal'}",
                f"-I{REPO_ROOT / 'driver' / 'kernel' / 'include'}",
                str(src),
                str(REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"),
                "-o",
                str(exe),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(comp.returncode, 0, f"C99 probe compile failed:\n{comp.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"C99 probe failed rc={run.returncode}:\n{run.stderr}")
            self.assertIn("C99_64BIT_AUDIT_OK", run.stdout)

    # ------------------------------------------------------------------
    # Pillar 4: Generic-Layer Purity (Zero Board/HBM/MIG/UltraScale Leaks)
    # ------------------------------------------------------------------

    def test_pillar4_generic_layer_purity_no_board_hbm_mig_conditionals(self) -> None:
        violations: list[str] = []
        litedram_violations: list[str] = []

        for rel_dir in GENERIC_PURITY_DIRS:
            root_dir = REPO_ROOT / rel_dir
            self.assertTrue(root_dir.is_dir(), f"Missing generic directory: {rel_dir}")
            for path in sorted(root_dir.rglob("*")):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                rel = path.relative_to(REPO_ROOT).as_posix()
                if path.suffix == ".py":
                    for lineno, tok_text in _py_executable_tokens(path):
                        m = BOARD_HBM_MIG_TOKEN_RE.search(tok_text)
                        if m:
                            violations.append(f"{rel}:{lineno}: {m.group(0)!r} in {tok_text[:60]!r}")
                        if rel_dir != "frontend" and LITEDRAM_TOKEN_RE.search(tok_text):
                            litedram_violations.append(f"{rel}:{lineno}: {tok_text[:60]!r}")
                elif path.suffix in (".c", ".h"):
                    stripped = _strip_c_comments(path.read_text(encoding="utf-8"))
                    for lineno, line in enumerate(stripped.splitlines(), 1):
                        m = BOARD_HBM_MIG_TOKEN_RE.search(line)
                        if m:
                            violations.append(f"{rel}:{lineno}: {m.group(0)!r} in {line.strip()[:60]!r}")
                        if LITEDRAM_TOKEN_RE.search(line):
                            litedram_violations.append(f"{rel}:{lineno}: {line.strip()[:60]!r}")

        self.assertEqual(violations, [], f"Board/HBM/MIG/family leaks found in generic layers: {violations}")
        self.assertEqual(
            litedram_violations,
            [],
            f"Unexpected LiteDRAM tokens outside frontend/: {litedram_violations}",
        )

        # Also verify TensorDMAAXI itself inside frontend/dma.py has zero LiteDRAM references.
        dma_path = REPO_ROOT / "frontend" / "dma.py"
        dma_src = dma_path.read_text(encoding="utf-8")
        tree = ast.parse(dma_src, filename=dma_path.as_posix())
        axi_cls = next(
            (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TensorDMAAXI"),
            None,
        )
        self.assertIsNotNone(axi_cls, "TensorDMAAXI class not found in frontend/dma.py")
        axi_start = axi_cls.lineno
        axi_end = axi_cls.end_lineno
        for lineno, tok_text in _py_executable_tokens(dma_path):
            if axi_start <= lineno <= axi_end:
                self.assertIsNone(
                    LITEDRAM_TOKEN_RE.search(tok_text),
                    f"TensorDMAAXI must not reference LiteDRAM (frontend/dma.py:{lineno}: {tok_text!r}).",
                )

    # ------------------------------------------------------------------
    # Pillar 5: Build-B Saturation Evidence, HBM Checklist & 14-Doc Sync
    # ------------------------------------------------------------------

    def test_pillar5_docs_hbm_checklist_audit_json_and_14_doc_sync(self) -> None:
        from tools import gen_contracts

        # 5a. docs/api_fpga.md documents HBM parameterization, Build-B saturation, and honest target-local gate.
        api_fpga = (REPO_ROOT / "docs" / "api_fpga.md").read_text(encoding="utf-8")
        self.assertIsNone(_ABS_PATH_RE.search(api_fpga), "Hardcoded absolute path found in docs/api_fpga.md")
        self.assertIn("HBM", api_fpga)
        self.assertIn("39.4", api_fpga)
        self.assertIn("68.8", api_fpga)
        self.assertIn("NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL", api_fpga)
        self.assertIn("VRAMDMAAXIBridge", api_fpga)
        self.assertIn("AXIUpConverter", api_fpga)

        # 5b. Verify GENERATED_RELS == 11 and all 14 registered docs are synced with zero stale 117/180 counts.
        self.assertEqual(len(gen_contracts.GENERATED_RELS), 11)
        observed_counts: dict[str, set[int]] = {}
        count_re = re.compile(
            r"(?:Current\s+(?:tree(?:\s+counts)?|counts)[^.\n]*?\b(\d{3})\s+(?:root\s+)?`?test/test_\*\.py`?|"
            r"\b(\d{3})\s+canonical\s+unittest\s+suites|"
            r"current\s+(\d{3})-file\s+test\s+index|"
            r"Current\s+tree\s+has\s+(\d{3})\s+root\s+`?test/test_\*\.py`?|"
            r"Root\s+tests:\s+\*\*(\d{3})\*\*\s+`?test/test_\*\.py`?|"
            r"current\s+tree\s+root\s+count\s+is\s+\*\*(\d{3})\b|"
            r"Current-tree\s+root\s+test\s+file\s+count\s+is\s+(\d{3})\b|"
            r"and\s+(\d{3})\s+root\s*\n\s*`?test/test_\*\.py`?|"
            r"Current\s+tree:\s+(\d{3})\s+`?test/test_\*\.py`?|"
            r"Current\s+tree:\s+(\d{3})\s+root\s*\n>\s*`?test/test_\*\.py`?)",
            re.IGNORECASE,
        )
        for rel in ROOT_TEST_COUNT_DOCS:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            matches = set()
            for m in count_re.finditer(txt):
                for grp in m.groups():
                    if grp is not None:
                        matches.add(int(grp))
            self.assertTrue(matches, f"Could not find current-tree root test count in {rel}")
            self.assertEqual(
                len(matches),
                1,
                f"Inconsistent current-tree root test counts within {rel}: {sorted(matches)}",
            )
            observed_counts[rel] = matches

        all_doc_counts = set().union(*observed_counts.values())
        self.assertEqual(
            len(all_doc_counts),
            1,
            f"Root test count mismatch across registered docs: {observed_counts}",
        )
        synced_count = next(iter(all_doc_counts))
        self.assertGreaterEqual(synced_count, 193)
        self.assertNotIn(117, all_doc_counts)
        self.assertNotIn(180, all_doc_counts)

        for rel in GENERATED_RELS_DOCS:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("11 generated", txt, f"{rel} missing '11 generated' count")
            self.assertNotIn("GENERATED_RELS=9", txt, f"{rel} still contains stale GENERATED_RELS=9")

        # 5c. If gitignored PF4 audit JSON and live Build-B results are present, cross-validate them.
        audit_json_path = REPO_ROOT / "build" / "verify" / "pf4" / "l5_1_hbm_audit.json"
        if audit_json_path.is_file():
            raw_audit = audit_json_path.read_text(encoding="utf-8")
            self.assertIsNone(
                _ABS_PATH_RE.search(raw_audit),
                "Hardcoded absolute path found in build/verify/pf4/l5_1_hbm_audit.json",
            )
            audit = json.loads(raw_audit)
            self.assertEqual(audit["work_package"], "L5.1")
            self.assertEqual(audit["mode"], "read_only_audit")
            self.assertEqual(audit["hbm_silicon_status"], "NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL")
            self.assertEqual(audit["doc_sync"]["registered_doc_count"], 14)
            self.assertEqual(audit["doc_sync"]["generated_rels_count"], 11)
            self.assertEqual(audit["doc_sync"]["synced_root_test_count"], synced_count)
            self.assertEqual(audit["pillars"]["pillar4_generic_layer_purity"]["violations"], 0)
            checklist = audit["pillars"]["pillar5_ddr4_saturation_and_hbm_gate"]["future_target_local_hbm_checklist"]
            self.assertTrue(len(checklist) >= 4)
            for item in checklist:
                self.assertEqual(item["status"], "NOT_YET_IMPLEMENTED / FUTURE_TARGET_LOCAL")

            live_path = REPO_ROOT / "build" / "verify" / "live_hw" / "qwen35_abb_plus_results.json"
            if live_path.is_file():
                live = json.loads(live_path.read_text(encoding="utf-8"))
                r1 = live["runs"]["buildB_base_1c_bs32_P32"]
                r2 = live["runs"]["buildB_base_2c_bs32_P32"]
                ev = audit["pillars"]["pillar5_ddr4_saturation_and_hbm_gate"]["build_b_ddr4_evidence"]
                self.assertAlmostEqual(ev["buildB_1c_stall_ratio_pct"], r1["stall_ratio_pct"], places=2)
                self.assertAlmostEqual(ev["buildB_2c_stall_ratio_pct"], r2["stall_ratio_pct"], places=2)
                self.assertAlmostEqual(ev["buildB_1c_decode_tok_s"], r1["decode_tok_s_median"], places=2)
                self.assertAlmostEqual(ev["buildB_2c_decode_tok_s"], r2["decode_tok_s_median"], places=2)


if __name__ == "__main__":
    unittest.main()
