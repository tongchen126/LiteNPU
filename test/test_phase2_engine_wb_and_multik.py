#
# This file is part of LiteNPU.
#
# Copyright (c) 2027 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2B RTL verification: Tile Writeback Decoupling, Multi-K Prefetch Coalescing,
CommandRing.engine_rd_idle background refill, and RK-XCKU5P engine_prefetch_depth 1..4 unlock
(ADR-0027)."""

from __future__ import annotations

from collections import deque
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from migen import *
from migen.fhdl import verilog as migen_verilog
from litex.soc.interconnect.axi import AXIInterface

from litenpu.common import (
    AddrSpaceID,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    align_up,
    get_tool_env,
    is_w4_double_k,
    quantize_multiplier,
    requantize_int32,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd
from litenpu.core.engine import TileEngine
from litenpu.frontend.dma import TensorDMA
from test.test_core_u4 import pack_epilogue_table, pack_tile_weights
from test.test_rt2_engine_prefetch import (
    _audit_verilog_sync_read_rams,
    _find_comb_dependency_cycle,
    _pack_w4_ntile_weights,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_MIG_TARGET = _REPO_ROOT / "targets" / "rk_xcku5p_litenpu_mig_pcie.py"


class _AXI4EngineTop(Module):
    """Real `TileEngine` wired to real `TensorDMA(mode='axi')` via `connect_engine()`."""

    def __init__(
        self,
        cfg: HardwareConfig,
        *,
        cmdq_depth: int = 32,
        num_slots: int = 2,
        prefetch_depth: int | None = None,
        coalesce_multi_k: bool = True,
        onchip_arena_bytes: int = 0,
        fifo_depth: int = 32,
    ) -> None:
        self.cfg = cfg
        self.m_axi = AXIInterface(
            data_width=cfg.dma_bus_width,
            address_width=cfg.phys_addr_width,
            id_width=1,
        )
        self.submodules.engine = TileEngine(
            cfg,
            cmdq_depth=cmdq_depth,
            num_slots=num_slots,
            prefetch_depth=prefetch_depth,
            coalesce_multi_k=coalesce_multi_k,
        )
        self.submodules.dma = TensorDMA(
            mode="axi",
            m_axi=self.m_axi,
            data_width=cfg.dma_bus_width,
            phys_addr_bits=cfg.phys_addr_width,
            fifo_depth=fifo_depth,
            onchip_arena_bytes=onchip_arena_bytes,
            pipelined_issue=True,
            coalesce_contiguous_rows=True,
        )
        self.comb += self.dma.connect_engine(self.engine)
        # Pre-elaborated observability probes (avoid calling `fsm.ongoing()` post-finalization).
        self.p_wait_wr = Signal()
        self.p_compute = Signal()
        self.comb += [
            self.p_wait_wr.eq(self.engine.cp_fsm.ongoing("WAIT_WR_DONE")),
            self.p_compute.eq(self.engine.cp_fsm.ongoing("COMPUTE")),
        ]


def _make_axi_slave(
    top: _AXI4EngineTop,
    mem: bytearray,
    *,
    read_latency: int = 8,
    write_b_latency: int = 25,
    inject_bresp_err_on_aw: int | None = None,
    trace: dict[str, Any] | None = None,
):
    """Configurable AXI4 slave responder with delayed R/B, BRESP injection, and AR/AW logging."""
    dma_bytes = top.cfg.dma_bus_width // 8
    if trace is not None:
        trace.setdefault("ar_log", [])
        trace.setdefault("aw_log", [])
        trace.setdefault("b_log", [])
        trace.setdefault("w_zero_strb_beats", 0)
        trace.setdefault("max_b_outstanding", 0)

    @passive
    def slave():
        cyc = 0
        rd_q: deque[dict[str, Any]] = deque()
        aw_q: deque[dict[str, Any]] = deque()
        w_active: dict[str, Any] | None = None
        b_q: deque[dict[str, Any]] = deque()
        r_active: dict[str, Any] | None = None
        aw_idx = 0

        while True:
            ar_ready = 1 if len(rd_q) < 16 else 0
            aw_ready = 1 if len(aw_q) < 16 else 0
            w_ready = 1 if (w_active is not None or len(aw_q) > 0) else 0
            yield top.m_axi.ar.ready.eq(ar_ready)
            yield top.m_axi.aw.ready.eq(aw_ready)
            yield top.m_axi.w.ready.eq(w_ready)

            if r_active is None and rd_q and rd_q[0]["ready_cyc"] <= cyc:
                r_active = rd_q.popleft()
            if r_active is not None:
                addr = r_active["addr"] + r_active["beat"] * dma_bytes
                word = int.from_bytes(mem[addr : addr + dma_bytes], "little")
                yield top.m_axi.r.valid.eq(1)
                yield top.m_axi.r.data.eq(word)
                yield top.m_axi.r.last.eq(1 if r_active["beat"] == r_active["len"] else 0)
                yield top.m_axi.r.resp.eq(0)
                yield top.m_axi.r.id.eq(r_active["id"])
            else:
                yield top.m_axi.r.valid.eq(0)
                yield top.m_axi.r.last.eq(0)

            if b_q and b_q[0]["ready_cyc"] <= cyc:
                yield top.m_axi.b.valid.eq(1)
                yield top.m_axi.b.resp.eq(b_q[0]["resp"])
                yield top.m_axi.b.id.eq(b_q[0]["id"])
            else:
                yield top.m_axi.b.valid.eq(0)
                yield top.m_axi.b.resp.eq(0)

            yield

            if ar_ready and int((yield top.m_axi.ar.valid)):
                ar_addr = int((yield top.m_axi.ar.addr))
                ar_len = int((yield top.m_axi.ar.len))
                ar_id = int((yield top.m_axi.ar.id))
                rd_q.append({
                    "addr": ar_addr,
                    "len": ar_len,
                    "id": ar_id,
                    "beat": 0,
                    "ready_cyc": cyc + read_latency,
                })
                if trace is not None:
                    trace["ar_log"].append({
                        "cyc": cyc,
                        "addr": ar_addr,
                        "beats": ar_len + 1,
                        "bytes": (ar_len + 1) * dma_bytes,
                    })

            if r_active is not None and int((yield top.m_axi.r.ready)):
                if r_active["beat"] == r_active["len"]:
                    r_active = None
                else:
                    r_active["beat"] += 1

            if aw_ready and int((yield top.m_axi.aw.valid)):
                aw_addr = int((yield top.m_axi.aw.addr))
                aw_len = int((yield top.m_axi.aw.len))
                aw_id = int((yield top.m_axi.aw.id))
                aw_q.append({
                    "addr": aw_addr,
                    "len": aw_len,
                    "id": aw_id,
                    "beat": 0,
                    "aw_idx": aw_idx,
                })
                if trace is not None:
                    trace["aw_log"].append({
                        "cyc": cyc,
                        "addr": aw_addr,
                        "beats": aw_len + 1,
                    })
                aw_idx += 1

            if w_ready and int((yield top.m_axi.w.valid)):
                if w_active is None:
                    w_active = aw_q.popleft()
                addr = w_active["addr"] + w_active["beat"] * dma_bytes
                wdata = int((yield top.m_axi.w.data)).to_bytes(dma_bytes, "little")
                wstrb = int((yield top.m_axi.w.strb))
                if wstrb == 0 and trace is not None:
                    trace["w_zero_strb_beats"] += 1
                for b_i in range(dma_bytes):
                    if (wstrb >> b_i) & 1:
                        mem[addr + b_i] = wdata[b_i]
                w_last = int((yield top.m_axi.w.last))
                w_active["beat"] += 1
                if w_last:
                    resp_code = (
                        2
                        if (inject_bresp_err_on_aw is not None and w_active["aw_idx"] == inject_bresp_err_on_aw)
                        else 0
                    )
                    b_q.append({
                        "id": w_active["id"],
                        "resp": resp_code,
                        "ready_cyc": cyc + write_b_latency,
                    })
                    if trace is not None:
                        trace["max_b_outstanding"] = max(trace["max_b_outstanding"], len(b_q))
                    w_active = None

            if b_q and b_q[0]["ready_cyc"] <= cyc and int((yield top.m_axi.b.ready)):
                b_done = b_q.popleft()
                if trace is not None:
                    trace["b_log"].append({"cyc": cyc, "resp": b_done["resp"]})

            cyc += 1

    return slave


def _make_gemm_desc(
    *,
    in_base: int,
    weight_base: int,
    epi_base: int,
    out_base: int,
    in_row_stride: int,
    out_row_stride: int,
    k_len: int,
    m_valid: int = 0,
    reuse_epi: int = 0,
    tile_blocked_in: int = 0,
    w_dtype: DType = DType.INT8,
    modifier: int = 0,
    grp_shift: int = 0,
    out_zp: int = 0,
    irq_fence: int = 0,
    in_space: int = 0,
    w_space: int = 0,
    epi_space: int = 0,
    out_space: int = 0,
) -> bytes:
    flags_w = int(hwd.pack_field_word("flags", {
        "accum_init": 1,
        "accum_out": 1,
        "per_channel": 1,
        "op_mode": int(HWOpMode.GEMM),
        "in_dtype": int(DType.INT8),
        "w_dtype": int(w_dtype),
        "m_valid": m_valid,
        "out_dtype": int(DType.INT8),
        "fused_lut": 0,
        "asym_w_zp": 0,
        "modifier": modifier,
        "spatial_im2col": 0,
    }))
    quant_w = int(hwd.pack_field_word("quant_cfg", {
        "out_zp": out_zp & 0xFF,
        "clamp_min": (-128) & 0xFF,
        "clamp_max": 127,
        "reuse_epi": reuse_epi,
        "sp_cache_reset": 0,
        "tile_blocked_in": tile_blocked_in,
        "reuse_lut": 0,
    }))
    addr_space_w = (
        (in_space & 0x7)
        | ((w_space & 0x7) << 3)
        | ((epi_space & 0x7) << 6)
        | ((out_space & 0x7) << 9)
        | ((irq_fence & 0x1) << 24)
    )
    hd = HWTileDesc(
        flags=flags_w,
        in_base=in_base,
        weight_base=weight_base,
        epi_base=epi_base,
        out_base=out_base,
        in_row_stride=in_row_stride,
        out_row_stride=out_row_stride,
        k_len=k_len,
        quant_cfg=quant_w,
        window_cfg=(grp_shift & 0xF) << 4,
        addr_space_cfg=addr_space_w,
    )
    return hd.pack()


# 1. Part 1: Tile Writeback Decoupling, Hazard Interlock & Barriers --------------------------------

class TestPhase2WritebackDecoupling(unittest.TestCase):
    def _small_cfg(self, features: HWFeature = HWFeature.POINTWISE) -> HardwareConfig:
        return HardwareConfig(
            tile_m=8,
            tile_n=8,
            tile_k=8,
            simd_k=4,
            lanes_n=4,
            dma_bus_width=64,
            phys_addr_width=32,
            features=features,
        )

    def test_01_back_to_back_gemm_decoupled_writeback_overlap(self):
        """4 disjoint back-to-back GEMM tiles with BVALID=30 overlap writebacks (no per-tile stall)."""
        cfg = self._small_cfg(HWFeature.CORE_BASE)
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        k_len = 2 * tk
        n_tiles = 4
        rng = np.random.default_rng(202701)

        mem = bytearray(0x10000)
        act_off = 0x0400
        w_off = 0x1000
        epi_off = 0x2000
        out_off = 0x3000
        ring_off = 0x8000

        x_all = rng.integers(-64, 64, size=(n_tiles, tm, k_len), dtype=np.int8)
        w = rng.integers(-32, 32, size=(tn, k_len), dtype=np.int8)
        bias = rng.integers(-1000, 1000, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.004, 0.015, size=(tn,)))
        epi_b = pack_epilogue_table(bias, mult, shift)
        w_b = pack_tile_weights(w, sk)

        mem[act_off : act_off + x_all.nbytes] = x_all.tobytes()
        mem[w_off : w_off + len(w_b)] = w_b
        mem[epi_off : epi_off + len(epi_b)] = epi_b

        exp_tiles = []
        for t in range(n_tiles):
            y_t = requantize_int32(
                x_all[t].astype(np.int32) @ w.astype(np.int32).T,
                bias[None, :],
                mult[None, :],
                shift[None, :],
                zp_out=0,
            )
            exp_tiles.append(y_t)
            desc = _make_gemm_desc(
                in_base=act_off + t * (tm * k_len),
                weight_base=w_off,
                epi_base=epi_off,
                out_base=out_off + t * (tm * tn),
                in_row_stride=k_len,
                out_row_stride=tn,
                k_len=k_len,
                reuse_epi=0 if t == 0 else 1,
                irq_fence=1 if t == (n_tiles - 1) else 0,
            )
            mem[ring_off + t * 64 : ring_off + (t + 1) * 64] = desc

        top = _AXI4EngineTop(cfg, num_slots=3, prefetch_depth=2)
        trace: dict[str, Any] = {}
        slave = _make_axi_slave(top, mem, read_latency=4, write_b_latency=50, trace=trace)
        obs = {"wait_wr_bpend_cyc": 0, "active_overlap_cycles": 0, "compute_overlap_cycles": 0}

        @passive
        def monitor():
            while True:
                in_wait_wr = int((yield top.p_wait_wr))
                b_pend = int((yield top.dma.backend.b_pending))
                eng_busy = int((yield top.engine.status.fields.busy))
                in_compute = int((yield top.p_compute))
                if in_wait_wr and b_pend > 0:
                    obs["wait_wr_bpend_cyc"] += 1
                if eng_busy and (not in_wait_wr) and b_pend > 0:
                    obs["active_overlap_cycles"] += 1
                if in_compute and b_pend > 0:
                    obs["compute_overlap_cycles"] += 1
                yield

        def tb():
            yield top.engine.cmdq_ring_base_i.eq(ring_off)
            yield top.engine.cmdq_ring_order_i.eq(6)
            yield top.engine.cmdq_wptr_i.eq(n_tiles)
            yield
            for _ in range(1500):
                if int((yield top.engine.cmdq_rptr_o)) == n_tiles and int((yield top.engine.cmdq_idle_o)) == 1:
                    break
                self.assertEqual(int((yield top.engine.cmdq_err_o)), 0)
                yield
            else:
                raise AssertionError("Decoupled GEMM stream timed out")
            self.assertEqual(int((yield top.engine.cmdq_completed_seq_o)), 1)
            self.assertEqual(int((yield top.dma.backend.b_pending)), 0)

        run_simulation(top, [tb(), slave(), monitor()])

        # Verify 0-ULP output match on all 4 tiles.
        for t in range(n_tiles):
            got = np.frombuffer(
                mem[out_off + t * (tm * tn) : out_off + (t + 1) * (tm * tn)], dtype=np.int8
            ).reshape(tm, tn)
            np.testing.assert_array_equal(got, exp_tiles[t])

        # Verify true writeback overlap: tile T+1 loaded & computed while tile T's BVALID=50 was pending,
        # and WAIT_WR_DONE did NOT pay 4 * 50 = 200 cycles of per-tile BVALID serialization!
        self.assertGreater(obs["active_overlap_cycles"], 40, "Expected load/compute overlap with pending BVALID")
        self.assertGreater(obs["compute_overlap_cycles"], 0, "Expected compute overlap with pending BVALID")
        self.assertLess(
            obs["wait_wr_bpend_cyc"],
            15,
            f"WAIT_WR_DONE waited too long on b_pending ({obs['wait_wr_bpend_cyc']} cyc)",
        )

    def test_02_dependent_gemm_raw_hazard_without_irq_fence(self):
        """Layer 0 GEMM -> Layer 1 GEMM reading Layer 0 output with NO IRQ_FENCE -> 0-ULP exact."""
        cfg = self._small_cfg(HWFeature.CORE_BASE)
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        rng = np.random.default_rng(202702)

        mem = bytearray(0x10000)
        x0_off = 0x0400
        w0_off = 0x1000
        w1_off = 0x1400
        epi_off = 0x2000
        mid_off = 0x3000
        out_off = 0x3400
        ring_off = 0x8000

        x0 = rng.integers(-64, 64, size=(tm, tk), dtype=np.int8)
        w0 = rng.integers(-32, 32, size=(tn, tk), dtype=np.int8)
        w1 = rng.integers(-32, 32, size=(tn, tk), dtype=np.int8)
        bias = rng.integers(-500, 500, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.005, 0.02, size=(tn,)))

        y0_ref = requantize_int32(x0.astype(np.int32) @ w0.astype(np.int32).T, bias[None, :], mult[None, :], shift[None, :], zp_out=0)
        y1_ref = requantize_int32(y0_ref.astype(np.int32) @ w1.astype(np.int32).T, bias[None, :], mult[None, :], shift[None, :], zp_out=0)

        # Pre-poison mid_off so a RAW bypass would immediately read stale poison bytes!
        mem[mid_off : mid_off + tm * tn] = bytes([0x7F] * (tm * tn))
        mem[x0_off : x0_off + x0.nbytes] = x0.tobytes()
        mem[w0_off : w0_off + len(pack_tile_weights(w0, sk))] = pack_tile_weights(w0, sk)
        mem[w1_off : w1_off + len(pack_tile_weights(w1, sk))] = pack_tile_weights(w1, sk)
        epi_b = pack_epilogue_table(bias, mult, shift)
        mem[epi_off : epi_off + len(epi_b)] = epi_b

        # Descriptor 0: X0 @ W0 -> mid_off (irq_fence=0!)
        mem[ring_off : ring_off + 64] = _make_gemm_desc(
            in_base=x0_off, weight_base=w0_off, epi_base=epi_off, out_base=mid_off,
            in_row_stride=tk, out_row_stride=tn, k_len=tk, reuse_epi=0, irq_fence=0,
        )
        # Descriptor 1: mid_off @ W1 -> out_off (immediately reads mid_off with NO fence!)
        mem[ring_off + 64 : ring_off + 128] = _make_gemm_desc(
            in_base=mid_off, weight_base=w1_off, epi_base=epi_off, out_base=out_off,
            in_row_stride=tk, out_row_stride=tn, k_len=tk, reuse_epi=1, irq_fence=1,
        )

        top = _AXI4EngineTop(cfg, num_slots=3, prefetch_depth=2)
        slave = _make_axi_slave(top, mem, read_latency=4, write_b_latency=30)

        def tb():
            yield top.engine.cmdq_ring_base_i.eq(ring_off)
            yield top.engine.cmdq_ring_order_i.eq(6)
            yield top.engine.cmdq_wptr_i.eq(2)
            yield
            for _ in range(1200):
                if int((yield top.engine.cmdq_rptr_o)) == 2 and int((yield top.engine.cmdq_idle_o)) == 1:
                    break
                self.assertEqual(int((yield top.engine.cmdq_err_o)), 0)
                yield
            else:
                raise AssertionError("Dependent GEMM->GEMM timed out")

        run_simulation(top, [tb(), slave()])
        y0_got = np.frombuffer(mem[mid_off : mid_off + tm * tn], dtype=np.int8).reshape(tm, tn)
        y1_got = np.frombuffer(mem[out_off : out_off + tm * tn], dtype=np.int8).reshape(tm, tn)
        np.testing.assert_array_equal(y0_got, y0_ref)
        np.testing.assert_array_equal(y1_got, y1_ref)

    def test_03_gemm_to_dma2d_client_switch_no_dropped_beats(self):
        """GEMM (client 0) -> DMA2DOpEngine COPY_2D (client 1) switches DMAStreamMux cleanly."""
        cfg = self._small_cfg(HWFeature.POINTWISE)
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        rng = np.random.default_rng(202703)

        mem = bytearray(0x10000)
        x_off = 0x0400
        w_off = 0x1000
        epi_off = 0x2000
        gemm_out_off = 0x3000
        copy_dst_off = 0x3400
        ring_off = 0x8000

        x = rng.integers(-64, 64, size=(tm, tk), dtype=np.int8)
        w = rng.integers(-32, 32, size=(tn, tk), dtype=np.int8)
        bias = rng.integers(-500, 500, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.005, 0.02, size=(tn,)))
        y_ref = requantize_int32(x.astype(np.int32) @ w.astype(np.int32).T, bias[None, :], mult[None, :], shift[None, :], zp_out=0)

        mem[x_off : x_off + x.nbytes] = x.tobytes()
        mem[w_off : w_off + len(pack_tile_weights(w, sk))] = pack_tile_weights(w, sk)
        epi_b = pack_epilogue_table(bias, mult, shift)
        mem[epi_off : epi_off + len(epi_b)] = epi_b

        # Desc 0: GEMM -> gemm_out_off (no fence!)
        mem[ring_off : ring_off + 64] = _make_gemm_desc(
            in_base=x_off, weight_base=w_off, epi_base=epi_off, out_base=gemm_out_off,
            in_row_stride=tk, out_row_stride=tn, k_len=tk, reuse_epi=0, irq_fence=0,
        )
        # Desc 1: DMA_2D_OP COPY_2D copying gemm_out_off -> copy_dst_off (tests both mux switch + RAW!)
        copy_flags = int(hwd.pack_field_word("flags", {
            "op_mode": int(HWOpMode.DMA_2D_OP),
            "in_dtype": int(DType.INT8),
            "w_dtype": int(DType.INT8),
            "out_dtype": int(DType.INT8),
            "m_valid": tm,
        }))
        copy_desc = HWTileDesc(
            flags=copy_flags,
            in_base=gemm_out_off,
            out_base=copy_dst_off,
            in_row_stride=tn,
            out_row_stride=tn,
            k_len=tn,
            spatial_cfg=tm,
            window_cfg=int(DMAOpSubMode.COPY_2D),
            addr_space_cfg=(1 << 24),
        ).pack()
        mem[ring_off + 64 : ring_off + 128] = copy_desc

        top = _AXI4EngineTop(cfg, num_slots=3, prefetch_depth=2)
        slave = _make_axi_slave(top, mem, read_latency=4, write_b_latency=25)

        def tb():
            yield top.engine.cmdq_ring_base_i.eq(ring_off)
            yield top.engine.cmdq_ring_order_i.eq(6)
            yield top.engine.cmdq_wptr_i.eq(2)
            yield
            for _ in range(1200):
                if int((yield top.engine.cmdq_rptr_o)) == 2 and int((yield top.engine.cmdq_idle_o)) == 1:
                    break
                self.assertEqual(int((yield top.engine.cmdq_err_o)), 0)
                yield
            else:
                raise AssertionError("GEMM -> COPY_2D timed out")
            self.assertEqual(int((yield top.engine.wr_data_skid.empty)), 1)

        run_simulation(top, [tb(), slave()])
        y_gemm = np.frombuffer(mem[gemm_out_off : gemm_out_off + tm * tn], dtype=np.int8).reshape(tm, tn)
        y_copy = np.frombuffer(mem[copy_dst_off : copy_dst_off + tm * tn], dtype=np.int8).reshape(tm, tn)
        np.testing.assert_array_equal(y_gemm, y_ref)
        np.testing.assert_array_equal(y_copy, y_ref)

    def test_04_direct_csr_waits_for_full_wr_done_safe(self):
        """Direct-CSR mode (`~cmd_ring.active`) must hold `status.done == 0` until `b_pending == 0`."""
        cfg = self._small_cfg(HWFeature.CORE_BASE)
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        rng = np.random.default_rng(202704)

        mem = bytearray(0x8000)
        x = rng.integers(-64, 64, size=(tm, tk), dtype=np.int8)
        w = rng.integers(-32, 32, size=(tn, tk), dtype=np.int8)
        bias = rng.integers(-500, 500, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.005, 0.02, size=(tn,)))
        y_ref = requantize_int32(x.astype(np.int32) @ w.astype(np.int32).T, bias[None, :], mult[None, :], shift[None, :], zp_out=0)

        mem[0x0400 : 0x0400 + x.nbytes] = x.tobytes()
        mem[0x1000 : 0x1000 + len(pack_tile_weights(w, sk))] = pack_tile_weights(w, sk)
        epi_b = pack_epilogue_table(bias, mult, shift)
        mem[0x2000 : 0x2000 + len(epi_b)] = epi_b

        top = _AXI4EngineTop(cfg, num_slots=2, prefetch_depth=1)
        slave = _make_axi_slave(top, mem, read_latency=4, write_b_latency=30)
        eng = top.engine

        def tb():
            yield eng.in_base.storage.eq(0x0400)
            yield eng.weight_base.storage.eq(0x1000)
            yield eng.epi_base.storage.eq(0x2000)
            yield eng.out_base.storage.eq(0x3000)
            yield eng.in_row_stride.storage.eq(tk)
            yield eng.out_row_stride.storage.eq(tn)
            yield eng.k_len.storage.eq(tk)
            yield eng.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
            yield eng.flags.fields.accum_init.eq(1)
            yield eng.flags.fields.accum_out.eq(1)
            yield eng.flags.fields.per_channel.eq(1)
            yield eng.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
            yield eng.quant_cfg.fields.clamp_max.eq(127)
            yield
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)

            saw_b_pending_in_wait_wr = False
            for _ in range(800):
                done = int((yield eng.status.fields.done))
                b_pend = int((yield top.dma.backend.b_pending))
                in_wwd = int((yield top.p_wait_wr))
                if in_wwd and b_pend > 0:
                    saw_b_pending_in_wait_wr = True
                if done:
                    # Must have b_pending == 0 and wr_done == 1 at the EXACT cycle status.done rises!
                    self.assertEqual(b_pend, 0)
                    self.assertEqual(int((yield top.dma.wr_done)), 1)
                    self.assertEqual(int((yield eng.wr_data_skid.empty)), 1)
                    break
                yield
            else:
                raise AssertionError("Direct-CSR GEMM timed out")
            self.assertTrue(saw_b_pending_in_wait_wr)

        run_simulation(top, [tb(), slave()])
        y_got = np.frombuffer(mem[0x3000 : 0x3000 + tm * tn], dtype=np.int8).reshape(tm, tn)
        np.testing.assert_array_equal(y_got, y_ref)

    def test_05_barriers_nop_fence_set_base_irq_fence_and_bresp_abort_recovery(self):
        """Verify OP_NOP_FENCE(0/1), OP_SET_BASE, IRQ_FENCE, late BRESP!=0, and cmdq_abort recovery."""
        cfg = self._small_cfg(HWFeature.CORE_BASE)
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        rng = np.random.default_rng(202705)

        mem = bytearray(0x10000)
        x = rng.integers(-64, 64, size=(tm, tk), dtype=np.int8)
        w = rng.integers(-32, 32, size=(tn, tk), dtype=np.int8)
        bias = rng.integers(-500, 500, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.005, 0.02, size=(tn,)))
        y_ref = requantize_int32(x.astype(np.int32) @ w.astype(np.int32).T, bias[None, :], mult[None, :], shift[None, :], zp_out=0)

        mem[0x0400 : 0x0400 + x.nbytes] = x.tobytes()
        mem[0x1000 : 0x1000 + len(pack_tile_weights(w, sk))] = pack_tile_weights(w, sk)
        epi_b = pack_epilogue_table(bias, mult, shift)
        mem[0x2000 : 0x2000 + len(epi_b)] = epi_b

        # Sub-test A: GEMM(no fence) -> OP_NOP_FENCE(irq=0) -> GEMM(no fence) -> OP_SET_BASE(space=1, 0x4000)
        #             -> GEMM(out_space=1, out_base=0x0, irq_fence=1) -> OP_NOP_FENCE(irq=1)
        ring_off = 0x8000
        descs = [
            _make_gemm_desc(
                in_base=0x0400, weight_base=0x1000, epi_base=0x2000, out_base=0x3000,
                in_row_stride=tk, out_row_stride=tn, k_len=tk, reuse_epi=0, irq_fence=0,
            ),
            hwd.pack_hwd_bytes(hwd.make_nop_fence_words(irq_fence=0)),
            _make_gemm_desc(
                in_base=0x0400, weight_base=0x1000, epi_base=0x2000, out_base=0x3200,
                in_row_stride=tk, out_row_stride=tn, k_len=tk, reuse_epi=1, irq_fence=0,
            ),
            hwd.pack_hwd_bytes(hwd.make_set_base_words(1, 0x4000, irq_fence=0)),
            _make_gemm_desc(
                in_base=0x0400, weight_base=0x1000, epi_base=0x2000, out_base=0x0000,
                in_row_stride=tk, out_row_stride=tn, k_len=tk, reuse_epi=1, irq_fence=1, out_space=1,
            ),
            hwd.pack_hwd_bytes(hwd.make_nop_fence_words(irq_fence=1)),
        ]
        for idx, d in enumerate(descs):
            mem[ring_off + idx * 64 : ring_off + (idx + 1) * 64] = d

        top = _AXI4EngineTop(cfg, num_slots=3, prefetch_depth=2)
        slave = _make_axi_slave(top, mem, read_latency=4, write_b_latency=25)
        checks = {"set_base_bpend": None, "fence_bpends": [], "nop0_retired_bpend": None}

        @passive
        def mon():
            prev_rptr = 0
            while True:
                if int((yield top.engine.cmd_ring.op_set_base_we)):
                    checks["set_base_bpend"] = int((yield top.dma.backend.b_pending))
                if int((yield top.engine.cmd_ring.fence_done_pulse)):
                    checks["fence_bpends"].append(int((yield top.dma.backend.b_pending)))
                cur_rptr = int((yield top.engine.cmd_ring.rptr))
                if prev_rptr == 1 and cur_rptr == 2:
                    # Descriptor 1 was OP_NOP_FENCE(irq_fence=0): must have drained all writes!
                    checks["nop0_retired_bpend"] = int((yield top.dma.backend.b_pending))
                prev_rptr = cur_rptr
                yield

        def tb_barriers():
            yield top.engine.cmdq_ring_base_i.eq(ring_off)
            yield top.engine.cmdq_ring_order_i.eq(6)
            yield top.engine.cmdq_wptr_i.eq(len(descs))
            yield
            for _ in range(1500):
                if int((yield top.engine.cmdq_rptr_o)) == len(descs) and int((yield top.engine.cmdq_idle_o)) == 1:
                    break
                self.assertEqual(int((yield top.engine.cmdq_err_o)), 0)
                yield
            else:
                raise AssertionError("Barrier stream timed out")
            self.assertEqual(int((yield top.engine.cmdq_completed_seq_o)), 2)

        run_simulation(top, [tb_barriers(), slave(), mon()])
        self.assertEqual(checks["nop0_retired_bpend"], 0)
        self.assertEqual(checks["set_base_bpend"], 0)
        self.assertEqual(checks["fence_bpends"], [0, 0])
        for out_a in (0x3000, 0x3200, 0x4000):
            np.testing.assert_array_equal(
                np.frombuffer(mem[out_a : out_a + tm * tn], dtype=np.int8).reshape(tm, tn), y_ref
            )

        # Sub-test B: Late BRESP != 0 on tile 0 while tile 1 is executing -> clean err_halt + recovery!
        mem2 = bytearray(mem)
        for idx in range(2):
            mem2[ring_off + idx * 64 : ring_off + (idx + 1) * 64] = _make_gemm_desc(
                in_base=0x0400, weight_base=0x1000, epi_base=0x2000, out_base=0x5000 + idx * 0x200,
                in_row_stride=tk, out_row_stride=tn, k_len=tk, reuse_epi=0 if idx == 0 else 1,
                irq_fence=1 if idx == 1 else 0,
            )
        top2 = _AXI4EngineTop(cfg, num_slots=3, prefetch_depth=2)
        slave2 = _make_axi_slave(top2, mem2, read_latency=4, write_b_latency=30, inject_bresp_err_on_aw=0)

        def tb_bresp():
            yield top2.engine.cmdq_ring_base_i.eq(ring_off)
            yield top2.engine.cmdq_ring_order_i.eq(6)
            yield top2.engine.cmdq_wptr_i.eq(2)
            yield
            for _ in range(800):
                if int((yield top2.engine.irq_status.fields.err_halt)) == 1:
                    break
                yield
            else:
                raise AssertionError("Late BRESP!=0 did not raise err_halt")
            self.assertEqual(int((yield top2.engine.cmdq_dma_err_o)), 1)
            self.assertEqual(int((yield top2.dma.draining)), 0)
            self.assertEqual(int((yield top2.dma.backend.b_pending)), 0)
            self.assertEqual(int((yield top2.engine.wr_data_skid.empty)), 1)

            # Abort + soft_reset and re-run cleanly (AW #1+ have resp=0).
            yield top2.engine.cmdq_abort_i.eq(1)
            yield top2.engine.ctrl.fields.soft_reset.eq(1)
            yield top2.engine.cmdq_wptr_i.eq(0)
            yield
            yield top2.engine.cmdq_abort_i.eq(0)
            yield top2.engine.ctrl.fields.soft_reset.eq(0)
            yield
            self.assertEqual(int((yield top2.engine.cmdq_idle_o)), 1)

            yield top2.engine.cmdq_wptr_i.eq(2)
            yield
            for _ in range(1200):
                if int((yield top2.engine.cmdq_rptr_o)) == 2 and int((yield top2.engine.cmdq_idle_o)) == 1:
                    break
                self.assertEqual(int((yield top2.engine.cmdq_err_o)), 0)
                yield
            else:
                raise AssertionError("Post-BRESP recovery timed out")

        run_simulation(top2, [tb_bresp(), slave2()])
        for idx in range(2):
            off = 0x5000 + idx * 0x200
            np.testing.assert_array_equal(
                np.frombuffer(mem2[off : off + tm * tn], dtype=np.int8).reshape(tm, tn), y_ref
            )

        # Sub-test C: Mid-stream cmdq_abort + soft_reset drains cleanly and recovers 0-ULP!
        mem3 = bytearray(mem2)
        top3 = _AXI4EngineTop(cfg, num_slots=3, prefetch_depth=2)
        trace3: dict[str, Any] = {}
        slave3 = _make_axi_slave(top3, mem3, read_latency=4, write_b_latency=30, trace=trace3)

        def tb_abort():
            yield top3.engine.cmdq_ring_base_i.eq(ring_off)
            yield top3.engine.cmdq_ring_order_i.eq(6)
            yield top3.engine.cmdq_wptr_i.eq(2)
            yield
            # Wait until tile 0 has handed off its write (b_pending > 0) and tile 1 starts.
            for _ in range(400):
                if int((yield top3.dma.backend.b_pending)) > 0:
                    break
                yield
            else:
                raise AssertionError("Never reached pending write state before abort")
            yield top3.engine.cmdq_abort_i.eq(1)
            yield top3.engine.ctrl.fields.soft_reset.eq(1)
            yield top3.engine.cmdq_wptr_i.eq(0)
            yield
            yield top3.engine.cmdq_abort_i.eq(0)
            yield top3.engine.ctrl.fields.soft_reset.eq(0)
            for _ in range(200):
                if int((yield top3.dma.draining)) == 0 and int((yield top3.engine.cmdq_idle_o)) == 1:
                    break
                yield
            else:
                raise AssertionError("DMA/CommandRing did not finish draining after abort")
            self.assertEqual(int((yield top3.dma.backend.b_pending)), 0)
            self.assertEqual(int((yield top3.engine.wr_data_skid.empty)), 1)

            # Re-submit cleanly and verify 0-ULP!
            yield top3.engine.cmdq_wptr_i.eq(2)
            yield
            for _ in range(1200):
                if int((yield top3.engine.cmdq_rptr_o)) == 2 and int((yield top3.engine.cmdq_idle_o)) == 1:
                    break
                self.assertEqual(int((yield top3.engine.cmdq_err_o)), 0)
                yield
            else:
                raise AssertionError("Post-abort recovery timed out")

        run_simulation(top3, [tb_abort(), slave3()])
        for idx in range(2):
            off = 0x5000 + idx * 0x200
            np.testing.assert_array_equal(
                np.frombuffer(mem3[off : off + tm * tn], dtype=np.int8).reshape(tm, tn), y_ref
            )


# 2. Part 2: Multi-K Contiguous Weight & Contiguous ACT Prefetch Coalescing ------------------------

class TestPhase2MultiKCoalescing(unittest.TestCase):
    def _run_gemm_case(
        self,
        *,
        cfg: HardwareConfig,
        num_slots: int,
        prefetch_depth: int,
        coalesce_multi_k: bool,
        m_valid: int,
        k_tiles: int,
        tile_blocked_in: bool = False,
        w_dtype: DType = DType.INT8,
        group_size: int = 0,
        read_latency: int = 10,
        seed: int = 100,
    ) -> dict[str, Any]:
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        k_len = k_tiles * tk
        rng = np.random.default_rng(seed)

        in_stride = tk if tile_blocked_in else (k_len + tk)
        out_stride = tn + tk

        if tile_blocked_in:
            x_blk = rng.integers(-64, 64, size=(k_tiles, tm, tk), dtype=np.int8)
            x_logical = np.concatenate([x_blk[kt] for kt in range(k_tiles)], axis=1)
            x_bytes = x_blk.tobytes()
        else:
            x_full = rng.integers(-64, 64, size=(tm + 1, in_stride), dtype=np.int8)
            x_logical = x_full[:tm, :k_len]
            x_bytes = x_full.tobytes()

        is_4b = w_dtype in (DType.INT4, DType.UINT4)
        is_u4 = w_dtype == DType.UINT4
        if is_4b:
            w_raw = (
                rng.integers(0, 16, size=(tn, k_len), dtype=np.uint8)
                if is_u4
                else rng.integers(-8, 8, size=(tn, k_len), dtype=np.int8)
            )
            if group_size > 0:
                n_grps = k_len // group_size
                g_mult = rng.integers(1, 200, size=(tn, n_grps), dtype=np.uint16)
                g_wzp = rng.integers(-6, 6, size=(tn, n_grps), dtype=np.int8)
                w_bytes = _pack_w4_ntile_weights(
                    w_raw, cfg, is_uint4=is_u4, group_size=group_size, g_mult=g_mult, g_wzp=g_wzp
                )
                acc_ref = np.zeros((m_valid, tn), dtype=np.int32)
                for g in range(n_grps):
                    k0, k1 = g * group_size, (g + 1) * group_size
                    w_s = (w_raw[:, k0:k1].astype(np.int32) - 8) if is_u4 else w_raw[:, k0:k1].astype(np.int32)
                    dot_g = x_logical[:m_valid, k0:k1].astype(np.int32) @ (w_s - g_wzp[:, g : g + 1]).T
                    acc_ref += dot_g * g_mult[:, g][None, :].astype(np.int32)
                grp_shift = int(group_size // tk).bit_length() - 1
            else:
                w_bytes = _pack_w4_ntile_weights(w_raw, cfg, is_uint4=is_u4, group_size=0)
                w_s = (w_raw.astype(np.int32) - 8) if is_u4 else w_raw.astype(np.int32)
                acc_ref = x_logical[:m_valid, :k_len].astype(np.int32) @ w_s.T
                grp_shift = 0
        else:
            w_raw = rng.integers(-64, 64, size=(tn, k_len), dtype=np.int8)
            w_bytes = pack_tile_weights(w_raw, sk)
            acc_ref = x_logical[:m_valid, :k_len].astype(np.int32) @ w_raw.astype(np.int32).T
            grp_shift = 0

        bias = rng.integers(-2000, 2000, size=(tn,), dtype=np.int32)
        scale_hi = 0.0002 if group_size > 0 else 0.015
        mult, shift = quantize_multiplier(rng.uniform(scale_hi * 0.2, scale_hi, size=(tn,)))
        y_ref = requantize_int32(
            acc_ref, bias[None, :], mult[None, :], shift[None, :], zp_out=-5, clamp_min=-128, clamp_max=127
        )
        epi_bytes = pack_epilogue_table(bias, mult, shift)
        dma_bytes = cfg.dma_bus_width // 8
        epi_bytes += b"\x00" * (align_up(len(epi_bytes), dma_bytes) - len(epi_bytes))

        mem = bytearray(0x40000)
        act_off = 0x01000
        w_off = 0x10000
        epi_off = 0x20000
        out_off = 0x28000
        sentinel = np.full((tm + 1, out_stride), 0x5A, dtype=np.int8)

        mem[act_off : act_off + len(x_bytes)] = x_bytes
        mem[w_off : w_off + len(w_bytes)] = w_bytes
        mem[epi_off : epi_off + len(epi_bytes)] = epi_bytes
        mem[out_off : out_off + sentinel.nbytes] = sentinel.tobytes()

        top = _AXI4EngineTop(
            cfg,
            num_slots=num_slots,
            prefetch_depth=prefetch_depth,
            coalesce_multi_k=coalesce_multi_k,
        )
        trace: dict[str, Any] = {}
        slave = _make_axi_slave(top, mem, read_latency=read_latency, write_b_latency=4, trace=trace)
        eng = top.engine
        obs = {
            "first_compute_cyc": None,
            "pf_done_cyc": None,
            "slot_ready_pulses": 0,
            "perf_cycles": 0,
        }

        @passive
        def mon():
            cyc = 0
            while True:
                if obs["first_compute_cyc"] is None and int((yield top.p_compute)):
                    obs["first_compute_cyc"] = cyc
                if int((yield eng.k_prefetch.slot_ready_en)):
                    obs["slot_ready_pulses"] += 1
                if int((yield eng.k_prefetch.done_pulse)):
                    obs["pf_done_cyc"] = cyc
                cyc += 1
                yield

        def tb():
            yield eng.in_base.storage.eq(act_off)
            yield eng.weight_base.storage.eq(w_off)
            yield eng.epi_base.storage.eq(epi_off)
            yield eng.out_base.storage.eq(out_off)
            yield eng.in_row_stride.storage.eq(in_stride)
            yield eng.out_row_stride.storage.eq(out_stride)
            yield eng.k_len.storage.eq(k_len)
            yield eng.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
            yield eng.flags.fields.accum_init.eq(1)
            yield eng.flags.fields.accum_out.eq(1)
            yield eng.flags.fields.per_channel.eq(1)
            yield eng.flags.fields.in_dtype.eq(int(DType.INT8))
            yield eng.flags.fields.w_dtype.eq(int(w_dtype))
            yield eng.flags.fields.out_dtype.eq(int(DType.INT8))
            yield eng.flags.fields.modifier_flag.eq(1 if group_size > 0 else 0)
            yield eng.flags.fields.m_valid.eq(m_valid)
            yield eng.window_cfg.storage.eq((grp_shift & 0xF) << 4)
            yield eng.quant_cfg.fields.out_zp.eq((-5) & 0xFF)
            yield eng.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
            yield eng.quant_cfg.fields.clamp_max.eq(127)
            yield eng.quant_cfg.fields.tile_blocked_in.eq(1 if tile_blocked_in else 0)
            yield
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)

            for _ in range(2500):
                if int((yield eng.status.fields.done)) == 1:
                    break
                yield
            else:
                raise AssertionError("Multi-K GEMM timed out")

            self.assertEqual(int((yield eng.status.fields.dma_err)), 0)
            self.assertEqual(int((yield eng.status.fields.cfg_err)), 0)
            self.assertEqual(int((yield eng.k_prefetch.inflight_kt)), 0)
            self.assertEqual(int((yield eng.k_prefetch.tag_cnt)), 0)
            self.assertEqual(int((yield eng.k_prefetch.tag_err)), 0)
            obs["perf_cycles"] = int((yield eng.perf_cycles.status))

        run_simulation(top, [tb(), slave(), mon()])

        out_arr = np.frombuffer(mem[out_off : out_off + sentinel.nbytes], dtype=np.int8).reshape(
            tm + 1, out_stride
        )
        np.testing.assert_array_equal(out_arr[:m_valid, :tn], y_ref)
        self.assertTrue(np.all(out_arr[m_valid:, :] == 0x5A))
        self.assertTrue(np.all(out_arr[:m_valid, tn:] == 0x5A))
        self.assertEqual(obs["slot_ready_pulses"], k_tiles)

        ar_act = [tx for tx in trace["ar_log"] if act_off <= tx["addr"] < w_off]
        ar_w = [tx for tx in trace["ar_log"] if w_off <= tx["addr"] < epi_off]
        return {
            "ar_total": len(trace["ar_log"]),
            "ar_act": len(ar_act),
            "ar_w": len(ar_w),
            "perf_cycles": obs["perf_cycles"],
            "first_compute_cyc": obs["first_compute_cyc"],
            "pf_done_cyc": obs["pf_done_cyc"],
        }

    def test_01_multik_int8_decode_rowmajor_blocked_and_partial_tail(self):
        """Verify 0-ULP + AR reduction across M=1 Decode, row-major, full TILE_BLOCKED_IN, and partial tail."""
        cfg = HardwareConfig(
            tile_m=4, tile_n=8, tile_k=8, simd_k=4, lanes_n=4,
            dma_bus_width=64, phys_addr_width=32, features=HWFeature.CORE_BASE,
        )
        cases = [
            ("decode_m1_s4p4",          4, 4, 1, 6, False, True),
            ("rowmajor_m3_s3p3",        3, 3, 3, 5, False, False),
            ("blocked_full_m4_s4p4",    4, 4, 4, 6, True,  True),
            ("blocked_partial_m3_s4p4", 4, 4, 3, 5, True,  False),
            ("blocked_partial_m1_s4p4", 4, 4, 1, 4, True,  False),
        ]
        for label, slots, pf, m_val, k_tiles, blk, expect_act_coalesce in cases:
            with self.subTest(case=label):
                r_off = self._run_gemm_case(
                    cfg=cfg, num_slots=slots, prefetch_depth=pf, coalesce_multi_k=False,
                    m_valid=m_val, k_tiles=k_tiles, tile_blocked_in=blk, seed=300 + m_val + k_tiles,
                )
                r_on = self._run_gemm_case(
                    cfg=cfg, num_slots=slots, prefetch_depth=pf, coalesce_multi_k=True,
                    m_valid=m_val, k_tiles=k_tiles, tile_blocked_in=blk, seed=300 + m_val + k_tiles,
                )
                # Weight AR count must strictly drop!
                self.assertLess(r_on["ar_w"], r_off["ar_w"], f"{label}: expected fewer W ARs")
                if expect_act_coalesce:
                    self.assertLess(r_on["ar_act"], r_off["ar_act"], f"{label}: expected fewer ACT ARs")
                else:
                    self.assertEqual(r_on["ar_act"], r_off["ar_act"], f"{label}: non-contiguous ACT must stay per-K")
                # Streaming slot_ready_en: K-tile 0 enters COMPUTE BEFORE the coalesced W burst completes!
                self.assertIsNotNone(r_on["first_compute_cyc"])
                self.assertIsNotNone(r_on["pf_done_cyc"])
                self.assertLess(r_on["first_compute_cyc"], r_on["pf_done_cyc"])

    def test_02_multik_w4a8_per_channel_and_group_quant(self):
        """W4A8 per-channel + GROUP_QUANT (g=tk, 2*tk, 4*tk) across M=1/partial/full & 32x32x32@256b."""
        cfg8 = HardwareConfig(
            tile_m=4, tile_n=8, tile_k=8, simd_k=4, lanes_n=4,
            dma_bus_width=64, phys_addr_width=32, features=HWFeature.CORE_BASE | HWFeature.LOWBIT,
        )
        self.assertTrue(is_w4_double_k(cfg8))
        cases8 = [
            ("w4_i4_pc_m1_s4p4",      4, 4, 1, 4, False, DType.INT4,   0),
            ("w4_u4_pc_m1_s3p3",      3, 3, 1, 5, False, DType.UINT4,  0),
            ("w4_i4_g8_m1_s4p4",      4, 4, 1, 4, False, DType.INT4,   8),
            ("w4_u4_g16_m1_s4p4",     4, 4, 1, 6, False, DType.UINT4, 16),
            ("w4_i4_g32_m1_s4p4",     4, 4, 1, 8, False, DType.INT4,  32),
            ("w4_i4_g8_m4_blk_s4p4",  4, 4, 4, 4, True,  DType.INT4,   8),
            ("w4_i4_g16_m3_blk_s4p4", 4, 4, 3, 4, True,  DType.INT4,  16),
            ("w4_i4_g8_m4_rm_s4p4",   4, 4, 4, 4, False, DType.INT4,   8),
        ]
        for idx, (label, slots, pf, m_val, k_tiles, blk, wdt, gsz) in enumerate(cases8):
            with self.subTest(case=label):
                r_off = self._run_gemm_case(
                    cfg=cfg8, num_slots=slots, prefetch_depth=pf, coalesce_multi_k=False,
                    m_valid=m_val, k_tiles=k_tiles, tile_blocked_in=blk, w_dtype=wdt,
                    group_size=gsz, read_latency=10, seed=500 + idx,
                )
                r_on = self._run_gemm_case(
                    cfg=cfg8, num_slots=slots, prefetch_depth=pf, coalesce_multi_k=True,
                    m_valid=m_val, k_tiles=k_tiles, tile_blocked_in=blk, w_dtype=wdt,
                    group_size=gsz, read_latency=10, seed=500 + idx,
                )
                self.assertLess(r_on["ar_w"], r_off["ar_w"], f"{label}: W AR count did not drop")
                if k_tiles == 4 and slots == 4 and pf == 4:
                    self.assertEqual(r_on["ar_w"], 1, f"{label}: expected 1 coalesced W AR for 4 K-tiles")
                if (not blk and m_val == 1) or (blk and m_val == cfg8.tile_m):
                    self.assertLess(r_on["ar_act"], r_off["ar_act"], f"{label}: ACT AR count did not drop")
                self.assertLess(r_on["first_compute_cyc"], r_on["pf_done_cyc"])

        # Real 32x32x32 @ 256-bit W4A8 g=32 M=1 Decode probe (4 K-tiles -> 1 ACT AR + 1 W AR).
        cfg32 = HardwareConfig(
            tile_m=32, tile_n=32, tile_k=32, simd_k=16, lanes_n=16,
            dma_bus_width=256, phys_addr_width=32, features=HWFeature.CORE_BASE | HWFeature.LOWBIT,
        )
        self.assertTrue(is_w4_double_k(cfg32))
        r_32 = self._run_gemm_case(
            cfg=cfg32, num_slots=4, prefetch_depth=4, coalesce_multi_k=True,
            m_valid=1, k_tiles=4, tile_blocked_in=False, w_dtype=DType.INT4,
            group_size=32, read_latency=10, seed=600,
        )
        self.assertEqual(r_32["ar_w"], 1)
        self.assertEqual(r_32["ar_act"], 1)
        self.assertLess(r_32["first_compute_cyc"], r_32["pf_done_cyc"])


# 3. Part 3: CommandRing >36-Descriptor Background Refill via TileEngine.engine_rd_idle ------------

class TestPhase2CommandRingEngineRdIdleRefill(unittest.TestCase):
    def test_cmdring_36desc_background_refill_overlaps_tile_compute(self):
        """36-descriptor stream (ring_depth=32) through full TileEngine+TensorDMAAXI triggers background refill."""
        cfg = HardwareConfig(
            tile_m=4, tile_n=8, tile_k=8, simd_k=4, lanes_n=4,
            dma_bus_width=64, phys_addr_width=32, features=HWFeature.CORE_BASE,
        )
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        ring_depth = 32
        total_descs = 36
        rng = np.random.default_rng(202736)

        mem = bytearray(0x20000)
        act_off = 0x01000
        w_off = 0x04000
        epi_off = 0x05000
        out_off = 0x08000
        ring_off = 0x10000

        x = rng.integers(-32, 32, size=(tm, tk), dtype=np.int8)
        w = rng.integers(-16, 16, size=(tn, tk), dtype=np.int8)
        bias = rng.integers(-256, 256, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(np.full((tn,), 0.02, dtype=np.float64))
        y_ref = requantize_int32(
            x.astype(np.int32) @ w.astype(np.int32).T, bias[None, :], mult[None, :], shift[None, :], zp_out=0
        )

        mem[act_off : act_off + x.nbytes] = x.tobytes()
        mem[w_off : w_off + len(pack_tile_weights(w, sk))] = pack_tile_weights(w, sk)
        epi_b = pack_epilogue_table(bias, mult, shift)
        mem[epi_off : epi_off + len(epi_b)] = epi_b

        # Layout of 36 descriptors:
        #   - 0..15:  16 OP_NOP_FENCE(irq=0) -> drains desc_level to <= 16 (low watermark!)
        #   - 16..18: 3 GEMM tiles -> during tile 16's compute tail (`engine_rd_idle == 1`),
        #             CommandRing background-refills descriptors 32..35!
        #   - 19..34: 16 OP_NOP_FENCE(irq=0) -> advances quickly past descriptor 32 boundary
        #   - 35:     final GEMM tile (fetched by background refill!) with irq_fence=1 -> proves 0-ULP!
        nop0 = hwd.pack_hwd_bytes(hwd.make_nop_fence_words(irq_fence=0))
        gemm_slots = [16, 17, 18, 35]
        for idx in range(total_descs):
            if idx in gemm_slots:
                g_i = gemm_slots.index(idx)
                d = _make_gemm_desc(
                    in_base=act_off,
                    weight_base=w_off,
                    epi_base=epi_off,
                    out_base=out_off + g_i * (tm * tn),
                    in_row_stride=tk,
                    out_row_stride=tn,
                    k_len=tk,
                    reuse_epi=0 if g_i == 0 else 1,
                    irq_fence=1 if idx == 35 else 0,
                )
            else:
                d = nop0
            mem[ring_off + idx * 64 : ring_off + (idx + 1) * 64] = d

        top = _AXI4EngineTop(cfg, cmdq_depth=ring_depth, num_slots=2, prefetch_depth=1)
        slave = _make_axi_slave(top, mem, read_latency=10, write_b_latency=16)

        obs = {
            "bg_refill_cycles": 0,
            "saw_engine_rd_idle_high": False,
            "fetch_episodes": 0,
            "refill_started_while_busy": False,
            "empty_ring_refill_starts": 0,
        }

        @passive
        def mon():
            prev_fetch = 0
            while True:
                if int((yield top.engine.cmd_ring.busy)):
                    fetching = int((yield top.engine.cmd_ring.fetching))
                    eng_busy = int((yield top.engine.status.fields.busy))
                    rd_idle = int((yield top.engine.cmd_ring.engine_rd_idle))
                    rptr = int((yield top.engine.cmd_ring.rptr))
                    dlvl = int((yield top.engine.cmd_ring.desc_level))
                    if rd_idle and eng_busy:
                        obs["saw_engine_rd_idle_high"] = True
                    if fetching and eng_busy:
                        obs["bg_refill_cycles"] += 1
                    if fetching and not prev_fetch:
                        obs["fetch_episodes"] += 1
                        if rptr > 0:
                            if eng_busy and dlvl > 0:
                                obs["refill_started_while_busy"] = True
                            if dlvl == 0:
                                obs["empty_ring_refill_starts"] += 1
                    prev_fetch = fetching
                else:
                    prev_fetch = 0
                yield

        def tb():
            yield top.engine.cmdq_ring_base_i.eq(ring_off)
            yield top.engine.cmdq_ring_order_i.eq(6)  # 64-entry external ring
            yield top.engine.cmdq_wptr_i.eq(total_descs)
            yield
            for _ in range(1500):
                if int((yield top.engine.cmdq_rptr_o)) == total_descs and int((yield top.engine.cmdq_idle_o)) == 1:
                    break
                self.assertEqual(int((yield top.engine.cmdq_err_o)), 0)
                yield
            else:
                raise AssertionError("36-descriptor CommandRing stream timed out")
            self.assertEqual(int((yield top.engine.cmdq_completed_seq_o)), 1)

        run_simulation(top, [tb(), slave(), mon()])

        # Verify background refill overlapped with active tile compute and eliminated empty-ring fetch!
        self.assertTrue(obs["saw_engine_rd_idle_high"], "Expected engine_rd_idle == 1 during compute tail")
        self.assertEqual(obs["fetch_episodes"], 2, f"Expected 2 fetch episodes (init + bg refill), got {obs['fetch_episodes']}")
        self.assertTrue(
            obs["refill_started_while_busy"],
            "Expected 2nd fetch episode to trigger in background while TileEngine was busy and desc_level > 0",
        )
        self.assertGreater(
            obs["bg_refill_cycles"], 0,
            "Expected background CommandRing refill overlapped with active TileEngine execution",
        )
        self.assertEqual(
            obs["empty_ring_refill_starts"], 0,
            f"Expected 0 empty-ring boundary fetch starts, got {obs['empty_ring_refill_starts']}",
        )

        # Verify 0-ULP output match across all GEMM tiles (including descriptor #35 from bg refill)!
        for g_i in range(len(gemm_slots)):
            got = np.frombuffer(
                mem[out_off + g_i * (tm * tn) : out_off + (g_i + 1) * (tm * tn)], dtype=np.int8
            ).reshape(tm, tn)
            np.testing.assert_array_equal(got, y_ref)


# 4. Part 4: Elaborated Verilog Audit & RK-XCKU5P engine_prefetch_depth 1..4 Validation ------------

class TestPhase2VerilogAuditAndTargetUnlock(unittest.TestCase):
    def test_01_elaborated_verilog_4slot_4prefetch_sync_bram_and_no_comb_loops(self):
        cfg = HardwareConfig(
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
            dma_bus_width=128, features=HWFeature.FULL, small_ram_style="block",
        )
        dut = TileEngine(cfg, num_slots=4, prefetch_depth=4, coalesce_multi_k=True)
        v_src = str(migen_verilog.convert(dut, name="tile_engine_p2_4x4"))

        rams = _audit_verilog_sync_read_rams(v_src)
        block_rams = [r for r in rams if r["style"] == "block"]
        self.assertGreater(len(block_rams), 0)
        for r in block_rams:
            self.assertEqual(r["async_assign_reads"], [], f"Async assign read on {r['name']}")
            self.assertEqual(r["comb_reads"], 0, f"Comb read on {r['name']}")
            self.assertFalse(str(r["name"]).startswith("pf_tag"), f"Tag queue must be pure FFs: {r['name']}")

        for dst, src in (
            ("rd_cmd_valid", "rd_cmd_ready"),
            ("rd_data_ready", "rd_data_valid"),
            ("wr_cmd_valid", "wr_cmd_ready"),
            ("wr_data_valid", "wr_data_ready"),
        ):
            loop = _find_comb_dependency_cycle(v_src, dst, src)
            self.assertEqual(loop, [], f"Combinational {dst} <- {src} loop detected: {loop}")

    def test_02_rk_xcku5p_target_engine_prefetch_depth_1_to_4_validation(self):
        """Verify targets/rk_xcku5p_litenpu_mig_pcie.py CLI accepts 1..4 and rejects > engine_num_slots."""
        # Check --help shows choices {1,2,3,4}.
        help_proc = subprocess.run(
            [sys.executable, str(_MIG_TARGET), "--help"],
            cwd=_REPO_ROOT, env=get_tool_env(), capture_output=True, text=True, check=False,
        )
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        self.assertIn("--engine-prefetch-depth {1,2,3,4}", help_proc.stdout)

        # Negative CLI check: engine_prefetch_depth=4 with engine_num_slots=3 must raise ValueError.
        bad_proc = subprocess.run(
            [
                sys.executable, str(_MIG_TARGET),
                "--engine-num-slots", "3",
                "--engine-prefetch-depth", "4",
            ],
            cwd=_REPO_ROOT, env=get_tool_env(), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("engine_prefetch_depth", bad_proc.stderr)


if __name__ == "__main__":
    unittest.main()
