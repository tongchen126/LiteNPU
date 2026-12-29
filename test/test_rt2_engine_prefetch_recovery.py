#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage RT2 RW-2.2b verification: abort/drain/error/timeout/soft_reset recovery & integrated RW-3.1+RW-3.2+RW-2.2 0-ULP sim."""

from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from migen import *
from migen.fhdl import verilog as migen_verilog

from litenpu.common import (
    AddrSpaceID,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    LayerFlags,
    pack_addr_space_cfg,
    pack_flags_word,
    pack_quant_word,
    quantize_multiplier,
    requantize_int32,
)
from litenpu.compiler import packer
from litenpu.compiler import plan_payload as pp
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.layout_normalize import (
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_EPILOGUE,
    BUFFER_SLOT_INPUT,
    BUFFER_SLOT_OUTPUT,
    BUFFER_SLOT_PARAMS,
    BUFFER_SLOT_WEIGHTS,
    BUFFER_SPACE_IDS,
)
from litenpu.core.engine import TileEngine
from litenpu.frontend.dma import TensorDMA, TensorDMAAXI
from test.harness.axi4_mig_responder import (
    AXI4ResponderConfig,
    AXI_RESP_DECERR,
    AXI_RESP_SLVERR,
    ErrorInjectionRule,
    MigenAXI4MIGResponder,
    SparseByteMemory,
)
from test.harness.mock_plan_runtime import (
    plan_input_tensor_indices,
    plan_output_tensor_indices,
    relocate_templates,
)
from test.test_core_u4 import pack_epilogue_table, pack_tile_weights
from test.test_rt2_engine_prefetch import (
    _audit_verilog_sync_read_rams,
    _find_comb_dependency_cycle,
)


# Strict per-case simulation cycle cap (<= 2000 cycles per bounded micro-sim).
MAX_SIM_CYCLES = 2000


# Integrated Hardware Harness (`TileEngine` + `TensorDMAAXI` / `TensorDMA`) ------------------------

class _EngineAXITop(Module):
    """Real `TileEngine(num_slots, prefetch_depth)` wired to real `TensorDMAAXI` or `TensorDMA`."""

    def __init__(
        self,
        cfg: HardwareConfig,
        *,
        num_slots: int = 3,
        prefetch_depth: int = 2,
        pipelined_issue: bool = True,
        coalesce_contiguous_rows: bool = True,
        use_dma_facade: bool = False,
        fifo_depth: int = 32,
        fifo_ram_style: str = "auto",
    ):
        self.cfg = cfg
        self.submodules.engine = TileEngine(
            cfg,
            num_slots=num_slots,
            prefetch_depth=prefetch_depth,
        )
        if use_dma_facade:
            self.submodules.dma = TensorDMA(
                mode="axi",
                data_width=cfg.dma_bus_width,
                phys_addr_width=cfg.phys_addr_width,
                fifo_depth=fifo_depth,
                fifo_ram_style=fifo_ram_style,
                pipelined_issue=pipelined_issue,
                coalesce_contiguous_rows=coalesce_contiguous_rows,
            )
            self.m_axi = self.dma.m_axi
        else:
            self.submodules.dma = TensorDMAAXI(
                data_width=cfg.dma_bus_width,
                phys_addr_width=cfg.phys_addr_width,
                fifo_depth=fifo_depth,
                fifo_ram_style=fifo_ram_style,
                pipelined_issue=pipelined_issue,
                coalesce_contiguous_rows=coalesce_contiguous_rows,
            )
            self.m_axi = self.dma.m_axi
        self.comb += self.dma.connect_engine(self.engine)


def _set_responder_holds(resp: MigenAXI4MIGResponder, **holds: bool) -> None:
    """Configure dynamic hold gates on `MigenAXI4MIGResponder`."""
    for name, val in holds.items():
        setattr(resp.responder, name, bool(val))


def _make_gemm_fixture(
    cfg: HardwareConfig,
    *,
    k_tiles: int = 4,
    m_valid: int = 4,
    seed: int = 202607,
    contiguous_out: bool = False,
    in_base: int = 0x0400,
    weight_base: int = 0x1800,
    epi_base: int = 0x3800,
    out_base: int = 0x4000,
    sentinel_byte: int = 0x5A,
) -> dict:
    """Create deterministic INT8 GEMM inputs, packed weights, epilogue, and 0-ULP reference."""
    rng = np.random.default_rng(seed)
    tm, tn, tk = int(cfg.tile_m), int(cfg.tile_n), int(cfg.tile_k)
    k_len = int(k_tiles) * tk
    in_stride = k_len
    out_stride = tn if contiguous_out else (tn + 16)

    x_mat = rng.integers(-64, 64, size=(tm, in_stride), dtype=np.int8)
    w_mat = rng.integers(-64, 64, size=(tn, k_len), dtype=np.int8)
    bias = rng.integers(-4000, 4000, size=(tn,), dtype=np.int32)
    mult, shift = quantize_multiplier(rng.uniform(0.001, 0.015, size=(tn,)))
    y_ref = requantize_int32(
        x_mat[:m_valid, :k_len].astype(np.int32) @ w_mat.astype(np.int32).T,
        bias[None, :],
        mult[None, :],
        shift[None, :],
        zp_out=-6,
        clamp_min=-128,
        clamp_max=127,
    )

    w_bytes = pack_tile_weights(w_mat, cfg.simd_k)
    epi_bytes = pack_epilogue_table(bias, mult, shift)
    out_bytes_total = tm * out_stride

    mem = SparseByteMemory(default_byte=sentinel_byte)
    mem.write_bytes(in_base, x_mat.tobytes())
    mem.write_bytes(weight_base, w_bytes)
    mem.write_bytes(epi_base, epi_bytes)
    mem.write_bytes(out_base, bytes([sentinel_byte]) * out_bytes_total)

    return {
        "mem": mem,
        "x_mat": x_mat,
        "w_mat": w_mat,
        "y_ref": y_ref,
        "m_valid": m_valid,
        "k_len": k_len,
        "in_base": in_base,
        "weight_base": weight_base,
        "epi_base": epi_base,
        "out_base": out_base,
        "in_stride": in_stride,
        "out_stride": out_stride,
        "out_bytes_total": out_bytes_total,
        "sentinel_byte": sentinel_byte,
    }


def _program_dense_gemm_csrs(eng: TileEngine, fix: dict, *, out_base: int | None = None, reuse_epi: int = 0):
    """Program `TileEngine` CSR storage for a dense INT8 GEMM fixture."""
    yield eng.in_base.storage.eq(fix["in_base"])
    yield eng.weight_base.storage.eq(fix["weight_base"])
    yield eng.epi_base.storage.eq(fix["epi_base"])
    yield eng.out_base.storage.eq(fix["out_base"] if out_base is None else out_base)
    yield eng.in_row_stride.storage.eq(fix["in_stride"])
    yield eng.out_row_stride.storage.eq(fix["out_stride"])
    yield eng.k_len.storage.eq(fix["k_len"])
    yield eng.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
    yield eng.flags.fields.accum_init.eq(1)
    yield eng.flags.fields.accum_out.eq(1)
    yield eng.flags.fields.per_channel.eq(1)
    yield eng.flags.fields.in_dtype.eq(int(DType.INT8))
    yield eng.flags.fields.w_dtype.eq(int(DType.INT8))
    yield eng.flags.fields.out_dtype.eq(int(DType.INT8))
    yield eng.flags.fields.m_valid.eq(fix["m_valid"])
    yield eng.flags.fields.spatial_im2col.eq(0)
    yield eng.flags.fields.fused_lut.eq(0)
    yield eng.flags.fields.asym_w_zp.eq(0)
    yield eng.flags.fields.modifier_flag.eq(0)
    yield eng.quant_cfg.fields.out_zp.eq((-6) & 0xFF)
    yield eng.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
    yield eng.quant_cfg.fields.clamp_max.eq(127)
    yield eng.quant_cfg.fields.reuse_epi.eq(reuse_epi)
    yield eng.quant_cfg.fields.tile_blocked_in.eq(0)
    yield eng.addr_space_cfg.storage.eq(0)
    yield


def _program_copy2d_csrs(
    eng: TileEngine,
    *,
    in_base: int,
    out_base: int,
    row_bytes: int,
    num_rows: int,
    in_stride: int | None = None,
    out_stride: int | None = None,
):
    """Program `TileEngine` CSR storage for a non-GEMM `DMA_2D_OP` `COPY_2D` tile."""
    yield eng.in_base.storage.eq(in_base)
    yield eng.out_base.storage.eq(out_base)
    yield eng.in_row_stride.storage.eq(row_bytes if in_stride is None else in_stride)
    yield eng.out_row_stride.storage.eq(row_bytes if out_stride is None else out_stride)
    yield eng.k_len.storage.eq(row_bytes)
    yield eng.spatial_cfg.storage.eq(num_rows)
    yield eng.window_cfg.storage.eq(int(DMAOpSubMode.COPY_2D))
    yield eng.flags.fields.op_mode.eq(int(HWOpMode.DMA_2D_OP))
    yield eng.flags.fields.spatial_im2col.eq(0)
    yield eng.flags.fields.m_valid.eq(num_rows)
    yield eng.addr_space_cfg.storage.eq(0)
    yield


def _assert_engine_and_dma_clean(tc: unittest.TestCase, top: _EngineAXITop):
    """Verify zero leaked prefetch tags, zero allocated/ready slots, empty skid, and idle DMA."""
    eng = top.engine
    dma = top.dma
    tc.assertEqual(int((yield eng.status.fields.busy)), 0)
    tc.assertEqual(int((yield eng.wr_data_skid.empty)), 1)
    tc.assertEqual(int((yield eng.rd_cmd.valid)), 0)
    tc.assertEqual(int((yield eng.wr_cmd.valid)), 0)
    tc.assertEqual(int((yield eng.wr_data.valid)), 0)
    if eng.enable_k_prefetch:
        tc.assertEqual(int((yield eng.k_prefetch.running)), 0)
        tc.assertEqual(int((yield eng.k_prefetch.idle)), 1)
        tc.assertEqual(int((yield eng.k_prefetch.inflight_kt)), 0)
        tc.assertEqual(int((yield eng.k_prefetch.tag_cnt)), 0)
        tc.assertEqual(int((yield eng.k_prefetch.tag_err)), 0)
    for s in range(eng.num_slots):
        tc.assertEqual(int((yield eng.slot_tracker.slot_allocated[s])), 0)
        tc.assertEqual(int((yield eng.slot_tracker.slot_ready[s])), 0)
    tc.assertEqual(int((yield dma.draining)), 0)
    tc.assertEqual(int((yield dma.rd_inflight_beats)), 0)
    tc.assertEqual(int((yield dma.b_pending)), 0)
    tc.assertEqual(int((yield dma.wr_done)), 1)
    if hasattr(dma, "rd_idle"):
        tc.assertEqual(int((yield dma.rd_idle)), 1)


def _kick_and_wait_done(top: _EngineAXITop, *, max_cycles: int = 800) -> dict:
    """Pulse `ctrl.start` and wait for `status.done == 1` and `status.busy == 0`."""
    eng = top.engine
    yield eng.ctrl.fields.start.eq(1)
    yield
    yield eng.ctrl.fields.start.eq(0)
    yield

    max_inflight = 0
    max_tags = 0
    pf_ever_ran = False
    for cyc in range(max_cycles):
        if eng.enable_k_prefetch:
            if int((yield eng.k_prefetch.running)):
                pf_ever_ran = True
            max_inflight = max(max_inflight, int((yield eng.k_prefetch.inflight_kt)))
            max_tags = max(max_tags, int((yield eng.k_prefetch.tag_cnt)))
        if int((yield eng.status.fields.done)) and not int((yield eng.status.fields.busy)):
            return {
                "wait_cycles": cyc,
                "perf_cycles": int((yield eng.perf_cycles.status)),
                "dma_err": int((yield eng.status.fields.dma_err)),
                "cfg_err": int((yield eng.status.fields.cfg_err)),
                "dma_timeout": int((yield eng.status.fields.dma_timeout)),
                "err_halt_irq": int((yield eng.irq_status.fields.err_halt)),
                "max_inflight_kt": max_inflight,
                "max_tag_cnt": max_tags,
                "pf_ever_ran": pf_ever_ran,
            }
        yield
    raise AssertionError(
        f"TileEngine did not settle within {max_cycles} cycles "
        f"(busy={int((yield eng.status.fields.busy))}, done={int((yield eng.status.fields.done))}, "
        f"draining={int((yield top.dma.draining))}, rd_inf={int((yield top.dma.rd_inflight_beats))}, "
        f"b_pend={int((yield top.dma.b_pending))})"
    )


def _pulse_soft_reset(eng: TileEngine):
    yield eng.ctrl.fields.soft_reset.eq(1)
    yield
    yield eng.ctrl.fields.soft_reset.eq(0)
    yield


def _assert_gemm_output_0ulp(tc: unittest.TestCase, mem: SparseByteMemory, fix: dict, *, out_base: int | None = None):
    base = fix["out_base"] if out_base is None else out_base
    raw = mem.read_bytes(base, fix["out_bytes_total"])
    tn = fix["y_ref"].shape[1]
    tm = fix["out_bytes_total"] // fix["out_stride"]
    out_arr = np.frombuffer(raw, dtype=np.int8).reshape(tm, fix["out_stride"])
    np.testing.assert_array_equal(out_arr[: fix["m_valid"], :tn], fix["y_ref"])
    sent = np.int8(fix["sentinel_byte"])
    if fix["m_valid"] < tm:
        tc.assertTrue(np.all(out_arr[fix["m_valid"] :, :] == sent))
    if tn < fix["out_stride"]:
        tc.assertTrue(np.all(out_arr[: fix["m_valid"], tn:] == sent))


# 1. Mid-Prefetch Abort Recovery Tests -------------------------------------------------------------

class TestRW22bMidPrefetchAbortRecovery(unittest.TestCase):
    def _make_cfg(self) -> HardwareConfig:
        return HardwareConfig(
            tile_m=8,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            phys_addr_width=48,
            features=HWFeature.POINTWISE,
        )

    def test_01_mid_prefetch_abort_and_soft_reset_drain_and_0ulp_recovery(self):
        cfg = self._make_cfg()
        for trigger_kind in ("cmdq_abort", "soft_reset"):
            with self.subTest(trigger=trigger_kind):
                fix = _make_gemm_fixture(cfg, k_tiles=4, m_valid=4, seed=1101)
                copy_in = np.arange(3 * 32, dtype=np.uint8).reshape(3, 32)
                fix["mem"].write_bytes(0x6000, copy_in.tobytes())
                fix["mem"].write_bytes(0x6800, b"\x5A" * (3 * 32))

                top = _EngineAXITop(
                    cfg,
                    num_slots=3,
                    prefetch_depth=2,
                    pipelined_issue=True,
                    coalesce_contiguous_rows=True,
                )
                resp_cfg = AXI4ResponderConfig(
                    addr_width=48,
                    mem_addr_bits=31,
                    data_width=128,
                    id_width=1,
                    max_rd_outstanding=8,
                    max_wr_outstanding=4,
                    read_latency=10,
                    write_b_latency=2,
                    max_cycles=MAX_SIM_CYCLES,
                )
                resp = MigenAXI4MIGResponder(
                    top.m_axi, resp_cfg, mem=fix["mem"], abort_sig=top.dma.draining
                )
                eng = top.engine
                dma = top.dma
                stats: dict = {}

                def tb():
                    yield from _program_dense_gemm_csrs(eng, fix)
                    yield eng.ctrl.fields.start.eq(1)
                    yield
                    yield eng.ctrl.fields.start.eq(0)
                    yield

                    # Wait until P=2 prefetch has 2 K-tiles in flight AND R beats are actively returning!
                    for _ in range(300):
                        inf_kt = int((yield eng.k_prefetch.inflight_kt))
                        r_seen = len(resp.responder.r_log)
                        rd_inf = int((yield dma.rd_inflight_beats))
                        if inf_kt == 2 and r_seen >= 1 and rd_inf > 0:
                            break
                        yield
                    else:
                        raise AssertionError("Did not reach mid-prefetch (inflight_kt==2 & returning R beats)")

                    ar_at_abort = len(resp.responder.ar_log)
                    stats["ar_at_abort"] = ar_at_abort
                    stats["rd_inf_at_abort"] = int((yield dma.rd_inflight_beats))

                    if trigger_kind == "cmdq_abort":
                        yield eng.cmdq_abort_i.eq(1)
                        yield
                        yield eng.cmdq_abort_i.eq(0)
                    else:
                        yield eng.ctrl.fields.soft_reset.eq(1)
                        yield
                        yield eng.ctrl.fields.soft_reset.eq(0)
                    yield

                    # Snapshot AR count once abort/draining is active on the AXI bus:
                    # ZERO further ARs may issue while draining (and far fewer than the 21 ARs of a full 4-K-tile GEMM)!
                    ar_post_abort = len(resp.responder.ar_log)
                    saw_draining = bool(int((yield dma.draining)))
                    for _ in range(250):
                        if int((yield dma.draining)):
                            saw_draining = True
                            self.assertEqual(int((yield eng.status.fields.busy)), 1)
                            self.assertEqual(int((yield eng.status.fields.done)), 0)
                            self.assertEqual(int((yield eng.k_prefetch.running)), 0)
                            self.assertEqual(int((yield eng.k_prefetch.inflight_kt)), 0)
                            self.assertEqual(int((yield eng.k_prefetch.tag_cnt)), 0)
                        if not int((yield eng.status.fields.busy)) and not int((yield dma.draining)):
                            break
                        yield
                    else:
                        raise AssertionError("Mid-prefetch abort drain timeout")

                    self.assertTrue(saw_draining, "Expected dma.draining=1 while in-flight R beats drained")
                    # Zero new ARs issued during drain, and aborted tile stopped well short of all 21 ARs.
                    self.assertEqual(len(resp.responder.ar_log), ar_post_abort)
                    self.assertLessEqual(ar_post_abort, ar_at_abort + 2)
                    self.assertLess(ar_post_abort, 12)
                    self.assertEqual(len(resp.responder.aw_log), 0)
                    self.assertEqual(int((yield eng.status.fields.dma_err)), 0)
                    self.assertEqual(int((yield eng.status.fields.cfg_err)), 0)
                    yield from _assert_engine_and_dma_clean(self, top)

                    # Aborted output region must remain 100% untouched sentinel bytes.
                    self.assertEqual(
                        resp.mem.read_bytes(fix["out_base"], fix["out_bytes_total"]),
                        bytes([fix["sentinel_byte"]]) * fix["out_bytes_total"],
                    )

                    # Very next dense GEMM must run cleanly and produce 0-ULP exact output!
                    yield from _program_dense_gemm_csrs(eng, fix)
                    st_gemm = yield from _kick_and_wait_done(top, max_cycles=900)
                    self.assertEqual(st_gemm["dma_err"], 0)
                    self.assertEqual(st_gemm["cfg_err"], 0)
                    self.assertTrue(st_gemm["pf_ever_ran"])
                    self.assertGreaterEqual(st_gemm["max_inflight_kt"], 2)
                    yield from _assert_engine_and_dma_clean(self, top)

                    # Very next non-GEMM (`DMA_2D_OP` COPY_2D) must also run 0-ULP exact!
                    yield from _program_copy2d_csrs(
                        eng, in_base=0x6000, out_base=0x6800, row_bytes=32, num_rows=3
                    )
                    st_copy = yield from _kick_and_wait_done(top, max_cycles=300)
                    self.assertEqual(st_copy["dma_err"], 0)
                    self.assertEqual(st_copy["cfg_err"], 0)
                    self.assertFalse(st_copy["pf_ever_ran"])
                    yield from _assert_engine_and_dma_clean(self, top)

                run_simulation(top, [tb(), resp.generator()])
                resp.responder.assert_clean_and_drained()
                self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)
                _assert_gemm_output_0ulp(self, resp.mem, fix)
                self.assertEqual(resp.mem.read_bytes(0x6800, 3 * 32), copy_in.tobytes())


# 2. Mid-Writeback Abort (Zero-Strobe W Completion & B Drain) Tests --------------------------------

class TestRW22bMidWritebackAbortZeroStrobe(unittest.TestCase):
    def _make_cfg(self) -> HardwareConfig:
        return HardwareConfig(
            tile_m=8,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            phys_addr_width=48,
            features=HWFeature.CORE_BASE,
        )

    def test_02_mid_writeback_abort_zero_strobe_w_drain_and_0ulp_recovery(self):
        cfg = self._make_cfg()
        # Contiguous output rows (`out_stride == tile_n == 16`, 8 rows -> single coalesced 8-beat AW burst!).
        fix = _make_gemm_fixture(
            cfg, k_tiles=2, m_valid=8, seed=2201, contiguous_out=True, out_base=0x4000
        )

        top = _EngineAXITop(
            cfg,
            num_slots=3,
            prefetch_depth=2,
            pipelined_issue=True,
            coalesce_contiguous_rows=True,
        )
        resp_cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            id_width=1,
            max_rd_outstanding=8,
            max_wr_outstanding=4,
            read_latency=4,
            write_b_latency=3,
            max_cycles=MAX_SIM_CYCLES,
        )
        resp = MigenAXI4MIGResponder(
            top.m_axi, resp_cfg, mem=fix["mem"], abort_sig=top.dma.draining
        )
        _set_responder_holds(resp, hold_b=True)
        eng = top.engine
        dma = top.dma
        abort_w_idx: dict[str, int] = {}

        def tb():
            yield from _program_dense_gemm_csrs(eng, fix)
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)
            yield

            # Wait until coalesced AW burst (8 beats) starts and exactly 2 W beats commit!
            for _ in range(600):
                if len(resp.responder.aw_log) == 1 and len(resp.responder.w_log) == 2:
                    resp.responder.hold_w = True
                    break
                yield
            else:
                raise AssertionError(
                    f"Did not reach mid-writeback (aw={len(resp.responder.aw_log)}, w={len(resp.responder.w_log)})"
                )

            abort_w_idx["committed_before_abort"] = len(resp.responder.w_log)

            # Trigger mid-writeback abort while 6 W beats remain in the committed 8-beat AW burst!
            yield eng.cmdq_abort_i.eq(1)
            yield
            yield eng.cmdq_abort_i.eq(0)
            yield
            self.assertEqual(int((yield dma.draining)), 1)
            self.assertEqual(int((yield eng.status.fields.busy)), 1)
            self.assertEqual(int((yield eng.wr_data_skid.empty)), 1)

            # Release W first: TensorDMAAXI must complete beats 2..7 with WSTRB=0 through WLAST=1!
            resp.responder.hold_w = False
            for _ in range(150):
                yield
                if len(resp.responder.w_log) == 8:
                    break
            else:
                raise AssertionError(f"Zero-strobe W drain stalled at {len(resp.responder.w_log)} beats")

            # B is still held -> must remain draining & busy until B completes!
            self.assertEqual(int((yield dma.draining)), 1)
            self.assertEqual(int((yield dma.b_pending)), 1)
            self.assertEqual(int((yield eng.status.fields.busy)), 1)

            # Release B -> drain finishes completely.
            resp.responder.hold_b = False
            for _ in range(100):
                yield
                if not int((yield dma.draining)) and not int((yield eng.status.fields.busy)):
                    break
            else:
                raise AssertionError("B drain timeout after mid-writeback abort")

            yield from _assert_engine_and_dma_clean(self, top)
            self.assertEqual(len(resp.responder.aw_log), 1)
            self.assertEqual(resp.responder.aw_log[0]["beats"], 8)

            # Verify zero-strobe protection in responder memory: rows 3..7 (bytes 48..127) untouched!
            # (At most beat 2 could have been pre-loaded in w_buf before hold_w took effect.)
            w_first = resp.responder.w_log[:8]
            zero_strb_beats = [w for w in w_first if w["strb"] == 0]
            self.assertGreaterEqual(len(zero_strb_beats), 5, f"Expected >=5 zero-strobe W beats, got {w_first}")
            self.assertEqual(w_first[-1]["last"], 1)
            self.assertEqual(w_first[-1]["strb"], 0)
            first_zero_idx = next(i for i, w in enumerate(w_first) if w["strb"] == 0)
            self.assertTrue(all(w["strb"] == 0 for w in w_first[first_zero_idx:]))
            unwritten_off = first_zero_idx * 16
            self.assertEqual(
                resp.mem.read_bytes(fix["out_base"] + unwritten_off, 128 - unwritten_off),
                bytes([fix["sentinel_byte"]]) * (128 - unwritten_off),
            )

            # Re-seed output buffer and verify next GEMM runs 0-ULP exact!
            resp.mem.write_bytes(fix["out_base"], bytes([fix["sentinel_byte"]]) * fix["out_bytes_total"])
            yield from _program_dense_gemm_csrs(eng, fix)
            st_ok = yield from _kick_and_wait_done(top, max_cycles=700)
            self.assertEqual(st_ok["dma_err"], 0)
            self.assertEqual(st_ok["cfg_err"], 0)
            self.assertTrue(st_ok["pf_ever_ran"])
            yield from _assert_engine_and_dma_clean(self, top)

        run_simulation(top, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)
        _assert_gemm_output_0ulp(self, resp.mem, fix)

    def test_02b_mid_writeback_abort_while_aw_stalled_preserves_awvalid_and_zero_strobes(self):
        cfg = self._make_cfg()
        fix = _make_gemm_fixture(
            cfg, k_tiles=2, m_valid=8, seed=2202, contiguous_out=True, out_base=0x4000
        )
        top = _EngineAXITop(
            cfg,
            num_slots=3,
            prefetch_depth=2,
            pipelined_issue=True,
            coalesce_contiguous_rows=True,
        )
        resp_cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            id_width=1,
            max_rd_outstanding=8,
            max_wr_outstanding=4,
            read_latency=4,
            write_b_latency=2,
            max_cycles=MAX_SIM_CYCLES,
        )
        resp = MigenAXI4MIGResponder(top.m_axi, resp_cfg, mem=fix["mem"])
        _set_responder_holds(resp, hold_aw=True)
        eng = top.engine
        dma = top.dma

        def tb():
            yield from _program_dense_gemm_csrs(eng, fix)
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)
            yield

            # Wait until AWVALID is asserted and stalled by hold_aw.
            for _ in range(600):
                if int((yield top.m_axi.aw.valid)) == 1:
                    break
                yield
            else:
                raise AssertionError("AWVALID never asserted")
            self.assertEqual(int((yield top.m_axi.aw.len)), 7)

            # Abort while AWVALID=1, AWREADY=0: AWVALID MUST stay asserted until AWREADY=1!
            yield eng.cmdq_abort_i.eq(1)
            yield
            yield eng.cmdq_abort_i.eq(0)
            for _ in range(4):
                yield
                self.assertEqual(int((yield dma.draining)), 1)
                self.assertEqual(int((yield top.m_axi.aw.valid)), 1)

            resp.responder.hold_aw = False
            for _ in range(200):
                yield
                if not int((yield dma.draining)) and not int((yield eng.status.fields.busy)):
                    break
            else:
                raise AssertionError("Stalled-AW abort drain timeout")

            yield from _assert_engine_and_dma_clean(self, top)
            # All 8 W beats of the aborted AW must have WSTRB=0 -> output memory 100% untouched!
            self.assertEqual(len(resp.responder.aw_log), 1)
            self.assertEqual(len(resp.responder.w_log), 8)
            self.assertTrue(all(w["strb"] == 0 for w in resp.responder.w_log))
            self.assertEqual(resp.responder.w_log[-1]["last"], 1)
            self.assertEqual(
                resp.mem.read_bytes(fix["out_base"], fix["out_bytes_total"]),
                bytes([fix["sentinel_byte"]]) * fix["out_bytes_total"],
            )

            # Next GEMM executes 0-ULP exact!
            yield from _program_dense_gemm_csrs(eng, fix)
            st_ok = yield from _kick_and_wait_done(top, max_cycles=700)
            self.assertEqual(st_ok["dma_err"], 0)
            yield from _assert_engine_and_dma_clean(self, top)

        run_simulation(top, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)
        _assert_gemm_output_0ulp(self, resp.mem, fix)


# 3. Injected RRESP=SLVERR/DECERR, BRESP=SLVERR, CmdRing Fetch Error & Tag/Cfg Error Tests --------

class TestRW22bAxiErrorInjectionAndRecovery(unittest.TestCase):
    def _make_cfg(self) -> HardwareConfig:
        return HardwareConfig(
            tile_m=8,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            phys_addr_width=48,
            features=HWFeature.CORE_BASE,
        )

    def test_03_rresp_slverr_and_decerr_during_p2_prefetch_recovery(self):
        cfg = self._make_cfg()
        for label, err_resp in (("rresp_slverr", AXI_RESP_SLVERR), ("rresp_decerr", AXI_RESP_DECERR)):
            with self.subTest(case=label):
                fix = _make_gemm_fixture(cfg, k_tiles=4, m_valid=4, seed=3301 + err_resp)
                top = _EngineAXITop(
                    cfg,
                    num_slots=3,
                    prefetch_depth=2,
                    pipelined_issue=True,
                    coalesce_contiguous_rows=True,
                )

                # One-shot injector: inject `err_resp` on beat 1 of the first W(0) read (tx_index==5 or weight_base).
                injected = {"done": False}

                def _r_injector(tx: dict, beat_idx: int):
                    if (
                        not injected["done"]
                        and tx["addr"] >= fix["weight_base"]
                        and tx["addr"] < fix["epi_base"]
                        and beat_idx == 1
                    ):
                        injected["done"] = True
                        return err_resp
                    return None

                resp_cfg = AXI4ResponderConfig(
                    addr_width=48,
                    mem_addr_bits=31,
                    data_width=128,
                    id_width=1,
                    max_rd_outstanding=8,
                    max_wr_outstanding=4,
                    read_latency=10,
                    write_b_latency=2,
                    max_cycles=MAX_SIM_CYCLES,
                    r_resp_injector=_r_injector,
                )
                resp = MigenAXI4MIGResponder(top.m_axi, resp_cfg, mem=fix["mem"])
                eng = top.engine
                dma = top.dma

                def tb():
                    yield from _program_dense_gemm_csrs(eng, fix)
                    yield eng.ctrl.fields.start.eq(1)
                    yield
                    yield eng.ctrl.fields.start.eq(0)
                    yield

                    saw_draining = False
                    done_seen_while_draining = False
                    for _ in range(600):
                        dr = int((yield dma.draining))
                        dn = int((yield eng.status.fields.done))
                        bs = int((yield eng.status.fields.busy))
                        if dr:
                            saw_draining = True
                            if dn:
                                done_seen_while_draining = True
                        if dn and not bs:
                            break
                        yield
                    else:
                        raise AssertionError(f"{label}: TileEngine did not finish error drain")

                    self.assertTrue(injected["done"], f"{label}: RRESP error was never injected")
                    self.assertTrue(saw_draining, f"{label}: Expected dma.draining while in-flight prefetch drained")
                    self.assertFalse(
                        done_seen_while_draining,
                        f"{label}: status.done asserted prematurely before dma.draining completed",
                    )
                    self.assertEqual(int((yield eng.status.fields.dma_err)), 1)
                    self.assertEqual(int((yield eng.status.fields.cfg_err)), 0)
                    self.assertEqual(int((yield eng.irq_status.fields.err_halt)), 1)
                    self.assertEqual(len(resp.responder.aw_log), 0)
                    yield from _assert_engine_and_dma_clean(self, top)

                    # Soft-reset clears latched error status; next GEMM executes 0-ULP exact!
                    yield from _pulse_soft_reset(eng)
                    self.assertEqual(int((yield eng.status.fields.dma_err)), 0)
                    self.assertEqual(int((yield eng.status.fields.done)), 0)

                    yield from _program_dense_gemm_csrs(eng, fix)
                    st_ok = yield from _kick_and_wait_done(top, max_cycles=900)
                    self.assertEqual(st_ok["dma_err"], 0)
                    self.assertEqual(st_ok["cfg_err"], 0)
                    self.assertTrue(st_ok["pf_ever_ran"])
                    yield from _assert_engine_and_dma_clean(self, top)

                run_simulation(top, [tb(), resp.generator()])
                resp.responder.assert_clean_and_drained()
                self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)
                _assert_gemm_output_0ulp(self, resp.mem, fix)

    def test_03b_bresp_slverr_on_final_writeback_response_and_recovery(self):
        # Specifically targets the critical final-B-response BRESP=SLVERR race where
        # `wr_done == 1` and `dma_err == 1` assert on the exact same cycle!
        cfg = self._make_cfg()
        fix = _make_gemm_fixture(
            cfg, k_tiles=2, m_valid=4, seed=3310, contiguous_out=True, out_base=0x4000
        )
        top = _EngineAXITop(
            cfg,
            num_slots=3,
            prefetch_depth=2,
            pipelined_issue=True,
            coalesce_contiguous_rows=True,
        )

        b_injected = {"done": False}

        def _b_injector(tx: dict):
            if not b_injected["done"] and tx["addr"] == fix["out_base"]:
                b_injected["done"] = True
                return AXI_RESP_SLVERR
            return None

        resp_cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            id_width=1,
            max_rd_outstanding=8,
            max_wr_outstanding=4,
            read_latency=4,
            write_b_latency=2,
            max_cycles=MAX_SIM_CYCLES,
            b_resp_injector=_b_injector,
        )
        resp = MigenAXI4MIGResponder(top.m_axi, resp_cfg, mem=fix["mem"])
        eng = top.engine

        def tb():
            yield from _program_dense_gemm_csrs(eng, fix)
            st_err = yield from _kick_and_wait_done(top, max_cycles=700)
            self.assertTrue(b_injected["done"])
            # MUST latch dma_err=1 even though BRESP=SLVERR arrived on the single final B response!
            self.assertEqual(st_err["dma_err"], 1)
            self.assertEqual(st_err["cfg_err"], 0)
            self.assertEqual(st_err["err_halt_irq"], 1)
            # abort_tile->dma_abort must also have cleared TensorDMAAXI.b_resp_err cleanly!
            self.assertEqual(int((yield top.dma.dma_err)), 0)
            yield from _assert_engine_and_dma_clean(self, top)

            # Soft-reset + re-seed output buffer -> next GEMM runs 0-ULP exact!
            yield from _pulse_soft_reset(eng)
            resp.mem.write_bytes(fix["out_base"], bytes([fix["sentinel_byte"]]) * fix["out_bytes_total"])
            yield from _program_dense_gemm_csrs(eng, fix)
            st_ok = yield from _kick_and_wait_done(top, max_cycles=700)
            self.assertEqual(st_ok["dma_err"], 0)
            self.assertEqual(st_ok["cfg_err"], 0)
            self.assertTrue(st_ok["pf_ever_ran"])
            yield from _assert_engine_and_dma_clean(self, top)

        run_simulation(top, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)
        _assert_gemm_output_0ulp(self, resp.mem, fix)

    def test_03c_cmdring_fetch_slverr_drains_cleanly_and_recovers(self):
        # Verify CommandRing v2 descriptor-fetch RRESP=SLVERR asserts `dma_abort` via
        # `abort_cmdq_fetch`, drains all remaining fetch beats, and recovers cleanly.
        cfg = self._make_cfg()
        fix = _make_gemm_fixture(cfg, k_tiles=2, m_valid=4, seed=3320, contiguous_out=True)
        ring_base = 0x8000

        desc = HWTileDesc(
            flags=pack_flags_word(
                accum_init=1,
                accum_out=1,
                per_channel=1,
                op_mode=HWOpMode.GEMM,
                in_dtype=DType.INT8,
                w_dtype=DType.INT8,
                m_valid=fix["m_valid"],
                out_dtype=DType.INT8,
            ),
            in_base=fix["in_base"],
            weight_base=fix["weight_base"],
            epi_base=fix["epi_base"],
            out_base=fix["out_base"],
            in_row_stride=fix["in_stride"],
            out_row_stride=fix["out_stride"],
            k_len=fix["k_len"],
            quant_cfg=pack_quant_word(-6, -128, 127),
            addr_space_cfg=pack_addr_space_cfg(irq_fence=1),
        )
        fix["mem"].write_bytes(ring_base, desc.pack())

        top = _EngineAXITop(
            cfg,
            num_slots=3,
            prefetch_depth=2,
            pipelined_issue=True,
            coalesce_contiguous_rows=True,
        )
        fetch_err_done = {"done": False}

        def _fetch_err(tx: dict, beat_idx: int):
            if not fetch_err_done["done"] and tx["addr"] == ring_base and beat_idx == 0:
                fetch_err_done["done"] = True
                return AXI_RESP_SLVERR
            return None

        resp_cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            id_width=1,
            max_rd_outstanding=8,
            max_wr_outstanding=4,
            read_latency=6,
            write_b_latency=2,
            max_cycles=MAX_SIM_CYCLES,
            r_resp_injector=_fetch_err,
        )
        resp = MigenAXI4MIGResponder(top.m_axi, resp_cfg, mem=fix["mem"])
        eng = top.engine

        def tb():
            yield eng.cmdq_ring_base_i.eq(ring_base)
            yield eng.cmdq_ring_order_i.eq(5)
            yield eng.cmdq_wptr_i.eq(1)
            yield

            for _ in range(300):
                if int((yield eng.cmdq_err_o)) and not int((yield eng.cmdq_busy_o)):
                    break
                yield
            else:
                raise AssertionError("CommandRing fetch SLVERR did not halt cleanly")

            self.assertTrue(fetch_err_done["done"])
            self.assertEqual(int((yield eng.cmdq_dma_err_o)), 1)
            self.assertEqual(int((yield eng.cmdq_err_idx_o)), 0)
            self.assertEqual(int((yield eng.irq_status.fields.err_halt)), 1)
            yield from _assert_engine_and_dma_clean(self, top)

            # Abort + soft_reset CommandRing and re-submit the exact same dense GEMM descriptor!
            yield eng.cmdq_abort_i.eq(1)
            yield eng.ctrl.fields.soft_reset.eq(1)
            yield eng.cmdq_wptr_i.eq(0)
            yield
            yield eng.cmdq_abort_i.eq(0)
            yield eng.ctrl.fields.soft_reset.eq(0)
            yield
            self.assertEqual(int((yield eng.cmdq_err_o)), 0)
            self.assertEqual(int((yield eng.cmdq_idle_o)), 1)

            yield eng.cmdq_wptr_i.eq(1)
            yield
            for _ in range(800):
                if int((yield eng.cmdq_completed_seq_o)) == 1 and int((yield eng.cmdq_idle_o)) == 1:
                    break
                yield
            else:
                raise AssertionError("Post-recovery CommandRing GEMM did not complete")

            self.assertEqual(int((yield eng.cmdq_err_o)), 0)
            self.assertEqual(int((yield eng.cmdq_rptr_o)), 1)
            yield from _assert_engine_and_dma_clean(self, top)

        run_simulation(top, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)
        _assert_gemm_output_0ulp(self, resp.mem, fix)

    def test_03d_mid_prefetch_cfg_err_aborts_and_drains_inflight_reads(self):
        # Non-power-of-two `tile_k=12` where `k_len=30` passes `k_ok` (`>= 12`) and faults in
        # `_DenseGemmKPrefetchLoader` `ISSUE_ACT` (`iss_k_rem == 6 < 12`) AFTER 2 K-tiles (4 ARs)
        # are already in flight! Verifies `abort_cfg_tile -> dma_abort` drains every in-flight read
        # and latches `status.cfg_err == 1, status.dma_err == 0`, with 0-ULP recovery on next tile!
        cfg = HardwareConfig(
            tile_m=4,
            tile_n=8,
            tile_k=12,
            simd_k=4,
            lanes_n=4,
            dma_bus_width=32,
            phys_addr_width=48,
            features=HWFeature.CORE_BASE,
        )
        fix_ok = _make_gemm_fixture(cfg, k_tiles=2, m_valid=4, seed=3330, contiguous_out=True)
        top = _EngineAXITop(
            cfg,
            num_slots=3,
            prefetch_depth=2,
            pipelined_issue=True,
            coalesce_contiguous_rows=True,
        )
        resp_cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=32,
            id_width=1,
            max_rd_outstanding=8,
            max_wr_outstanding=4,
            read_latency=10,
            write_b_latency=2,
            max_cycles=MAX_SIM_CYCLES,
        )
        resp = MigenAXI4MIGResponder(top.m_axi, resp_cfg, mem=fix_ok["mem"])
        eng = top.engine

        def tb():
            # Tile 1: bad `k_len = 30` (= 2 * 12 + 6) -> 2 K-tiles issue in prefetch, 3rd hits cfg_err!
            yield from _program_dense_gemm_csrs(eng, fix_ok)
            yield eng.k_len.storage.eq(30)
            yield
            st_cfg = yield from _kick_and_wait_done(top, max_cycles=700)
            self.assertEqual(st_cfg["cfg_err"], 1)
            self.assertEqual(st_cfg["dma_err"], 0)
            self.assertEqual(len(resp.responder.aw_log), 0)
            yield from _assert_engine_and_dma_clean(self, top)

            # Tile 2: clean `k_len = 24` (= 2 * 12) must run 0-ULP exact with zero stale beats!
            yield from _program_dense_gemm_csrs(eng, fix_ok)
            st_ok = yield from _kick_and_wait_done(top, max_cycles=800)
            self.assertEqual(st_ok["cfg_err"], 0)
            self.assertEqual(st_ok["dma_err"], 0)
            self.assertTrue(st_ok["pf_ever_ran"])
            yield from _assert_engine_and_dma_clean(self, top)

        run_simulation(top, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)
        _assert_gemm_output_0ulp(self, resp.mem, fix_ok)


# 4. Watchdog Timeout + Soft-Reset Recovery Tests --------------------------------------------------

class TestRW22bWatchdogTimeoutAndSoftResetRecovery(unittest.TestCase):
    def _make_cfg(self) -> HardwareConfig:
        return HardwareConfig(
            tile_m=8,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            phys_addr_width=48,
            features=HWFeature.POINTWISE,
        )

    def test_04_watchdog_timeout_mid_prefetch_and_mid_writeback_soft_reset_recovery(self):
        cfg = self._make_cfg()
        for case_name, use_facade, stall_phase in (
            ("axi_direct_prefetch_stall", False, "prefetch_r"),
            ("dma_facade_writeback_stall", True, "writeback_w"),
        ):
            with self.subTest(case=case_name):
                fix = _make_gemm_fixture(
                    cfg, k_tiles=3, m_valid=4, seed=4401 + int(use_facade), contiguous_out=True
                )
                copy_in = np.arange(2 * 32, dtype=np.uint8).reshape(2, 32)
                fix["mem"].write_bytes(0x6000, copy_in.tobytes())
                fix["mem"].write_bytes(0x6800, b"\x5A" * (2 * 32))

                top = _EngineAXITop(
                    cfg,
                    num_slots=3,
                    prefetch_depth=2,
                    pipelined_issue=True,
                    coalesce_contiguous_rows=True,
                    use_dma_facade=use_facade,
                )
                resp_cfg = AXI4ResponderConfig(
                    addr_width=48,
                    mem_addr_bits=31,
                    data_width=128,
                    id_width=1,
                    max_rd_outstanding=16,
                    max_wr_outstanding=4,
                    read_latency=6,
                    write_b_latency=2,
                    max_cycles=MAX_SIM_CYCLES,
                )
                resp = MigenAXI4MIGResponder(
                    top.m_axi, resp_cfg, mem=fix["mem"], abort_sig=top.dma.draining
                )
                eng = top.engine
                dma = top.dma

                def tb():
                    # Program short bounded watchdog limit (32 cycles without progress).
                    yield eng.dma_timeout_cycles.storage.eq(32)
                    yield from _program_dense_gemm_csrs(eng, fix)
                    yield eng.ctrl.fields.start.eq(1)
                    yield
                    yield eng.ctrl.fields.start.eq(0)
                    yield

                    if stall_phase == "prefetch_r":
                        # Stall R channel while P=2 prefetch has 2 K-tiles in flight so all
                        # already-loaded ARs commit first and zero new ARs issue after timeout!
                        for _ in range(300):
                            if int((yield eng.k_prefetch.inflight_kt)) == 2 and int((yield dma.rd_inflight_beats)) > 0:
                                resp.responder.hold_r = True
                                break
                            yield
                        else:
                            raise AssertionError("Did not reach P=2 mid-prefetch stall point")
                    else:
                        # Stall W channel after AW and 1 W beat committed!
                        for _ in range(500):
                            if len(resp.responder.aw_log) == 1 and len(resp.responder.w_log) >= 1:
                                resp.responder.hold_w = True
                                resp.responder.hold_b = True
                                break
                            yield
                        else:
                            raise AssertionError("Did not reach writeback stall point")

                    # Wait for watchdog timeout to fire while responder is stalled!
                    for _ in range(200):
                        if int((yield dma.dma_timeout_err)) and int((yield eng.status.fields.dma_timeout)):
                            break
                        yield
                    else:
                        raise AssertionError(f"{case_name}: Watchdog timeout did not fire")

                    # Engine must have aborted tile, cleared prefetch/slots, and entered draining!
                    yield
                    yield
                    self.assertEqual(int((yield eng.status.fields.dma_timeout)), 1)
                    self.assertEqual(int((yield eng.status.fields.dma_err)), 1)
                    self.assertEqual(int((yield dma.draining)), 1)
                    self.assertEqual(int((yield eng.status.fields.busy)), 1)
                    self.assertEqual(int((yield eng.status.fields.done)), 0)
                    self.assertEqual(int((yield eng.k_prefetch.inflight_kt)), 0)
                    self.assertEqual(int((yield eng.k_prefetch.tag_cnt)), 0)

                    # Release stalled responder -> drain completes cleanly with zero AXI violations!
                    resp.responder.hold_ar = False
                    resp.responder.hold_r = False
                    resp.responder.hold_w = False
                    resp.responder.hold_b = False
                    for _ in range(250):
                        if int((yield eng.status.fields.done)) and not int((yield eng.status.fields.busy)):
                            break
                        yield
                    else:
                        raise AssertionError(f"{case_name}: Post-timeout drain did not settle")

                    self.assertEqual(int((yield eng.status.fields.dma_timeout)), 1)
                    self.assertEqual(int((yield eng.status.fields.dma_err)), 1)
                    self.assertEqual(int((yield eng.irq_status.fields.err_halt)), 1)
                    yield from _assert_engine_and_dma_clean(self, top)

                    if stall_phase == "writeback_w":
                        # Verify remaining W beats after timeout completed with WSTRB=0!
                        w_first = resp.responder.w_log[:4]
                        self.assertEqual(w_first[-1]["last"], 1)
                        self.assertEqual(w_first[-1]["strb"], 0)

                    # Soft-reset clears timeout & error latches cleanly!
                    yield from _pulse_soft_reset(eng)
                    self.assertEqual(int((yield dma.dma_timeout_err)), 0)
                    self.assertEqual(int((yield dma.dma_err)), 0)
                    self.assertEqual(int((yield eng.status.fields.dma_timeout)), 0)
                    self.assertEqual(int((yield eng.status.fields.dma_err)), 0)
                    self.assertEqual(int((yield eng.status.fields.done)), 0)

                    # Re-seed output buffer & verify next dense GEMM runs 0-ULP exact!
                    resp.mem.write_bytes(
                        fix["out_base"], bytes([fix["sentinel_byte"]]) * fix["out_bytes_total"]
                    )
                    yield eng.dma_timeout_cycles.storage.eq(0)
                    yield from _program_dense_gemm_csrs(eng, fix)
                    st_ok = yield from _kick_and_wait_done(top, max_cycles=900)
                    self.assertEqual(st_ok["dma_err"], 0)
                    self.assertEqual(st_ok["dma_timeout"], 0)
                    self.assertEqual(st_ok["cfg_err"], 0)
                    self.assertTrue(st_ok["pf_ever_ran"])
                    yield from _assert_engine_and_dma_clean(self, top)

                    # Also verify next non-GEMM (`COPY_2D`) runs 0-ULP exact!
                    yield from _program_copy2d_csrs(
                        eng, in_base=0x6000, out_base=0x6800, row_bytes=32, num_rows=2
                    )
                    st_cp = yield from _kick_and_wait_done(top, max_cycles=300)
                    self.assertEqual(st_cp["dma_err"], 0)
                    self.assertEqual(st_cp["dma_timeout"], 0)
                    yield from _assert_engine_and_dma_clean(self, top)

                run_simulation(top, [tb(), resp.generator()])
                resp.responder.assert_clean_and_drained()
                self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)
                _assert_gemm_output_0ulp(self, resp.mem, fix)
                self.assertEqual(resp.mem.read_bytes(0x6800, 2 * 32), copy_in.tobytes())


# 5. Integrated RW-3.1 + RW-3.2 + RW-2.2 End-to-End 0-ULP Bounded Hardware Sim ---------------------

def _build_2layer_m32_gemm_onnx(
    *,
    m_rows: int = 32,
    d0: int = 32,
    d1: int = 32,
    d2: int = 16,
    seed: int = 5501,
) -> onnx.ModelProto:
    """Build real 2-layer INT8 QDQ MatMul model `X[32,32] -> H0[32,32] -> Y[32,16]`."""
    rng = np.random.default_rng(seed)
    inits = [
        numpy_helper.from_array(np.array(0.05, dtype=np.float32), name="s_act"),
        numpy_helper.from_array(np.array(0.02, dtype=np.float32), name="s_w"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), name="zp_0"),
        numpy_helper.from_array(rng.integers(-28, 29, size=(d0, d1), dtype=np.int8), name="W0_q"),
        numpy_helper.from_array(rng.integers(-28, 29, size=(d1, d2), dtype=np.int8), name="W1_q"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["X", "s_act", "zp_0"], ["X_dq"]),
        helper.make_node("DequantizeLinear", ["W0_q", "s_w", "zp_0"], ["W0_dq"]),
        helper.make_node("MatMul", ["X_dq", "W0_dq"], ["H0_fp"], name="gemm0"),
        helper.make_node("QuantizeLinear", ["H0_fp", "s_act", "zp_0"], ["H0"]),
        helper.make_node("DequantizeLinear", ["H0", "s_act", "zp_0"], ["H0_dq"]),
        helper.make_node("DequantizeLinear", ["W1_q", "s_w", "zp_0"], ["W1_dq"]),
        helper.make_node("MatMul", ["H0_dq", "W1_dq"], ["Y_fp"], name="gemm1"),
        helper.make_node("QuantizeLinear", ["Y_fp", "s_act", "zp_0"], ["Y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "rw31_rw32_rw22_e2e_m32",
        [helper.make_tensor_value_info("X", TensorProto.INT8, [m_rows, d0])],
        [helper.make_tensor_value_info("Y", TensorProto.INT8, [m_rows, d2])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


class TestRW22bIntegratedRW31RW32RW22EndToEnd(unittest.TestCase):
    def test_05_integrated_rw31_rw32_rw22_m32_0ulp_and_coalesced_bursts(self):
        # Bounded 16x16x16 @ 128-bit geometry executes the full 2-layer M=32 model
        # (6 real v6 hardware tile descriptors: 4 for GEMM0 + 2 for GEMM1) well under 2000 cycles!
        hw = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            phys_addr_width=48,
            onchip_arena_bytes=0,
            features=HWFeature.CORE_BASE,
        )
        model = _build_2layer_m32_gemm_onnx(m_rows=32, d0=16, d1=32, d2=16, seed=5501)

        # Compile via real RW-3.1 compiler (`internal_tile_blocked='auto'`).
        tb_res = packer.compile_onnx_to_package(
            model,
            hw_config=hw,
            onchip_io_staging="off",
            internal_tile_blocked="auto",
            strict_hw=True,
        )
        parsed = tb_res.parsed_package
        self.assertEqual(tb_res.normalized_layout.tile_blocked_tensor_names, ("H0",))
        self.assertTrue(tb_res.metadata["internal_tile_blocked"]["enabled"])
        self.assertEqual(tb_res.metadata["internal_tile_blocked"]["extra_copy_descriptors"], 0)

        # Verify OpRecords carry TILE_BLOCKED_OUT on step 0 and TILE_BLOCKED_IN on step 1.
        ch = pp.unpack_constants_header(parsed.constants)
        ops = pp.unpack_op_records(
            parsed.constants[ch.op_records_offset : ch.op_records_offset + ch.op_records_size],
            int(ch.record_count),
        )
        self.assertEqual(len(ops), 2)
        self.assertNotEqual(int(ops[0].layer_flags) & int(LayerFlags.TILE_BLOCKED_OUT), 0)
        self.assertNotEqual(int(ops[1].layer_flags) & int(LayerFlags.TILE_BLOCKED_IN), 0)

        # Golden 0-ULP reference from GoldenTileEmulator!
        rng = np.random.default_rng(5599)
        x_in = rng.integers(-48, 49, size=(32, 16), dtype=np.int8)
        emu = GoldenTileEmulator(tb_res.pkg_bytes, hw_config=hw)
        y_golden = np.asarray(emu.run(x_in), dtype=np.int8).reshape(32, 16)

        # Patch real v6 64B HWTileDesc templates relative to per-space `BASE_REG[space_id]` bases!
        patched_templates, _ = relocate_templates(parsed, bo_bases=[0] * len(parsed.buffers))
        num_descs = len(patched_templates) // 64
        self.assertEqual(num_descs, 6)  # GEMM0: 2x2=4 tiles; GEMM1: 2x1=2 tiles.

        # Set IRQ_FENCE (bit 24 of w15) on the final descriptor for hardware write-drain fence!
        ring_blob = bytearray(patched_templates)
        last_w15_off = (num_descs - 1) * 64 + 15 * 4
        (last_w15,) = struct.unpack_from("<I", ring_blob, last_w15_off)
        struct.pack_into("<I", ring_blob, last_w15_off, last_w15 | (1 << 24))

        # Distinct 4 KiB-aligned physical address windows per AddrSpaceID (no 4 KiB crossing on H0!).
        space_bases = {
            int(BUFFER_SPACE_IDS[BUFFER_SLOT_INPUT]):    0x0001_0000,
            int(BUFFER_SPACE_IDS[BUFFER_SLOT_WEIGHTS]):  0x0002_0000,
            int(BUFFER_SPACE_IDS[BUFFER_SLOT_EPILOGUE]): 0x0003_0000,
            int(BUFFER_SPACE_IDS[BUFFER_SLOT_PARAMS]):   0x0004_0000,
            int(BUFFER_SPACE_IDS[BUFFER_SLOT_ARENA]):    0x0005_0000,  # Internal TILE_BLOCKED H0
            int(BUFFER_SPACE_IDS[BUFFER_SLOT_OUTPUT]):   0x0006_0000,
        }
        arena_base = space_bases[int(BUFFER_SPACE_IDS[BUFFER_SLOT_ARENA])]
        arena_end = arena_base + 0x10000
        ring_base = 0x0007_0000

        in_t = parsed.tensors[plan_input_tensor_indices(parsed)[0]]
        out_t = parsed.tensors[plan_output_tensor_indices(parsed)[0]]
        weights_blob = parsed.constants[ch.weights_offset : ch.weights_offset + ch.weights_size]
        epilogue_blob = parsed.constants[ch.epilogue_offset : ch.epilogue_offset + ch.epilogue_size]
        params_blob = parsed.constants[ch.params_offset : ch.params_offset + ch.params_size]

        def _run_hw_e2e(*, coalesce: bool) -> dict:
            mem = SparseByteMemory(default_byte=0x5A)
            mem.write_bytes(
                space_bases[int(BUFFER_SPACE_IDS[BUFFER_SLOT_INPUT])] + int(in_t.spans[0].byte_offset),
                x_in.tobytes(),
            )
            mem.write_bytes(space_bases[int(BUFFER_SPACE_IDS[BUFFER_SLOT_WEIGHTS])], weights_blob)
            mem.write_bytes(space_bases[int(BUFFER_SPACE_IDS[BUFFER_SLOT_EPILOGUE])], epilogue_blob)
            if params_blob:
                mem.write_bytes(space_bases[int(BUFFER_SPACE_IDS[BUFFER_SLOT_PARAMS])], params_blob)
            mem.write_bytes(ring_base, bytes(ring_blob))

            top = _EngineAXITop(
                hw,
                num_slots=3,
                prefetch_depth=2,
                pipelined_issue=True,
                coalesce_contiguous_rows=coalesce,
            )
            resp_cfg = AXI4ResponderConfig(
                addr_width=48,
                mem_addr_bits=31,
                data_width=128,
                id_width=1,
                max_rd_outstanding=8,
                max_wr_outstanding=4,
                read_latency=4,
                write_b_latency=2,
                max_cycles=MAX_SIM_CYCLES,
            )
            resp = MigenAXI4MIGResponder(top.m_axi, resp_cfg, mem=mem)
            eng = top.engine
            run_info: dict = {"max_inflight_kt": 0, "pf_ever_ran": False}

            def tb():
                for sp_id, base_addr in space_bases.items():
                    lo_csr, hi_csr = eng.base_reg_pairs[sp_id]
                    yield lo_csr.storage.eq(base_addr & 0xFFFFFFFF)
                    yield hi_csr.storage.eq((base_addr >> 32) & 0xFFFFFFFF)
                yield eng.cmdq_ring_base_i.eq(ring_base)
                yield eng.cmdq_ring_order_i.eq(5)
                yield
                yield eng.cmdq_wptr_i.eq(num_descs)
                yield

                for cyc in range(MAX_SIM_CYCLES - 10):
                    if int((yield eng.k_prefetch.running)):
                        run_info["pf_ever_ran"] = True
                    run_info["max_inflight_kt"] = max(
                        run_info["max_inflight_kt"], int((yield eng.k_prefetch.inflight_kt))
                    )
                    if int((yield eng.cmdq_completed_seq_o)) == 1 and int((yield eng.cmdq_idle_o)) == 1:
                        run_info["sim_cycles"] = cyc
                        run_info["batch_cycles"] = int((yield eng.perf_cycles.status))
                        break
                    yield
                else:
                    raise AssertionError(
                        f"Integrated E2E (coalesce={coalesce}) exceeded {MAX_SIM_CYCLES} cyc "
                        f"(rptr={int((yield eng.cmdq_rptr_o))}, err={int((yield eng.cmdq_err_o))})"
                    )

                self.assertEqual(int((yield eng.cmdq_err_o)), 0)
                self.assertEqual(int((yield eng.cmdq_rptr_o)), num_descs)
                yield from _assert_engine_and_dma_clean(self, top)

            run_simulation(top, [tb(), resp.generator()])
            resp.responder.assert_clean_and_drained()
            self.assertLessEqual(resp.cycles, MAX_SIM_CYCLES)

            out_addr = space_bases[int(BUFFER_SPACE_IDS[BUFFER_SLOT_OUTPUT])] + int(out_t.spans[0].byte_offset)
            y_hw = np.frombuffer(resp.mem.read_bytes(out_addr, 32 * 16), dtype=np.int8).reshape(32, 16)
            np.testing.assert_array_equal(y_hw, y_golden)

            h0_ars = [tx for tx in resp.responder.ar_log if arena_base <= tx["addr"] < arena_end]
            h0_aws = [tx for tx in resp.responder.aw_log if arena_base <= tx["addr"] < arena_end]
            run_info["total_cycles"] = resp.cycles
            run_info["total_ars"] = len(resp.responder.ar_log)
            run_info["total_aws"] = len(resp.responder.aw_log)
            run_info["h0_ars"] = h0_ars
            run_info["h0_aws"] = h0_aws
            return run_info

        res_coal = _run_hw_e2e(coalesce=True)
        res_uncoal = _run_hw_e2e(coalesce=False)

        # Verify RW-2.2 cross-K-tile prefetch was active!
        self.assertTrue(res_coal["pf_ever_ran"])
        self.assertGreaterEqual(res_coal["max_inflight_kt"], 2)

        # Verify RW-3.2 coalesced multi-row AXI4 bursts on internal TILE_BLOCKED tensor H0!
        # GEMM0 writes 4 tiles of 16x16B into H0 -> 4x 16-beat AW bursts (`AWLEN == 15`) instead of 64x 1-beat AWs!
        # GEMM1 reads 2 M-tiles x 2 K-tiles of 16x16B from H0 -> 4x 16-beat AR bursts (`ARLEN == 15`) instead of 64x 1-beat ARs!
        self.assertEqual([tx["beats"] for tx in res_coal["h0_aws"]], [16, 16, 16, 16])
        self.assertEqual([tx["beats"] for tx in res_coal["h0_ars"]], [16, 16, 16, 16])
        self.assertEqual(len(res_uncoal["h0_aws"]), 64)
        self.assertEqual(len(res_uncoal["h0_ars"]), 64)
        self.assertTrue(all(tx["beats"] == 1 for tx in res_uncoal["h0_aws"]))
        self.assertTrue(all(tx["beats"] == 1 for tx in res_uncoal["h0_ars"]))
        self.assertLess(res_coal["total_ars"], res_uncoal["total_ars"])
        self.assertLess(res_coal["total_aws"], res_uncoal["total_aws"])
        print(
            f"[RW-3.1+3.2+2.2 E2E M=32 0-ULP] "
            f"coal=True: {res_coal['batch_cycles']} cyc (H0 ARs={len(res_coal['h0_ars'])}x16b, AWs={len(res_coal['h0_aws'])}x16b, total AR={res_coal['total_ars']}, AW={res_coal['total_aws']}) | "
            f"coal=False: {res_uncoal['batch_cycles']} cyc (H0 ARs={len(res_uncoal['h0_ars'])}x1b, AWs={len(res_uncoal['h0_aws'])}x1b, total AR={res_uncoal['total_ars']}, AW={res_uncoal['total_aws']})"
        )


# 6. Elaborated Verilog Sync-Read BRAM + Comb-Loop + xvlog Audit -----------------------------------

class TestRW22bElaboratedVerilogAndXvlogAudit(unittest.TestCase):
    def _make_full_cfg(self) -> HardwareConfig:
        return HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            phys_addr_width=48,
            features=HWFeature.FULL,
            small_ram_style="block",
        )

    def test_06_hardened_engine_and_dma_verilog_sync_bram_comb_loops_and_xvlog(self):
        cfg = self._make_full_cfg()
        eng = TileEngine(cfg, num_slots=3, prefetch_depth=2)
        v_eng = str(migen_verilog.convert(eng, name="tile_engine_rw22b_audit"))

        # 1) Sync-read BRAM audit on hardened TileEngine(num_slots=3, prefetch_depth=2).
        rams_eng = _audit_verilog_sync_read_rams(v_eng)
        block_rams_eng = [r for r in rams_eng if r["style"] == "block"]
        self.assertGreater(len(block_rams_eng), 0)
        for r in block_rams_eng:
            self.assertEqual(r["async_assign_reads"], [], f"Async BRAM read in TileEngine: {r}")
            self.assertEqual(r["comb_reads"], 0, f"Comb BRAM read in TileEngine: {r}")
            self.assertGreater(r["sync_reads"], 0, f"No sync reads on BRAM in TileEngine: {r}")

        # 2) Zero combinational VALID <-> READY loops on TileEngine external streams!
        for lhs, rhs in (
            ("rd_cmd_valid", "rd_cmd_ready"),
            ("rd_data_ready", "rd_data_valid"),
            ("wr_cmd_valid", "wr_cmd_ready"),
            ("wr_data_valid", "wr_data_ready"),
        ):
            loop = _find_comb_dependency_cycle(v_eng, lhs, rhs)
            self.assertEqual(loop, [], f"Comb VALID<->READY loop {lhs} <- {rhs}: {loop}")

        # 3) Elaborate integrated TileEngine(num_slots=3, prefetch_depth=2) + TensorDMAAXI(pipelined+coalesced).
        top = _EngineAXITop(
            cfg,
            num_slots=3,
            prefetch_depth=2,
            pipelined_issue=True,
            coalesce_contiguous_rows=True,
            fifo_depth=64,
            fifo_ram_style="block",
        )
        m = top.m_axi
        ios = {
            m.ar.valid, m.ar.ready, m.ar.addr, m.ar.len, m.ar.size, m.ar.burst, m.ar.id,
            m.r.valid, m.r.ready, m.r.data, m.r.resp, m.r.last, m.r.id,
            m.aw.valid, m.aw.ready, m.aw.addr, m.aw.len, m.aw.size, m.aw.burst, m.aw.id,
            m.w.valid, m.w.ready, m.w.data, m.w.strb, m.w.last,
            m.b.valid, m.b.ready, m.b.resp, m.b.id,
            top.engine.ctrl.fields.start,
            top.engine.ctrl.fields.soft_reset,
            top.engine.cmdq_abort_i,
            top.engine.status.fields.busy,
            top.engine.status.fields.done,
            top.engine.status.fields.dma_err,
            top.engine.status.fields.cfg_err,
            top.engine.status.fields.dma_timeout,
            top.engine.irq,
        }
        v_top = str(migen_verilog.convert(top, ios=ios, name="engine_axi_rw22b_audit"))
        rams_top = _audit_verilog_sync_read_rams(v_top)
        block_rams_top = [r for r in rams_top if r["style"] == "block"]
        self.assertGreater(len(block_rams_top), len(block_rams_eng))
        for r in block_rams_top:
            self.assertEqual(r["async_assign_reads"], [], f"Async BRAM read in Engine+AXI top: {r}")
            self.assertEqual(r["comb_reads"], 0, f"Comb BRAM read in Engine+AXI top: {r}")
            self.assertGreater(r["sync_reads"], 0, f"No sync reads on BRAM in Engine+AXI top: {r}")

        # 4) xvlog compile check on both elaborated Verilog modules!
        xvlog = shutil.which("xvlog")
        if xvlog is None:
            self.skipTest("xvlog not available on PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for fname, src in (
                ("tile_engine_rw22b_audit.v", v_eng),
                ("engine_axi_rw22b_audit.v", v_top),
            ):
                with self.subTest(verilog=fname):
                    v_file = tmp_path / fname
                    v_file.write_text(src, encoding="utf-8")
                    proc = subprocess.run(
                        [xvlog, str(v_file)],
                        cwd=tmpdir,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"xvlog failed on {fname} (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}",
                    )


if __name__ == "__main__":
    unittest.main()
