#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""WP2B bounded RTL verification: GEMM `DType.INT32` accumulator direct-out mode."""

from __future__ import annotations

import unittest

import numpy as np

from migen import *

from litenpu.common import (
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    quantize_multiplier,
    requantize_int32,
)
from litenpu.compiler.emulator import emulate_single_tile
from litenpu.core.buffers import OutputWordPacker
from litenpu.core.engine import TileEngine
from test.test_core_u4 import (
    pack_epilogue_table,
    pack_tile_weights,
)
from test.test_rt2_engine_prefetch import (
    _pack_w4_ntile_weights,
)


def _kick_and_wait_fast(dut: TileEngine, *, max_cycles: int = 500):
    """Pulse `ctrl.start` and wait bounded cycles for `done=1, busy=0`."""
    yield dut.ctrl.fields.start.eq(1)
    yield
    yield dut.ctrl.fields.start.eq(0)
    for cyc in range(max_cycles):
        yield
        if int((yield dut.status.fields.done)) and not int((yield dut.status.fields.busy)):
            return {
                "wait_cycles": cyc,
                "dma_err": int((yield dut.status.fields.dma_err)),
                "cfg_err": int((yield dut.status.fields.cfg_err)),
            }
    raise AssertionError(
        f"TileEngine did not complete within {max_cycles} cycles "
        f"(busy={int((yield dut.status.fields.busy))}, done={int((yield dut.status.fields.done))})"
    )


def _make_wr_backpressure_dma_responder(
    dut: TileEngine,
    mem_bytes: bytearray,
    *,
    wr_ready_pattern: tuple[int, ...] = (1, 0, 1, 1),
    trace: dict | None = None,
):
    """Fast stream DMA responder with deterministic `wr_data.ready` backpressure toggling."""
    dma_bytes = dut.cfg.dma_bus_width // 8
    pat_len = len(wr_ready_pattern)
    if trace is not None:
        trace.setdefault("rd_cmds", [])
        trace.setdefault("wr_cmds", [])
        trace.setdefault("wr_stall_cycles", 0)

    @passive
    def responder():
        rd_beats: list[tuple[int, bool]] = []
        wr_addrs: list[int] = []
        pat_idx = 0
        yield dut.dma_err.eq(0)
        p_rd_cmd_rdy = p_wr_cmd_rdy = p_wr_rdy = p_wr_done = p_rd_v = p_rd_last = -1

        while True:
            has_rd = bool(rd_beats)
            has_wr = bool(wr_addrs)
            wr_rdy_now = 1 if (has_wr and bool(wr_ready_pattern[pat_idx % pat_len])) else 0
            if has_wr:
                pat_idx += 1

            v_rd_cmd_rdy = 0 if has_rd else 1
            v_wr_cmd_rdy = 0 if has_wr else 1
            v_wr_done = 0 if has_wr else 1
            if v_rd_cmd_rdy != p_rd_cmd_rdy:
                yield dut.rd_cmd.ready.eq(v_rd_cmd_rdy)
                p_rd_cmd_rdy = v_rd_cmd_rdy
            if v_wr_cmd_rdy != p_wr_cmd_rdy:
                yield dut.wr_cmd.ready.eq(v_wr_cmd_rdy)
                p_wr_cmd_rdy = v_wr_cmd_rdy
            if wr_rdy_now != p_wr_rdy:
                yield dut.wr_data.ready.eq(wr_rdy_now)
                p_wr_rdy = wr_rdy_now
            if v_wr_done != p_wr_done:
                yield dut.wr_done.eq(v_wr_done)
                p_wr_done = v_wr_done

            if has_rd:
                addr, is_last = rd_beats[0]
                v_last = 1 if is_last else 0
                if p_rd_v != 1:
                    yield dut.rd_data.valid.eq(1)
                    p_rd_v = 1
                yield dut.rd_data.data.eq(int.from_bytes(mem_bytes[addr : addr + dma_bytes], "little"))
                if v_last != p_rd_last:
                    yield dut.rd_data.last.eq(v_last)
                    p_rd_last = v_last
            else:
                if p_rd_v != 0:
                    yield dut.rd_data.valid.eq(0)
                    p_rd_v = 0
                if p_rd_last != 0:
                    yield dut.rd_data.last.eq(0)
                    p_rd_last = 0

            yield

            if not has_rd and int((yield dut.rd_cmd.valid)):
                base = int((yield dut.rd_cmd.base))
                rbytes = int((yield dut.rd_cmd.row_bytes))
                nrows = int((yield dut.rd_cmd.num_rows))
                stride = int((yield dut.rd_cmd.row_stride))
                wprow = rbytes // dma_bytes
                for r in range(nrows):
                    for c in range(wprow):
                        is_last = (r == nrows - 1) and (c == wprow - 1)
                        rd_beats.append((base + r * stride + c * dma_bytes, is_last))
                if trace is not None:
                    trace["rd_cmds"].append({"base": base, "row_bytes": rbytes, "num_rows": nrows})
            elif has_rd and int((yield dut.rd_data.ready)):
                rd_beats.pop(0)

            if not has_wr and int((yield dut.wr_cmd.valid)):
                base = int((yield dut.wr_cmd.base))
                rbytes = int((yield dut.wr_cmd.row_bytes))
                nrows = int((yield dut.wr_cmd.num_rows))
                stride = int((yield dut.wr_cmd.row_stride))
                wprow = rbytes // dma_bytes
                for r in range(nrows):
                    for c in range(wprow):
                        wr_addrs.append(base + r * stride + c * dma_bytes)
                if trace is not None:
                    trace["wr_cmds"].append({"base": base, "row_bytes": rbytes, "num_rows": nrows})
            elif has_wr and int((yield dut.wr_data.valid)):
                if wr_rdy_now:
                    waddr = wr_addrs.pop(0)
                    wval = int((yield dut.wr_data.data))
                    mem_bytes[waddr : waddr + dma_bytes] = wval.to_bytes(dma_bytes, "little")
                elif trace is not None:
                    trace["wr_stall_cycles"] += 1

    return responder


def _setup_gemm_csrs(
    dut: TileEngine,
    *,
    in_base: int,
    weight_base: int,
    epi_base: int,
    out_base: int,
    in_row_stride: int,
    out_row_stride: int,
    k_len: int,
    m_valid: int,
    in_dtype: int = int(DType.INT8),
    w_dtype: int = int(DType.INT8),
    out_dtype: int = int(DType.INT32),
    accum_init: int = 1,
    accum_out: int = 1,
    per_channel: int = 0,
    fused_lut: int = 0,
    asym_w_zp: int = 0,
    modifier: int = 0,
    spatial_im2col: int = 0,
    reuse_epi: int = 0,
    op_mode: int = int(HWOpMode.GEMM),
    window_cfg: int = 0,
    out_zp: int = 0,
    clamp_min: int = -128,
    clamp_max: int = 127,
):
    """Yield CSR writes configuring a single TileEngine descriptor."""
    yield dut.flags.fields.accum_init.eq(accum_init)
    yield dut.flags.fields.accum_out.eq(accum_out)
    yield dut.flags.fields.per_channel.eq(per_channel)
    yield dut.flags.fields.op_mode.eq(op_mode)
    yield dut.flags.fields.in_dtype.eq(in_dtype)
    yield dut.flags.fields.w_dtype.eq(w_dtype)
    yield dut.flags.fields.m_valid.eq(m_valid)
    yield dut.flags.fields.out_dtype.eq(out_dtype)
    yield dut.flags.fields.fused_lut.eq(fused_lut)
    yield dut.flags.fields.asym_w_zp.eq(asym_w_zp)
    yield dut.flags.fields.modifier_flag.eq(modifier)
    yield dut.flags.fields.spatial_im2col.eq(spatial_im2col)
    yield dut.in_base.storage.eq(in_base)
    yield dut.weight_base.storage.eq(weight_base)
    yield dut.epi_base.storage.eq(epi_base)
    yield dut.out_base.storage.eq(out_base)
    yield dut.in_row_stride.storage.eq(in_row_stride)
    yield dut.out_row_stride.storage.eq(out_row_stride)
    yield dut.k_len.storage.eq(k_len)
    yield dut.quant_cfg.fields.out_zp.eq(out_zp & 0xFF)
    yield dut.quant_cfg.fields.clamp_min.eq(clamp_min & 0xFF)
    yield dut.quant_cfg.fields.clamp_max.eq(clamp_max & 0xFF)
    yield dut.quant_cfg.fields.reuse_epi.eq(reuse_epi)
    yield dut.quant_cfg.fields.reuse_lut.eq(0)
    yield dut.quant_cfg.fields.tile_blocked_in.eq(0)
    yield dut.quant_cfg.fields.sp_cache_reset.eq(0)
    yield dut.window_cfg.storage.eq(window_cfg)
    yield dut.spatial_cfg.storage.eq(0)
    yield dut.in2_base.storage.eq(0)
    yield dut.in2_stride.storage.eq(0)
    yield dut.pad_zp_cfg.storage.eq(0)
    yield dut.tile_coord.storage.eq(0)
    yield dut.addr_space_cfg.storage.eq(0)
    yield


def _pack_w_for_emulator(w_nk: np.ndarray, simd_k: int) -> np.ndarray:
    """Pack `[TN, K]` int8 weights into `[K // simd_k, TN, simd_k]` for `emulate_single_tile`."""
    tn, k_len = w_nk.shape
    return np.ascontiguousarray(w_nk.reshape(tn, k_len // simd_k, simd_k).transpose(1, 0, 2))


class TestOutputWordPackerI32(unittest.TestCase):
    """Direct bus-width-agnostic `OutputWordPacker` tests across all 3 geometry regimes."""

    def _run_packer_case(self, dma_bus_width: int, drain_lanes: int, n_pushes: int, seed: int):
        rng = np.random.default_rng(seed)
        dma_bytes = dma_bus_width // 8

        class _Harness(Module):
            def __init__(self):
                self.submodules.packer = OutputWordPacker(
                    dma_bus_width=dma_bus_width,
                    drain_lanes=drain_lanes,
                    enable_i32=True,
                )
                self.src_valid = Signal()
                self.comb += self.packer.push_en.eq(self.src_valid & self.packer.push_ready)

        harness = _Harness()
        dut = harness.packer

        # Generate random INT32 vectors (mode_i32=1) and verify exact little-endian output stream
        # under heavy random wr_ready backpressure, followed by an 8-bit mode_i32=0 pass.
        words_i32 = rng.integers(-2**31, 2**31, size=(n_pushes, drain_lanes), dtype=np.int32)
        expected_i32_bytes = words_i32.astype("<i4").tobytes()
        n_i32_beats = len(expected_i32_bytes) // dma_bytes

        chunks_per_dma = dma_bytes // drain_lanes
        n_8b_pushes = 2 * chunks_per_dma
        bytes_u8 = rng.integers(0, 256, size=(n_8b_pushes, drain_lanes), dtype=np.uint8)
        expected_8b_bytes = bytes_u8.tobytes()
        n_8b_beats = len(expected_8b_bytes) // dma_bytes

        got_i32 = bytearray()
        got_8b = bytearray()

        def tb():
            # Phase 1: mode_i32 = 1 with randomized wr_ready backpressure.
            yield dut.clear.eq(1)
            yield dut.mode_i32.eq(1)
            yield harness.src_valid.eq(0)
            yield dut.wr_ready.eq(0)
            yield
            yield dut.clear.eq(0)
            yield

            p_idx = 0
            beats_seen = 0
            last_seen = 0
            # Present item 0.
            yield harness.src_valid.eq(1)
            yield dut.push_last.eq(1 if n_pushes == 1 else 0)
            for d in range(drain_lanes):
                yield dut.in_words[d].eq(int(words_i32[0, d]) & 0xFFFFFFFF)
            yield

            for _ in range(500):
                # Observe transfers completing on THIS cycle before updating next-cycle stimuli.
                if int((yield dut.wr_valid)) and int((yield dut.wr_ready)):
                    wval = int((yield dut.wr_data))
                    got_i32.extend(wval.to_bytes(dma_bytes, "little"))
                    beats_seen += 1
                    wlast = int((yield dut.wr_last))
                    if beats_seen < n_i32_beats:
                        self.assertEqual(wlast, 0)
                    else:
                        self.assertEqual(wlast, 1)
                        last_seen += 1
                        break

                if int((yield dut.push_en)):
                    p_idx += 1
                    if p_idx < n_pushes:
                        yield harness.src_valid.eq(1)
                        yield dut.push_last.eq(1 if p_idx == (n_pushes - 1) else 0)
                        for d in range(drain_lanes):
                            yield dut.in_words[d].eq(int(words_i32[p_idx, d]) & 0xFFFFFFFF)
                    else:
                        yield harness.src_valid.eq(0)
                        yield dut.push_last.eq(0)

                yield dut.wr_ready.eq(int(rng.random() >= 0.4))
                yield

            self.assertEqual(p_idx, n_pushes)
            self.assertEqual(beats_seen, n_i32_beats)
            self.assertEqual(last_seen, 1)
            self.assertEqual(bytes(got_i32), expected_i32_bytes)

            # Phase 2: mode_i32 = 0 (8-bit regression on the same packer instance).
            yield dut.clear.eq(1)
            yield dut.mode_i32.eq(0)
            yield harness.src_valid.eq(0)
            yield dut.wr_ready.eq(0)
            yield
            yield dut.clear.eq(0)
            yield

            p_idx = 0
            beats_seen = 0
            yield harness.src_valid.eq(1)
            yield dut.push_last.eq(1 if n_8b_pushes == 1 else 0)
            for d in range(drain_lanes):
                yield dut.in_bytes[d].eq(int(bytes_u8[0, d]))
            yield

            for _ in range(500):
                if int((yield dut.wr_valid)) and int((yield dut.wr_ready)):
                    got_8b.extend(int((yield dut.wr_data)).to_bytes(dma_bytes, "little"))
                    beats_seen += 1
                    if beats_seen == n_8b_beats:
                        self.assertEqual(int((yield dut.wr_last)), 1)
                        break

                if int((yield dut.push_en)):
                    p_idx += 1
                    if p_idx < n_8b_pushes:
                        yield harness.src_valid.eq(1)
                        yield dut.push_last.eq(1 if p_idx == (n_8b_pushes - 1) else 0)
                        for d in range(drain_lanes):
                            yield dut.in_bytes[d].eq(int(bytes_u8[p_idx, d]))
                    else:
                        yield harness.src_valid.eq(0)
                        yield dut.push_last.eq(0)

                yield dut.wr_ready.eq(int(rng.random() >= 0.35))
                yield

            self.assertEqual(beats_seen, n_8b_beats)
            self.assertEqual(bytes(got_8b), expected_8b_bytes)

        run_simulation(harness, tb())

    def test_all_bus_width_and_drain_lane_regimes(self):
        # 256b / dl=8 -> 1 beat/push; 128b / dl=8 -> 2 beats/push;
        # 64b  / dl=8 -> 4 beats/push; 256b / dl=4 -> 2 pushes/beat.
        cases = [
            (256, 8, 4, 101),
            (128, 8, 4, 102),
            (64,  8, 3, 103),
            (256, 4, 6, 104),
        ]
        for dw, dl, n_pushes, seed in cases:
            with self.subTest(dma_bus_width=dw, drain_lanes=dl):
                self._run_packer_case(dw, dl, n_pushes, seed)


class TestRTLGemmInt32Out(unittest.TestCase):
    """Bounded `migen.sim` end-to-end tests for `GEMM` `DType.INT32` accumulator direct-out."""

    def _assert_sync_bram_and_zero_packer_bram(self, dut: TileEngine):
        """Assert every block-RAM port on `dut` is synchronous and `OutputWordPacker` uses 0 BRAM."""
        block_mems = []
        seen = set()

        def _walk(mod):
            if id(mod) in seen:
                return
            seen.add(id(mod))
            frag = getattr(mod, "_fragment", None)
            if frag is not None:
                for s in frag.specials:
                    if isinstance(s, Memory) and ("ram_style", "block") in getattr(s, "attr", set()):
                        block_mems.append(s)
            for _, sub in getattr(mod, "_submodules", []):
                _walk(sub)

        _walk(dut)
        self.assertGreater(len(block_mems), 0)
        for mem in block_mems:
            for p in mem.ports:
                self.assertFalse(p.async_read, f"Async read on block RAM {mem.name_override}")
        packer_mems = [
            s for s in dut.packer._fragment.specials if isinstance(s, Memory)
        ]
        self.assertEqual(packer_mems, [])

    def test_gemm_i8_to_i32_128b_1kt_and_backpressure(self):
        """128-bit bus (`2` beats per `8` lanes): 1 K-tile `INT8xINT8 -> INT32`, backpressure, zero EPI reads."""
        cfg = HardwareConfig(
            tile_m=1,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            features=HWFeature.CORE_BASE,
            small_ram_style="block",
        )
        self.assertTrue(bool(cfg.dtype_mask & (1 << int(DType.INT32))))
        dut = TileEngine(cfg, cmdq_depth=2)
        self.assertEqual(dut.drain_lanes, 8)

        rng = np.random.default_rng(20270101)
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        in_stride = tk + 16
        out_stride_i32 = tn * 4 + 16

        x_full = rng.integers(-128, 128, size=(tm, in_stride), dtype=np.int8)
        w_mat = rng.integers(-128, 128, size=(tn, tk), dtype=np.int8)
        x_kt0 = np.ascontiguousarray(x_full[:, :tk])
        acc_np = (x_kt0.astype(np.int32) @ w_mat.astype(np.int32).T).astype(np.int32)
        _, y_emu = emulate_single_tile(
            x_kt0,
            _pack_w_for_emulator(w_mat, cfg.simd_k),
            b"",
            tile_m=tm,
            tile_n=tn,
            simd_k=cfg.simd_k,
            per_channel=False,
            out_zp=0,
            clamp_min=-128,
            clamp_max=127,
            accum_init=True,
            accum_out=True,
            out_dtype=int(DType.INT32),
            tile_k=tk,
        )
        np.testing.assert_array_equal(acc_np, y_emu)

        mem = bytearray(16384)
        in_base = 0x0400
        w_base = 0x1000
        out_base = 0x2000
        unmapped_epi_base = 0x00003F00

        mem[in_base : in_base + x_full.nbytes] = x_full.tobytes()
        w_bytes = pack_tile_weights(w_mat, cfg.simd_k)
        mem[w_base : w_base + len(w_bytes)] = w_bytes

        sentinel_val = 0x5A
        mem[out_base : out_base + out_stride_i32] = bytes([sentinel_val]) * out_stride_i32
        trace: dict = {}

        def tb():
            yield from _setup_gemm_csrs(
                dut,
                in_base=in_base,
                weight_base=w_base,
                epi_base=unmapped_epi_base,
                out_base=out_base,
                in_row_stride=in_stride,
                out_row_stride=out_stride_i32,
                k_len=tk,
                m_valid=tm,
                out_dtype=int(DType.INT32),
                accum_init=1,
                accum_out=1,
            )
            res = yield from _kick_and_wait_fast(dut)
            self.assertEqual(res["dma_err"], 0)
            self.assertEqual(res["cfg_err"], 0)
            for rc in trace["rd_cmds"]:
                self.assertNotEqual(rc["base"], unmapped_epi_base)
            self.assertEqual(len(trace["wr_cmds"]), 1)
            self.assertEqual(trace["wr_cmds"][0]["row_bytes"], tn * 4)
            self.assertEqual(trace["wr_cmds"][0]["num_rows"], tm)

            got_row = np.frombuffer(mem[out_base : out_base + tn * 4], dtype="<i4")
            np.testing.assert_array_equal(got_row, acc_np[0])
            pad_slice = mem[out_base + tn * 4 : out_base + out_stride_i32]
            self.assertEqual(pad_slice, bytes([sentinel_val]) * (out_stride_i32 - tn * 4))
            self.assertGreater(trace["wr_stall_cycles"], 0)

        responder = _make_wr_backpressure_dma_responder(
            dut,
            mem,
            wr_ready_pattern=(1, 0, 1, 1, 1),
            trace=trace,
        )
        run_simulation(dut, [tb(), responder()])
        self._assert_sync_bram_and_zero_packer_bram(dut)

    def test_gemm_2kt_kchunk_and_i8_regression(self):
        """2 K-tiles `INT8xINT8 -> INT32` (`accum_out=0` then `1`, zero EPI) + `INT8 -> INT8` regression."""
        cfg = HardwareConfig(
            tile_m=1,
            tile_n=4,
            tile_k=4,
            simd_k=4,
            lanes_n=2,
            dma_bus_width=32,
            features=HWFeature.CORE_BASE,
        )
        dut = TileEngine(cfg, cmdq_depth=2)
        rng = np.random.default_rng(20270103)
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        in_stride = 2 * tk + 4
        out_stride_i32 = tn * 4 + 4
        x_full = rng.integers(-128, 128, size=(tm, in_stride), dtype=np.int8)
        w_mat = rng.integers(-128, 128, size=(tn, 2 * tk), dtype=np.int8)
        x_kt0 = np.ascontiguousarray(x_full[:, :tk])
        w_kt0 = np.ascontiguousarray(w_mat[:, :tk])
        x_kt1 = np.ascontiguousarray(x_full[:, tk : 2 * tk])
        w_kt1 = np.ascontiguousarray(w_mat[:, tk : 2 * tk])

        acc_np_2kt = (
            x_full[:, : 2 * tk].astype(np.int32) @ w_mat.astype(np.int32).T
        ).astype(np.int32)
        acc_c0, out_c0 = emulate_single_tile(
            x_kt0,
            _pack_w_for_emulator(w_kt0, cfg.simd_k),
            b"",
            tile_m=tm,
            tile_n=tn,
            simd_k=cfg.simd_k,
            per_channel=False,
            out_zp=0,
            clamp_min=-128,
            clamp_max=127,
            accum_init=True,
            accum_out=False,
            out_dtype=int(DType.INT32),
            tile_k=tk,
        )
        self.assertIsNone(out_c0)
        _, y_emu_2kt = emulate_single_tile(
            x_kt1,
            _pack_w_for_emulator(w_kt1, cfg.simd_k),
            b"",
            tile_m=tm,
            tile_n=tn,
            simd_k=cfg.simd_k,
            per_channel=False,
            out_zp=0,
            clamp_min=-128,
            clamp_max=127,
            accum_init=False,
            accum_out=True,
            prev_acc_i32=acc_c0,
            out_dtype=int(DType.INT32),
            tile_k=tk,
        )
        np.testing.assert_array_equal(acc_np_2kt, y_emu_2kt)

        acc_np_1kt = (x_kt0.astype(np.int32) @ w_kt0.astype(np.int32).T).astype(np.int32)
        bias = np.full((tn,), int(rng.integers(-2000, 2000)), dtype=np.int32)
        m_val, s_val = quantize_multiplier(np.array([float(rng.uniform(0.002, 0.02))]))
        mult = np.full((tn,), int(m_val[0]), dtype=np.int32)
        shift = np.full((tn,), int(s_val[0]), dtype=np.int32)
        y_ref_i8 = requantize_int32(
            acc_np_1kt,
            bias[None, :],
            mult[None, :],
            shift[None, :],
            zp_out=-7,
            clamp_min=-120,
            clamp_max=120,
        )

        mem = bytearray(16384)
        in_base, w0_base, w1_base, epi_base = 0x0400, 0x0800, 0x0A00, 0x0C00
        out_i32_base, out_i8_base = 0x1000, 0x1400
        unmapped_epi_base = 0x00003F00
        mem[in_base : in_base + x_full.nbytes] = x_full.tobytes()
        w0_bytes = pack_tile_weights(w_kt0, cfg.simd_k)
        w1_bytes = pack_tile_weights(w_kt1, cfg.simd_k)
        mem[w0_base : w0_base + len(w0_bytes)] = w0_bytes
        mem[w1_base : w1_base + len(w1_bytes)] = w1_bytes
        epi_bytes = pack_epilogue_table(bias, mult, shift)
        mem[epi_base : epi_base + len(epi_bytes)] = epi_bytes
        sentinel_val = 0x5A
        mem[out_i32_base : out_i32_base + tm * out_stride_i32] = bytes([sentinel_val]) * (tm * out_stride_i32)
        trace: dict = {}

        def tb():
            # 1a) Chunk 0: accum_init=1, accum_out=0 (stays in accumulator, zero writes, zero EPI reads)
            yield from _setup_gemm_csrs(
                dut,
                in_base=in_base,
                weight_base=w0_base,
                epi_base=unmapped_epi_base,
                out_base=0,
                in_row_stride=in_stride,
                out_row_stride=0,
                k_len=tk,
                m_valid=tm,
                out_dtype=int(DType.INT32),
                accum_init=1,
                accum_out=0,
            )
            res0 = yield from _kick_and_wait_fast(dut)
            self.assertEqual(res0["dma_err"], 0)
            self.assertEqual(res0["cfg_err"], 0)
            self.assertEqual(len(trace["wr_cmds"]), 0)

            # 1b) Chunk 1: accum_init=0, accum_out=1 (drains raw INT32, 2 rows with non-tight stride)
            yield from _setup_gemm_csrs(
                dut,
                in_base=in_base + tk,
                weight_base=w1_base,
                epi_base=unmapped_epi_base,
                out_base=out_i32_base,
                in_row_stride=in_stride,
                out_row_stride=out_stride_i32,
                k_len=tk,
                m_valid=tm,
                out_dtype=int(DType.INT32),
                accum_init=0,
                accum_out=1,
            )
            res1 = yield from _kick_and_wait_fast(dut)
            self.assertEqual(res1["dma_err"], 0)
            self.assertEqual(res1["cfg_err"], 0)
            for rc in trace["rd_cmds"]:
                self.assertNotEqual(rc["base"], unmapped_epi_base)
            self.assertEqual(len(trace["wr_cmds"]), 1)
            self.assertEqual(trace["wr_cmds"][0]["row_bytes"], tn * 4)
            self.assertEqual(trace["wr_cmds"][0]["num_rows"], tm)
            for r in range(tm):
                row_off = out_i32_base + r * out_stride_i32
                got_row = np.frombuffer(mem[row_off : row_off + tn * 4], dtype="<i4")
                np.testing.assert_array_equal(got_row, acc_np_2kt[r])
                pad_slice = mem[row_off + tn * 4 : row_off + out_stride_i32]
                self.assertEqual(pad_slice, bytes([sentinel_val]) * (out_stride_i32 - tn * 4))

            # 2) Standard INT8 -> INT8 GEMM regression on the same engine immediately afterward
            yield from _setup_gemm_csrs(
                dut,
                in_base=in_base,
                weight_base=w0_base,
                epi_base=epi_base,
                out_base=out_i8_base,
                in_row_stride=in_stride,
                out_row_stride=tn,
                k_len=tk,
                m_valid=1,
                out_dtype=int(DType.INT8),
                accum_init=1,
                accum_out=1,
                per_channel=0,
                out_zp=-7,
                clamp_min=-120,
                clamp_max=120,
            )
            res2 = yield from _kick_and_wait_fast(dut)
            self.assertEqual(res2["dma_err"], 0)
            self.assertEqual(res2["cfg_err"], 0)
            self.assertEqual(trace["wr_cmds"][1]["row_bytes"], tn)
            got = np.frombuffer(mem[out_i8_base : out_i8_base + tn], dtype=np.int8)
            np.testing.assert_array_equal(got, y_ref_i8[0])

        responder = _make_wr_backpressure_dma_responder(
            dut, mem, wr_ready_pattern=(1,), trace=trace
        )
        run_simulation(dut, [tb(), responder()])

    def test_gemm_w4a8_group_quant_to_i32_256b_zero_epi_reads(self):
        """256-bit bus (`1` beat per `8` lanes), `CORE_BASE|LOWBIT`: W4A8 GROUP_QUANT (`asym_w_zp=1`) -> INT32."""
        cfg = HardwareConfig(
            tile_m=1,
            tile_n=32,
            tile_k=32,
            simd_k=4,
            lanes_n=8,
            dma_bus_width=256,
            features=HWFeature.CORE_BASE | HWFeature.LOWBIT,
            small_ram_style="block",
        )
        self.assertTrue(bool(cfg.dtype_mask & (1 << int(DType.INT32))))
        dut = TileEngine(cfg, cmdq_depth=2)
        self.assertEqual(dut.drain_lanes, 8)
        self.assertFalse(dut.has_pointwise)

        rng = np.random.default_rng(20270102)
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        k_len = tk              # 1 K-tile, 1 group of size TK=32 (grp_kt_sh = 0)
        group_size = tk
        m_valid = 1
        in_stride = k_len + 32
        out_stride_i32 = tn * 4 + 32

        x_full = rng.integers(-128, 128, size=(tm, in_stride), dtype=np.int8)
        w4_s4 = rng.integers(-8, 8, size=(tn, k_len), dtype=np.int8)
        g_mult = rng.integers(1, 300, size=(tn, k_len // group_size), dtype=np.int32)
        g_wzp = rng.integers(-8, 8, size=(tn, k_len // group_size), dtype=np.int32)

        # Bit-exact NumPy + emulate_single_tile references
        acc_np = np.zeros((m_valid, tn), dtype=np.int64)
        for g in range(k_len // group_size):
            k0, k1 = g * group_size, (g + 1) * group_size
            dot_g = x_full[:m_valid, k0:k1].astype(np.int64) @ (
                w4_s4[:, k0:k1].astype(np.int64) - g_wzp[:, g : g + 1].astype(np.int64)
            ).T
            acc_np = (acc_np + dot_g * g_mult[:, g][None, :].astype(np.int64)) & 0xFFFFFFFF
        acc_np_i32 = acc_np.astype(np.uint32).view(np.int32)

        _, y_emu = emulate_single_tile(
            np.ascontiguousarray(x_full[:, :k_len]),
            None,
            b"",
            tile_m=tm,
            tile_n=tn,
            simd_k=cfg.simd_k,
            per_channel=False,
            out_zp=0,
            clamp_min=-128,
            clamp_max=127,
            accum_init=True,
            accum_out=True,
            in_dtype=int(DType.INT8),
            w_dtype=int(DType.INT4),
            out_dtype=int(DType.INT32),
            asym_w_zp=True,
            tile_k=tk,
            w4_unpacked_nk=w4_s4,
            group_size=group_size,
            g_mult_ng=g_mult,
            g_wzp_ng=g_wzp,
        )
        np.testing.assert_array_equal(acc_np_i32, y_emu[:m_valid])

        mem = bytearray(32768)
        in_base = 0x0400
        w_base = 0x1000
        out_base = 0x3000
        mem[in_base : in_base + x_full.nbytes] = x_full.tobytes()
        w_bytes = _pack_w4_ntile_weights(
            w4_s4,
            cfg,
            is_uint4=False,
            group_size=group_size,
            g_mult=g_mult,
            g_wzp=g_wzp,
        )
        mem[w_base : w_base + len(w_bytes)] = w_bytes

        trace: dict = {}

        def tb():
            yield from _setup_gemm_csrs(
                dut,
                in_base=in_base,
                weight_base=w_base,
                epi_base=0,  # Unmapped / zero EPI base
                out_base=out_base,
                in_row_stride=in_stride,
                out_row_stride=out_stride_i32,
                k_len=k_len,
                m_valid=m_valid,
                in_dtype=int(DType.INT8),
                w_dtype=int(DType.INT4),
                out_dtype=int(DType.INT32),
                accum_init=1,
                accum_out=1,
                asym_w_zp=1,
                modifier=1,     # GROUP_QUANT
                window_cfg=0,   # grp_kt_sh = 0 (group_size = TK)
            )
            res = yield from _kick_and_wait_fast(dut)
            self.assertEqual(res["dma_err"], 0)
            self.assertEqual(res["cfg_err"], 0)

            # Assert ZERO EPI reads (epi_base=0 never issued on rd_cmd)
            for rc in trace["rd_cmds"]:
                self.assertNotEqual(rc["base"], 0)
            self.assertEqual(len(trace["wr_cmds"]), 1)
            self.assertEqual(trace["wr_cmds"][0]["row_bytes"], tn * 4)
            self.assertEqual(trace["wr_cmds"][0]["num_rows"], m_valid)

            for r in range(m_valid):
                row_off = out_base + r * out_stride_i32
                got_row = np.frombuffer(mem[row_off : row_off + tn * 4], dtype="<i4")
                np.testing.assert_array_equal(got_row, acc_np_i32[r])

        responder = _make_wr_backpressure_dma_responder(
            dut,
            mem,
            wr_ready_pattern=(1,),
            trace=trace,
        )
        run_simulation(dut, [tb(), responder()])
        self._assert_sync_bram_and_zero_packer_bram(dut)

    def test_negative_hw_descriptor_validation_int32(self):
        """Illegal `out_dtype == INT32` combinations and non-INT32 `dtype_mask` configs must set `cfg_err=1`."""
        cfg_full = HardwareConfig(
            tile_m=2,
            tile_n=4,
            tile_k=4,
            simd_k=2,
            lanes_n=2,
            dma_bus_width=32,
            features=HWFeature.POINTWISE,
        )
        dut_full = TileEngine(cfg_full, cmdq_depth=2)

        illegal_cases = [
            ("fused_lut", dict(fused_lut=1)),
            ("per_channel", dict(per_channel=1)),
            ("spatial_im2col", dict(spatial_im2col=1)),
            ("reuse_epi", dict(reuse_epi=1)),
            ("asym_w_zp_non_group", dict(asym_w_zp=1, modifier=0)),
            ("out_row_stride_too_small", dict(m_valid=2, out_row_stride=cfg_full.tile_n * 4 - 4)),
            ("non_gemm_elemwise_add", dict(op_mode=int(HWOpMode.ELEMWISE_ADD))),
            ("non_gemm_lut_act", dict(op_mode=int(HWOpMode.LUT_ACT))),
            ("non_gemm_bmm_dyn", dict(op_mode=int(HWOpMode.BMM_DYN))),
        ]

        def _apply_overrides(dut, overrides, *, restore=False):
            if "fused_lut" in overrides:
                yield dut.flags.fields.fused_lut.eq(0 if restore else overrides["fused_lut"])
            if "per_channel" in overrides:
                yield dut.flags.fields.per_channel.eq(0 if restore else overrides["per_channel"])
            if "spatial_im2col" in overrides:
                yield dut.flags.fields.spatial_im2col.eq(0 if restore else overrides["spatial_im2col"])
            if "reuse_epi" in overrides:
                yield dut.quant_cfg.fields.reuse_epi.eq(0 if restore else overrides["reuse_epi"])
            if "asym_w_zp" in overrides:
                yield dut.flags.fields.asym_w_zp.eq(0 if restore else overrides["asym_w_zp"])
            if "modifier" in overrides:
                yield dut.flags.fields.modifier_flag.eq(0 if restore else overrides["modifier"])
            if "out_row_stride" in overrides:
                yield dut.out_row_stride.storage.eq(
                    cfg_full.tile_n * 4 if restore else overrides["out_row_stride"]
                )
            if "op_mode" in overrides:
                yield dut.flags.fields.op_mode.eq(
                    int(HWOpMode.GEMM) if restore else overrides["op_mode"]
                )

        def tb_full():
            yield from _setup_gemm_csrs(
                dut_full,
                in_base=0x0400,
                weight_base=0x1000,
                epi_base=0x1800,
                out_base=0x1C00,
                in_row_stride=cfg_full.tile_k,
                out_row_stride=cfg_full.tile_n * 4,
                k_len=cfg_full.tile_k,
                m_valid=2,
                out_dtype=int(DType.INT32),
                accum_init=1,
                accum_out=1,
            )
            yield from _apply_overrides(dut_full, illegal_cases[0][1])
            yield
            for idx, (name, overrides) in enumerate(illegal_cases):
                yield dut_full.ctrl.fields.start.eq(1)
                yield
                yield dut_full.ctrl.fields.start.eq(0)
                yield
                yield from _apply_overrides(dut_full, overrides, restore=True)
                if idx + 1 < len(illegal_cases):
                    yield from _apply_overrides(dut_full, illegal_cases[idx + 1][1])
                yield
                self.assertEqual(int((yield dut_full.status.fields.cfg_err)), 1, f"Expected cfg_err=1 for illegal case {name}")
                self.assertEqual(int((yield dut_full.status.fields.dma_err)), 0, f"Unexpected dma_err=1 for illegal case {name}")
                self.assertEqual(int((yield dut_full.rd_cmd.valid)), 0)
                self.assertEqual(int((yield dut_full.wr_cmd.valid)), 0)

        run_simulation(dut_full, tb_full())

        # Non-INT32 dtype_mask config must also reject GEMM with out_dtype=INT32.
        cfg_no_i32 = HardwareConfig(
            tile_m=1,
            tile_n=4,
            tile_k=4,
            simd_k=2,
            lanes_n=2,
            dma_bus_width=32,
            features=HWFeature.CORE_BASE,
            supported_dtypes=(DType.INT8,),
        )
        self.assertEqual(cfg_no_i32.dtype_mask & (1 << int(DType.INT32)), 0)
        dut_no_i32 = TileEngine(cfg_no_i32, cmdq_depth=2)
        self.assertFalse(dut_no_i32.has_out_i32)

        def tb_no_i32():
            yield from _setup_gemm_csrs(
                dut_no_i32,
                in_base=0x0400,
                weight_base=0x1000,
                epi_base=0x1800,
                out_base=0x1C00,
                in_row_stride=cfg_no_i32.tile_k,
                out_row_stride=cfg_no_i32.tile_n * 4,
                k_len=cfg_no_i32.tile_k,
                m_valid=1,
                out_dtype=int(DType.INT32),
                accum_init=1,
                accum_out=1,
            )
            res = yield from _kick_and_wait_fast(dut_no_i32, max_cycles=10)
            self.assertEqual(res["cfg_err"], 1)
            self.assertEqual(int((yield dut_no_i32.rd_cmd.valid)), 0)
            self.assertEqual(int((yield dut_no_i32.wr_cmd.valid)), 0)

        run_simulation(dut_no_i32, tb_no_i32())


if __name__ == "__main__":
    unittest.main()
