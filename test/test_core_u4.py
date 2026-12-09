#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit U4 Verification Suite: SIMDPEArray, TileAccumulator, RequantEpilogue, TileEngine & Vivado xsim."""

import os
import shutil
import tempfile
import unittest
import subprocess

import numpy as np

from migen import *
from migen.fhdl import verilog

from litexnn.common import (
    ChannelEpilogue,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    quantize_multiplier,
    requantize_int32,
)
from litexnn.core import (
    RequantEpilogue,
    SIMDPEArray,
    TileEngine,
)


# Packing & Stream Testbench Helpers ---------------------------------------------------------------

def pack_tile_weights(w_nt_k: np.ndarray, simd_k: int) -> bytes:
    """Pack `[TN, K_LEN]` signed INT8 weights into hardware burst layout `[K_LEN // SIMD_K, TN, SIMD_K]`."""
    tn, k_len = w_nt_k.shape
    assert k_len % simd_k == 0
    w_steps = w_nt_k.reshape(tn, k_len // simd_k, simd_k).transpose(1, 0, 2)
    return np.ascontiguousarray(w_steps, dtype=np.int8).tobytes()


def pack_epilogue_table(bias_i32: np.ndarray, mult_i32: np.ndarray, rshift_u8: np.ndarray) -> bytes:
    """Serialize `TN` `ChannelEpilogue` records (`12 * TN` bytes little-endian)."""
    chunks = []
    for b, m, r in zip(bias_i32, mult_i32, rshift_u8):
        chunks.append(ChannelEpilogue(int(b), int(m), int(r)).pack())
    return b"".join(chunks)


def read_mem_bytes(mem_bytes: bytearray, addr: int, nbytes: int) -> int:
    """Read little-endian integer of `nbytes` width from byte-addressable bytearray."""
    raw = bytes(mem_bytes[addr : addr + nbytes])
    if len(raw) < nbytes:
        raw = raw + b"\x00" * (nbytes - len(raw))
    return int.from_bytes(raw, byteorder="little", signed=False)


def write_mem_bytes(mem_bytes: bytearray, addr: int, val: int, nbytes: int) -> None:
    """Write little-endian integer of `nbytes` width into byte-addressable bytearray."""
    mem_bytes[addr : addr + nbytes] = int(val).to_bytes(nbytes, byteorder="little", signed=False)


def make_stream_dma_responder(dut: TileEngine, mem_bytes: bytearray, seed: int = 0, stall_prob: float = 0.0):
    """Passive Migen simulation coroutine driving `TileEngine` stream ports directly (bus-free U4 test)."""
    rng       = np.random.default_rng(seed)
    dma_bytes = dut.cfg.dma_bus_width // 8

    @passive
    def responder():
        rd_beats     = []
        wr_addrs     = []
        wr_drain_cnt = 0

        while True:
            stalled_rd_cmd  = (stall_prob > 0.0) and (rng.random() < stall_prob)
            stalled_rd_data = (stall_prob > 0.0) and (rng.random() < stall_prob)
            stalled_wr_cmd  = (stall_prob > 0.0) and (rng.random() < stall_prob)
            stalled_wr_data = (stall_prob > 0.0) and (rng.random() < stall_prob)

            can_accept_rd_cmd = (len(rd_beats) == 0) and (not stalled_rd_cmd)
            can_send_rd_data  = (len(rd_beats) > 0) and (not stalled_rd_data)
            can_accept_wr_cmd = (len(wr_addrs) == 0) and (wr_drain_cnt == 0) and (not stalled_wr_cmd)
            can_accept_wr_dat = (len(wr_addrs) > 0) and (not stalled_wr_data)

            yield dut.rd_cmd.ready.eq(1 if can_accept_rd_cmd else 0)
            yield dut.wr_cmd.ready.eq(1 if can_accept_wr_cmd else 0)
            yield dut.wr_data.ready.eq(1 if can_accept_wr_dat else 0)
            yield dut.wr_done.eq(1 if (len(wr_addrs) == 0 and wr_drain_cnt == 0) else 0)

            if can_send_rd_data:
                addr, is_last = rd_beats[0]
                yield dut.rd_data.valid.eq(1)
                yield dut.rd_data.data.eq(read_mem_bytes(mem_bytes, addr, dma_bytes))
                yield dut.rd_data.last.eq(1 if is_last else 0)
            else:
                yield dut.rd_data.valid.eq(0)
                yield dut.rd_data.last.eq(0)

            yield

            if (yield dut.rd_cmd.valid) and (yield dut.rd_cmd.ready):
                base   = (yield dut.rd_cmd.base)
                rbytes = (yield dut.rd_cmd.row_bytes)
                nrows  = (yield dut.rd_cmd.num_rows)
                stride = (yield dut.rd_cmd.row_stride)
                wprow  = rbytes // dma_bytes
                for r in range(nrows):
                    for c in range(wprow):
                        is_last = (r == nrows - 1) and (c == wprow - 1)
                        rd_beats.append((base + r * stride + c * dma_bytes, is_last))

            if (yield dut.rd_data.valid) and (yield dut.rd_data.ready):
                rd_beats.pop(0)

            if (yield dut.wr_cmd.valid) and (yield dut.wr_cmd.ready):
                base   = (yield dut.wr_cmd.base)
                rbytes = (yield dut.wr_cmd.row_bytes)
                nrows  = (yield dut.wr_cmd.num_rows)
                stride = (yield dut.wr_cmd.row_stride)
                wprow  = rbytes // dma_bytes
                for r in range(nrows):
                    for c in range(wprow):
                        wr_addrs.append(base + r * stride + c * dma_bytes)

            if (yield dut.wr_data.valid) and (yield dut.wr_data.ready):
                waddr = wr_addrs.pop(0)
                wval  = (yield dut.wr_data.data)
                write_mem_bytes(mem_bytes, waddr, wval, dma_bytes)
                if len(wr_addrs) == 0:
                    wr_drain_cnt = 3 if stall_prob > 0.0 else 0
            elif wr_drain_cnt > 0:
                wr_drain_cnt -= 1

    return responder


# Unit U4 Test Cases -------------------------------------------------------------------------------

class TestCoreU4(unittest.TestCase):
    def test_simd_pe_array_signed_extremes(self):
        simd_k  = 8
        lanes_n = 8
        dut     = SIMDPEArray(simd_k=simd_k, lanes_n=lanes_n, tag_width=10)

        rng    = np.random.default_rng(42)
        n_vecs = 24
        acts   = rng.integers(-128, 128, size=(n_vecs, simd_k), dtype=np.int8)
        ws     = rng.integers(-128, 128, size=(n_vecs, lanes_n, simd_k), dtype=np.int8)

        # Inject explicit signed boundary vectors (`-128 * -128`, `-128 * -127`, `127 * 127`, `-128 * 127`).
        acts[0, :]   = -128
        ws[0, 0, :]  = -127
        ws[0, 1, :]  = -128
        ws[0, 2, :]  = 127
        acts[1, :]   = 127
        ws[1, 0, :]  = 127
        ws[1, 1, :]  = -128

        expected = np.einsum("vk,vlk->vl", acts.astype(np.int32), ws.astype(np.int32))
        got_rows = []
        got_tags = []

        def tb():
            for i in range(n_vecs + 4):
                if i < n_vecs:
                    act_word = int.from_bytes(acts[i].tobytes(), "little", signed=False)
                    yield dut.valid_i.eq(1)
                    yield dut.tag_i.eq(100 + i)
                    yield dut.act_vec.eq(act_word)
                    for l in range(lanes_n):
                        w_word = int.from_bytes(ws[i, l].tobytes(), "little", signed=False)
                        yield dut.w_lanes[l].eq(w_word)
                else:
                    yield dut.valid_i.eq(0)

                yield

                if (yield dut.valid_o):
                    got_tags.append((yield dut.tag_o))
                    row = []
                    for l in range(lanes_n):
                        row.append((yield dut.sums_o[l]))
                    got_rows.append(row)

        run_simulation(dut, tb())
        self.assertEqual(got_tags, [100 + i for i in range(n_vecs)])
        np.testing.assert_array_equal(np.asarray(got_rows, dtype=np.int32), expected)

    def test_requant_epilogue_edges_and_backpressure(self):
        dut = RequantEpilogue()
        rng = np.random.default_rng(77)

        # Combine targeted edge vectors (`rshift=0`, `rshift=31..46`, huge +/- accumulators, ties)
        # with 128 random vectors.
        edge_cases = [
            # (acc_i32, bias_i32, mult_i32, rshift_u8)
            (0,            0,           1073741824, 31),
            (16256 * 64,   -50000,      1500000000, 31),
            (-16256 * 64,  50000,       1500000000, 31),
            (123,          -23,         2,          0),   # rshift == 0 edge
            (-123,         23,          3,          0),   # negative rshift == 0 edge
            (2147483647,   2147483647,  2147483647, 45),  # 33-bit positive sum overflow test!
            (-2147483648,  -2147483648, 2147483647, 45),  # 33-bit negative sum overflow test!
            (1,            0,           1073741824, 31),  # Exact +0.5 tie
            (-1,           0,           1073741824, 31),  # Exact -0.5 tie
            (500000,       12345,       1987654321, 38),
            (-500000,      -12345,      1987654321, 42),
            (999999,       0,           1800000000, 62),
        ]

        n_rand = 128
        rand_acc   = rng.integers(-2_000_000, 2_000_000, size=n_rand, dtype=np.int32)
        rand_bias  = rng.integers(-500_000,   500_000,   size=n_rand, dtype=np.int32)
        scales     = rng.uniform(1e-5, 0.25, size=n_rand)
        rand_mult, rand_shift = quantize_multiplier(scales)

        all_acc   = np.array([c[0] for c in edge_cases] + rand_acc.tolist(),   dtype=np.int32)
        all_bias  = np.array([c[1] for c in edge_cases] + rand_bias.tolist(),  dtype=np.int32)
        all_mult  = np.array([c[2] for c in edge_cases] + rand_mult.tolist(),  dtype=np.int32)
        all_shift = np.array([c[3] for c in edge_cases] + rand_shift.tolist(), dtype=np.uint8)

        zp_out    = -24
        clamp_min = -24  # Fused ReLU at asymmetric zero-point `zp_out = -24`
        clamp_max = 120

        golden = requantize_int32(
            all_acc, all_bias, all_mult, all_shift,
            zp_out=zp_out, clamp_min=clamp_min, clamp_max=clamp_max,
        )

        got_vals  = []
        got_lasts = []

        def tb():
            yield dut.zp_out.eq(zp_out)
            yield dut.clamp_min.eq(clamp_min)
            yield dut.clamp_max.eq(clamp_max)
            idx = 0
            total = len(all_acc)

            for cyc in range(total * 6 + 40):
                in_stall  = (rng.random() < 0.35)
                out_ready = (rng.random() > 0.35)

                yield dut.source.ready.eq(1 if out_ready else 0)
                if idx < total and not in_stall:
                    yield dut.sink.valid.eq(1)
                    yield dut.sink.last.eq(1 if idx == (total - 1) else 0)
                    yield dut.sink.acc_i32.eq(int(all_acc[idx]))
                    yield dut.sink.bias_i32.eq(int(all_bias[idx]))
                    yield dut.sink.mult_i32.eq(int(all_mult[idx]))
                    yield dut.sink.rshift_u8.eq(int(all_shift[idx]))
                else:
                    yield dut.sink.valid.eq(0)
                    yield dut.sink.last.eq(0)

                yield

                if (yield dut.sink.valid) and (yield dut.sink.ready):
                    idx += 1
                if (yield dut.source.valid) and (yield dut.source.ready):
                    got_vals.append((yield dut.source.q_i8))
                    got_lasts.append((yield dut.source.last))
                if len(got_vals) == total:
                    break

        run_simulation(dut, tb())
        self.assertEqual(len(got_vals), len(golden))
        self.assertEqual(got_lasts[:-1], [0] * (len(golden) - 1))
        self.assertEqual(got_lasts[-1], 1)
        np.testing.assert_array_equal(np.asarray(got_vals, dtype=np.int8), golden)

    def _run_tile_engine_case(
        self,
        cfg: HardwareConfig,
        k_len: int,
        k_chunks: int = 1,
        per_channel: bool = True,
        stall_prob: float = 0.0,
        zp_x: int = -35,
        zp_y: int = -128,
        clamp_min: int = -128,
        clamp_max: int = 127,
        seed: int = 101,
    ) -> tuple[np.ndarray, int, int]:
        rng = np.random.default_rng(seed)
        tm, tn = cfg.tile_m, cfg.tile_n

        in_stride  = k_len + 32
        out_stride = tn + 32

        x_full = rng.integers(-128, 128, size=(tm + 2, in_stride), dtype=np.int8)
        w_mat  = rng.integers(-127, 128, size=(tn, k_len), dtype=np.int8)
        b_i32  = rng.integers(-10_000, 10_000, size=(tn,), dtype=np.int32)

        # Inject explicit extreme corners into row 0 / channel 0.
        x_full[0, :cfg.simd_k] = -128
        w_mat[0, :cfg.simd_k]  = -127

        eff_bias = b_i32 - zp_x * w_mat.astype(np.int32).sum(axis=1)
        if per_channel:
            scales = rng.uniform(0.0005, 0.03, size=(tn,))
        else:
            eff_bias[:] = eff_bias[0]
            scales = np.full((tn,), 0.0085, dtype=np.float64)
        mult_i32, rshift_u8 = quantize_multiplier(scales)

        # Golden reference via `common.requantize_int32`.
        x_tile = x_full[:tm, :k_len]
        acc_ref = x_tile.astype(np.int32) @ w_mat.astype(np.int32).T
        y_ref   = requantize_int32(
            acc_ref,
            eff_bias[None, :],
            mult_i32[None, :],
            rshift_u8[None, :],
            zp_out=zp_y,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
        )

        # Build byte-addressable memory image.
        mem_bytes   = bytearray(65536)
        in_base     = 0x0400
        weight_base = 0x2000
        epi_base    = 0x6000
        out_base    = 0x8000

        x_bytes = x_full.tobytes()
        mem_bytes[in_base : in_base + len(x_bytes)] = x_bytes

        # Pre-fill output region with sentinel `0x5A` to ensure non-tile stride padding is untouched.
        sentinel = np.full((tm + 2, out_stride), 0x5A, dtype=np.int8)
        mem_bytes[out_base : out_base + sentinel.nbytes] = sentinel.tobytes()

        epi_bytes = pack_epilogue_table(eff_bias, mult_i32, rshift_u8)
        mem_bytes[epi_base : epi_base + len(epi_bytes)] = epi_bytes

        chunk_k = k_len // k_chunks
        assert chunk_k % cfg.tile_k == 0
        for c in range(k_chunks):
            w_chunk_bytes = pack_tile_weights(w_mat[:, c * chunk_k : (c + 1) * chunk_k], cfg.simd_k)
            w_off = weight_base + c * len(w_chunk_bytes)
            mem_bytes[w_off : w_off + len(w_chunk_bytes)] = w_chunk_bytes

        dut = TileEngine(cfg)
        responder = make_stream_dma_responder(dut, mem_bytes, seed=seed + 7, stall_prob=stall_prob)

        perf_total = [0, 0]

        def tb():
            # Verify HW_CAPS CSR defaults.
            self.assertEqual((yield dut.caps0.status), cfg.hw_caps_word0)
            self.assertEqual((yield dut.caps1.status), cfg.hw_caps_word1)
            self.assertEqual((yield dut.dtype_mask.status), cfg.dtype_mask)

            yield dut.in_row_stride.storage.eq(in_stride)
            yield dut.out_row_stride.storage.eq(out_stride)
            yield dut.epi_base.storage.eq(epi_base)
            yield dut.out_base.storage.eq(out_base)
            yield dut.quant_cfg.fields.out_zp.eq(zp_y & 0xFF)
            yield dut.quant_cfg.fields.clamp_min.eq(clamp_min & 0xFF)
            yield dut.quant_cfg.fields.clamp_max.eq(clamp_max & 0xFF)
            yield dut.irq_enable.fields.fence_done.eq(1)

            for c in range(k_chunks):
                is_first = (c == 0)
                is_last  = (c == k_chunks - 1)
                yield dut.flags.fields.accum_init.eq(1 if is_first else 0)
                yield dut.flags.fields.accum_out.eq(1 if is_last else 0)
                yield dut.flags.fields.per_channel.eq(1 if per_channel else 0)
                yield dut.flags.fields.in_dtype.eq(int(DType.INT8))
                yield dut.flags.fields.w_dtype.eq(int(DType.INT8))
                yield dut.in_base.storage.eq(in_base + c * chunk_k)
                yield dut.weight_base.storage.eq(weight_base + c * (tn * chunk_k))
                yield dut.k_len.storage.eq(chunk_k)
                yield

                # Pulse `ctrl.start` for 1 cycle.
                yield dut.ctrl.fields.start.eq(1)
                yield
                yield dut.ctrl.fields.start.eq(0)
                yield

                for _ in range(25000):
                    if (yield dut.status.fields.done) and not (yield dut.status.fields.busy):
                        break
                    yield

                self.assertEqual((yield dut.status.fields.done), 1)
                self.assertEqual((yield dut.status.fields.busy), 0)
                self.assertEqual((yield dut.status.fields.dma_err), 0)
                self.assertEqual((yield dut.status.fields.cfg_err), 0)
                # v4 Phase 1B abolishes single-tile `status.done` IRQ storms (`irq` stays 0 on single-tile done).
                self.assertEqual((yield dut.irq), 0)
                perf_total[0] += (yield dut.perf_cycles.status)
                perf_total[1] += (yield dut.perf_stall_cycles.status)

        run_simulation(dut, [tb(), responder()])

        out_full = np.frombuffer(
            bytes(mem_bytes[out_base : out_base + sentinel.nbytes]), dtype=np.int8
        ).reshape(tm + 2, out_stride)

        np.testing.assert_array_equal(out_full[:tm, :tn], y_ref)
        # Confirm strided columns outside `[0:TN]` and trailing rows `[TM:]` were untouched.
        self.assertTrue(np.all(out_full[:tm, tn:] == 0x5A))
        self.assertTrue(np.all(out_full[tm:, :] == 0x5A))
        return out_full[:tm, :tn].copy(), perf_total[0], perf_total[1]

    def test_tile_engine_configs_per_channel_and_per_tensor(self):
        # Fast parameterized `4x8x8` @ 64-bit, default `16x16x16` @ 128-bit, and `8x8x8` @ 32-bit.
        configs = [
            HardwareConfig(tile_m=4,  tile_n=8,  tile_k=8,  simd_k=4, lanes_n=4, dma_bus_width=64),
            HardwareConfig(tile_m=8,  tile_n=8,  tile_k=8,  simd_k=4, lanes_n=4, dma_bus_width=32),
            HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128),
        ]
        for idx, cfg in enumerate(configs):
            self._run_tile_engine_case(
                cfg=cfg,
                k_len=cfg.tile_k * 2,
                per_channel=(idx % 2 == 0),
                zp_x=-40 if idx == 0 else 17,
                zp_y=-128 if idx == 2 else -10,
                clamp_min=-10 if idx == 1 else -128,
                clamp_max=120 if idx == 1 else 127,
                seed=200 + idx,
            )

    def test_tile_engine_multi_k_chunk_bit_exact(self):
        cfg = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128)
        single_out, _, _ = self._run_tile_engine_case(
            cfg=cfg, k_len=48, k_chunks=1, per_channel=True, seed=333
        )
        chunked_out, _, _ = self._run_tile_engine_case(
            cfg=cfg, k_len=48, k_chunks=3, per_channel=True, seed=333
        )
        np.testing.assert_array_equal(chunked_out, single_out)

    def test_tile_engine_random_stalls_and_perf_counters(self):
        cfg = HardwareConfig(tile_m=8, tile_n=8, tile_k=8, simd_k=4, lanes_n=4, dma_bus_width=64)
        clean_out, clean_cyc, clean_stalls = self._run_tile_engine_case(
            cfg=cfg, k_len=24, k_chunks=1, stall_prob=0.0, seed=444
        )
        stall_out, stall_cyc, stall_cnt = self._run_tile_engine_case(
            cfg=cfg, k_len=24, k_chunks=1, stall_prob=0.45, seed=444
        )
        np.testing.assert_array_equal(stall_out, clean_out)
        self.assertEqual(clean_stalls, 0)
        self.assertGreater(stall_cnt, 0)
        self.assertGreater(stall_cyc, clean_cyc)

    def test_tile_engine_dynamic_m_valid_and_pingpong(self):
        cfg = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128)
        rng = np.random.default_rng(202604)
        tm, tn = cfg.tile_m, cfg.tile_n
        k_len  = 64  # 4 K-tiles of 16 -> exercises Ping-Pong double buffering + parallel epilogue drain

        in_stride  = k_len + 32
        out_stride = tn + 32

        x_full = rng.integers(-128, 128, size=(tm + 2, in_stride), dtype=np.int8)
        w_mat  = rng.integers(-127, 128, size=(tn, k_len), dtype=np.int8)
        b_i32  = rng.integers(-10_000, 10_000, size=(tn,), dtype=np.int32)

        zp_x      = -23
        zp_y      = -64
        clamp_min = -64
        clamp_max = 120

        eff_bias = b_i32 - zp_x * w_mat.astype(np.int32).sum(axis=1)
        scales   = rng.uniform(0.0005, 0.025, size=(tn,))
        mult_i32, rshift_u8 = quantize_multiplier(scales)

        acc_ref = x_full[:tm, :k_len].astype(np.int32) @ w_mat.astype(np.int32).T
        y_ref   = requantize_int32(
            acc_ref,
            eff_bias[None, :],
            mult_i32[None, :],
            rshift_u8[None, :],
            zp_out=zp_y,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
        )

        mem_bytes   = bytearray(65536)
        in_base     = 0x0400
        weight_base = 0x2000
        epi_base    = 0x6000
        out_region  = 0x8000
        slot_step   = 0x0800

        x_bytes = x_full.tobytes()
        mem_bytes[in_base : in_base + len(x_bytes)] = x_bytes

        w_bytes = pack_tile_weights(w_mat, cfg.simd_k)
        mem_bytes[weight_base : weight_base + len(w_bytes)] = w_bytes

        epi_bytes = pack_epilogue_table(eff_bias, mult_i32, rshift_u8)
        mem_bytes[epi_base : epi_base + len(epi_bytes)] = epi_bytes

        # Test backward-compatible `0` (=16), explicit `16`, and partial `m_valid` = `1, 3, 7, 15`.
        m_cases  = [0, 16, 1, 3, 7, 15]
        sentinel = np.full((tm + 2, out_stride), 0x5A, dtype=np.int8)
        for idx in range(len(m_cases) + 1):
            ob = out_region + idx * slot_step
            mem_bytes[ob : ob + sentinel.nbytes] = sentinel.tobytes()

        dut = TileEngine(cfg)
        responder = make_stream_dma_responder(dut, mem_bytes, seed=909, stall_prob=0.0)
        cycles_by_m: dict[int, int] = {}

        def tb():
            yield dut.in_base.storage.eq(in_base)
            yield dut.weight_base.storage.eq(weight_base)
            yield dut.epi_base.storage.eq(epi_base)
            yield dut.in_row_stride.storage.eq(in_stride)
            yield dut.out_row_stride.storage.eq(out_stride)
            yield dut.k_len.storage.eq(k_len)
            yield dut.quant_cfg.fields.out_zp.eq(zp_y & 0xFF)
            yield dut.quant_cfg.fields.clamp_min.eq(clamp_min & 0xFF)
            yield dut.quant_cfg.fields.clamp_max.eq(clamp_max & 0xFF)
            yield dut.flags.fields.accum_init.eq(1)
            yield dut.flags.fields.accum_out.eq(1)
            yield dut.flags.fields.per_channel.eq(1)
            yield dut.flags.fields.in_dtype.eq(int(DType.INT8))
            yield dut.flags.fields.w_dtype.eq(int(DType.INT8))

            for idx, m_cfg in enumerate(m_cases):
                yield dut.out_base.storage.eq(out_region + idx * slot_step)
                yield dut.flags.fields.m_valid.eq(m_cfg)
                yield

                yield dut.ctrl.fields.start.eq(1)
                yield
                yield dut.ctrl.fields.start.eq(0)
                yield

                for _ in range(25000):
                    if (yield dut.status.fields.done) and not (yield dut.status.fields.busy):
                        break
                    yield

                self.assertEqual((yield dut.status.fields.done), 1)
                self.assertEqual((yield dut.status.fields.busy), 0)
                self.assertEqual((yield dut.status.fields.dma_err), 0)
                self.assertEqual((yield dut.status.fields.cfg_err), 0)
                cycles_by_m[m_cfg] = (yield dut.perf_cycles.status)

            # `m_valid = 17` (`> tile_m = 16`) must immediately flag `cfg_err == 1` and `done == 1`.
            yield dut.ctrl.fields.soft_reset.eq(1)
            yield
            yield dut.ctrl.fields.soft_reset.eq(0)
            yield
            err_out_base = out_region + len(m_cases) * slot_step
            yield dut.out_base.storage.eq(err_out_base)
            yield dut.flags.fields.m_valid.eq(17)
            yield
            yield dut.ctrl.fields.start.eq(1)
            yield
            yield dut.ctrl.fields.start.eq(0)
            yield
            for _ in range(16):
                if (yield dut.status.fields.done):
                    break
                yield
            self.assertEqual((yield dut.status.fields.cfg_err), 1)
            self.assertEqual((yield dut.status.fields.done), 1)

            yield dut.ctrl.fields.soft_reset.eq(1)
            yield
            yield dut.ctrl.fields.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut.status.fields.cfg_err), 0)
            self.assertEqual((yield dut.status.fields.done), 0)

        run_simulation(dut, [tb(), responder()])

        for idx, m_cfg in enumerate(m_cases):
            eff_m = tm if m_cfg == 0 else m_cfg
            ob = out_region + idx * slot_step
            out_arr = np.frombuffer(
                bytes(mem_bytes[ob : ob + sentinel.nbytes]), dtype=np.int8
            ).reshape(tm + 2, out_stride)
            np.testing.assert_array_equal(
                out_arr[:eff_m, :tn],
                y_ref[:eff_m, :],
                err_msg=f"0-ULP mismatch for m_valid={m_cfg}",
            )
            self.assertTrue(
                np.all(out_arr[eff_m:, :] == 0x5A),
                f"Trailing rows [{eff_m}:] overwritten for m_valid={m_cfg}",
            )
            self.assertTrue(
                np.all(out_arr[:eff_m, tn:] == 0x5A),
                f"Trailing columns [{tn}:] overwritten for m_valid={m_cfg}",
            )

        # Invalid `m_valid = 17` must not touch output memory.
        err_ob = out_region + len(m_cases) * slot_step
        err_arr = np.frombuffer(bytes(mem_bytes[err_ob : err_ob + sentinel.nbytes]), dtype=np.int8)
        self.assertTrue(np.all(err_arr == 0x5A))

        # `m_valid = 1` must take strictly fewer cycles than full `m_valid = 16` (and `0`).
        self.assertLess(cycles_by_m[1], cycles_by_m[16])
        self.assertLess(cycles_by_m[1], cycles_by_m[0])

    def test_tile_engine_cfg_error_and_soft_reset(self):
        cfg = HardwareConfig(tile_m=4, tile_n=8, tile_k=8, simd_k=4, lanes_n=4, dma_bus_width=64)
        dut = TileEngine(cfg)

        def tb():
            # `k_len = 5` is not a multiple of `tile_k = 8` -> must flag `cfg_err=1, done=1`.
            yield dut.k_len.storage.eq(5)
            yield dut.flags.fields.accum_out.eq(0)
            yield
            yield dut.ctrl.fields.start.eq(1)
            yield
            yield dut.ctrl.fields.start.eq(0)
            for _ in range(10):
                if (yield dut.status.fields.done):
                    break
                yield
            self.assertEqual((yield dut.status.fields.cfg_err), 1)
            self.assertEqual((yield dut.status.fields.done), 1)

            # `soft_reset` pulse clears error and done flags.
            yield dut.ctrl.fields.soft_reset.eq(1)
            yield
            yield dut.ctrl.fields.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut.status.fields.cfg_err), 0)
            self.assertEqual((yield dut.status.fields.done), 0)

        run_simulation(dut, tb())

    def test_sync_bram_fused_lut_reuse_and_first_last_beat_stalls(self):
        """Verify synchronous Block RAM `+1` beat alignment on `FUSED_LUT`, `REUSE_LUT`, `LUT_ACT` & odd `m_valid`."""
        cfg = HardwareConfig(
            tile_m=8, tile_n=8, tile_k=8, simd_k=4, lanes_n=4, dma_bus_width=64, features=HWFeature.CNN
        )
        rng = np.random.default_rng(20261206)
        tm, tn = cfg.tile_m, cfg.tile_n
        k_len  = 24  # 3 K-tiles -> tests Ping-Pong bank wrap + first/last beat boundaries

        in_stride  = k_len + 16
        out_stride = tn + 16

        x_full  = rng.integers(0, 256, size=(tm + 1, in_stride), dtype=np.uint8)
        w_mat   = rng.integers(0, 256, size=(tn, k_len), dtype=np.uint8)
        w_zp    = rng.integers(-64, 64, size=(tn,), dtype=np.int8)
        b_i32   = rng.integers(-8_000, 8_000, size=(tn,), dtype=np.int32)
        zp_x_u8 = 113
        zp_y_u8 = 90
        lut_a   = np.array([((i * 73 + 19) ^ 0xA5) & 0xFF for i in range(256)], dtype=np.uint8)
        lut_b   = np.array([((255 - i) ^ 0x3C) & 0xFF for i in range(256)], dtype=np.uint8)

        x_s8     = (x_full[:tm, :k_len].astype(np.int32) ^ 0x80) - 256 * (((x_full[:tm, :k_len].astype(np.int32) ^ 0x80) >= 128))
        w_s8     = (w_mat.astype(np.int32) ^ 0x80) - 256 * (((w_mat.astype(np.int32) ^ 0x80) >= 128))
        zp_x_s8  = int(np.int8(np.uint8(zp_x_u8 ^ 0x80)))
        zp_y_s8  = int(np.int8(np.uint8(zp_y_u8 ^ 0x80)))
        eff_bias = b_i32 - zp_x_s8 * (w_s8 - w_zp[:, None].astype(np.int32)).sum(axis=1)
        mult_i32, rshift_u8 = quantize_multiplier(rng.uniform(0.001, 0.02, size=(tn,)))

        raw_dot = x_s8 @ w_s8.T - x_s8.sum(axis=1, keepdims=True) * w_zp[None, :].astype(np.int32)
        q_pre_s8 = requantize_int32(
            raw_dot,
            eff_bias[None, :],
            mult_i32[None, :],
            rshift_u8[None, :],
            zp_out=zp_y_s8,
            clamp_min=-128,
            clamp_max=127,
        )
        q_pre_u8 = (q_pre_s8.view(np.uint8) ^ 0x80).astype(np.uint8)
        y_lut_a  = lut_a[q_pre_u8]
        y_lut_b  = lut_b[q_pre_u8]

        mem_bytes   = bytearray(65536)
        in_base     = 0x0400
        weight_base = 0x1000
        epi_base    = 0x2000
        lut_a_base  = 0x2400
        lut_b_base  = 0x2500
        out_slot0   = 0x3000
        out_slot1   = 0x3400
        out_slot2   = 0x3800

        mem_bytes[in_base : in_base + x_full.nbytes] = x_full.tobytes()
        w_u8_packed = pack_tile_weights(w_mat.view(np.int8), cfg.simd_k)
        mem_bytes[weight_base : weight_base + len(w_u8_packed)] = w_u8_packed
        epi_chunks = [
            ChannelEpilogue(int(b), int(m), int(r), int(z)).pack()
            for b, m, r, z in zip(eff_bias, mult_i32, rshift_u8, w_zp)
        ]
        epi_raw = b"".join(epi_chunks)
        mem_bytes[epi_base : epi_base + len(epi_raw)] = epi_raw
        mem_bytes[lut_a_base : lut_a_base + 256] = lut_a.tobytes()
        mem_bytes[lut_b_base : lut_b_base + 256] = lut_b.tobytes()

        sentinel = np.full((tm + 1, out_stride), 0xEE, dtype=np.uint8)
        for ob in (out_slot0, out_slot1, out_slot2):
            mem_bytes[ob : ob + sentinel.nbytes] = sentinel.tobytes()

        dut = TileEngine(cfg)
        responder = make_stream_dma_responder(dut, mem_bytes, seed=515, stall_prob=0.45)

        def _kick_and_wait():
            yield dut.ctrl.fields.start.eq(1)
            yield
            yield dut.ctrl.fields.start.eq(0)
            yield
            for _ in range(25000):
                if (yield dut.status.fields.done) and not (yield dut.status.fields.busy):
                    break
                yield
            self.assertEqual((yield dut.status.fields.done), 1)
            self.assertEqual((yield dut.status.fields.dma_err), 0)
            self.assertEqual((yield dut.status.fields.cfg_err), 0)

        def tb():
            yield dut.in_base.storage.eq(in_base)
            yield dut.weight_base.storage.eq(weight_base)
            yield dut.epi_base.storage.eq(epi_base)
            yield dut.in_row_stride.storage.eq(in_stride)
            yield dut.out_row_stride.storage.eq(out_stride)
            yield dut.k_len.storage.eq(k_len)
            yield dut.quant_cfg.fields.out_zp.eq(zp_y_u8)
            yield dut.quant_cfg.fields.clamp_min.eq(0)
            yield dut.quant_cfg.fields.clamp_max.eq(255)
            yield dut.pad_zp_cfg.storage.eq(zp_x_u8)

            # Pass 1: odd `m_valid = 5` GEMM (`UINT8` + `asym_w_zp` + `FUSED_LUT` loading `lut_a`).
            yield dut.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
            yield dut.flags.fields.accum_init.eq(1)
            yield dut.flags.fields.accum_out.eq(1)
            yield dut.flags.fields.per_channel.eq(1)
            yield dut.flags.fields.in_dtype.eq(int(DType.UINT8))
            yield dut.flags.fields.w_dtype.eq(int(DType.UINT8))
            yield dut.flags.fields.out_dtype.eq(int(DType.UINT8))
            yield dut.flags.fields.fused_lut.eq(1)
            yield dut.flags.fields.asym_w_zp.eq(1)
            yield dut.flags.fields.m_valid.eq(5)
            yield dut.in2_stride.storage.eq(lut_a_base)
            yield dut.window_cfg.storage.eq(0)
            yield dut.out_base.storage.eq(out_slot0)
            yield
            yield from _kick_and_wait()

            # Pass 2: `m_valid = 1` with `REUSE_LUT` bit (`quant_cfg[27]=1`) while pointing `in2_stride`
            # at `lut_b_base` -> must reuse cached `lut_a` without reloading `lut_b`!
            yield dut.flags.fields.m_valid.eq(1)
            yield dut.in2_stride.storage.eq(lut_b_base)
            yield dut.quant_cfg.fields.reuse_lut.eq(1)
            yield dut.out_base.storage.eq(out_slot1)
            yield
            yield from _kick_and_wait()

            # Pass 3: standalone `LUT_ACT` (`m_valid = 3`, `REUSE_LUT = 0`) loading `lut_b` on `x_full[:3, :16]`.
            yield dut.quant_cfg.fields.reuse_lut.eq(0)
            yield dut.flags.fields.op_mode.eq(int(HWOpMode.LUT_ACT))
            yield dut.flags.fields.fused_lut.eq(0)
            yield dut.flags.fields.asym_w_zp.eq(0)
            yield dut.flags.fields.m_valid.eq(3)
            yield dut.k_len.storage.eq(16)
            yield dut.spatial_cfg.storage.eq(0)
            yield dut.in2_stride.storage.eq(lut_b_base)
            yield dut.window_cfg.storage.eq(0)
            yield dut.out_base.storage.eq(out_slot2)
            yield
            yield from _kick_and_wait()

        run_simulation(dut, [tb(), responder()])

        out0 = np.frombuffer(bytes(mem_bytes[out_slot0 : out_slot0 + sentinel.nbytes]), dtype=np.uint8).reshape(tm + 1, out_stride)
        out1 = np.frombuffer(bytes(mem_bytes[out_slot1 : out_slot1 + sentinel.nbytes]), dtype=np.uint8).reshape(tm + 1, out_stride)
        out2 = np.frombuffer(bytes(mem_bytes[out_slot2 : out_slot2 + sentinel.nbytes]), dtype=np.uint8).reshape(tm + 1, out_stride)

        np.testing.assert_array_equal(out0[:5, :tn], y_lut_a[:5, :])
        self.assertTrue(np.all(out0[5:, :] == 0xEE))
        self.assertTrue(np.all(out0[:5, tn:] == 0xEE))

        np.testing.assert_array_equal(out1[:1, :tn], y_lut_a[:1, :])
        self.assertTrue(np.all(out1[1:, :] == 0xEE))

        np.testing.assert_array_equal(out2[:3, :16], lut_b[x_full[:3, :16]])
        self.assertTrue(np.all(out2[3:, :] == 0xEE))

    def test_sync_bram_memory_port_audit(self):
        """Verify all migrated table/tile/sub-engine memories use `async_read=False` and `<= 2` ports."""
        eng  = TileEngine(HardwareConfig(features=HWFeature.FULL))
        frag = eng.get_fragment()

        bram_prefixes = (
            "epi_bm_",
            "epi_sz_",
            "lut_mem_",
            "act_tile_mem_",
            "w_tile_bank",
            "pw_src1_mem",
            "pw_src2_mem",
            "sp_linebuf_mem",
            "dma_rsz_pix_mem",
            "norm_row_mem",
            "norm_beta_mem",
            "norm_gamma_mem",
        )
        mems = [s for s in frag.specials if isinstance(s, Memory)]
        matched_prefixes = set()
        for mem in mems:
            name = mem.name_override
            self.assertLessEqual(
                len(mem.ports),
                2,
                f"Memory `{name}` has {len(mem.ports)} ports (>2 prevents BRAM/RAM32M packing)",
            )
            for pfx in bram_prefixes:
                if name.startswith(pfx):
                    matched_prefixes.add(pfx)
                    self.assertGreaterEqual(
                        mem.width * mem.depth,
                        1024,
                        f"Memory `{name}` ({mem.depth}x{mem.width}) < 1024 bits (below BRAM threshold)",
                    )
                    for port in mem.ports:
                        self.assertFalse(
                            port.async_read,
                            f"Memory `{name}` still has `async_read=True` port",
                        )
        self.assertEqual(matched_prefixes, set(bram_prefixes))

    def test_vivado_xsim_requant_epilogue_and_pe_cosim(self):
        vivado_bin = "/root/workspace/fpga/storage_500G/Vivado/2026.1/Vivado/bin"
        xvlog = os.path.join(vivado_bin, "xvlog")
        xelab = os.path.join(vivado_bin, "xelab")
        xsim  = os.path.join(vivado_bin, "xsim")
        if not (os.path.exists(xvlog) and os.path.exists(xelab) and os.path.exists(xsim)):
            self.skipTest("Vivado xsim binaries not found.")

        dut = RequantEpilogue()
        ios = {
            dut.sink.valid,
            dut.sink.ready,
            dut.sink.last,
            dut.sink.acc_i32,
            dut.sink.bias_i32,
            dut.sink.mult_i32,
            dut.sink.rshift_u8,
            dut.source.valid,
            dut.source.ready,
            dut.source.last,
            dut.source.q_i8,
            dut.zp_out,
            dut.clamp_min,
            dut.clamp_max,
        }

        rng    = np.random.default_rng(2026)
        n_vecs = 64
        acc_v  = rng.integers(-2_000_000, 2_000_000, size=n_vecs, dtype=np.int32)
        bias_v = rng.integers(-500_000,   500_000,   size=n_vecs, dtype=np.int32)
        mult_v, shift_v = quantize_multiplier(rng.uniform(1e-5, 0.4, size=n_vecs))

        # Explicit signed-width / truncation stress cases in Verilog RTL:
        acc_v[0],  bias_v[0],  mult_v[0],  shift_v[0]  = 2147483647,  2147483647,  2147483647, 45
        acc_v[1],  bias_v[1],  mult_v[1],  shift_v[1]  = -2147483648, -2147483648, 2147483647, 45
        acc_v[2],  bias_v[2],  mult_v[2],  shift_v[2]  = -100,        25,          2,          0
        acc_v[3],  bias_v[3],  mult_v[3],  shift_v[3]  = 1,           0,           1073741824, 31
        acc_v[4],  bias_v[4],  mult_v[4],  shift_v[4]  = -1,          0,           1073741824, 31

        zp_out    = -19
        clamp_min = -100
        clamp_max = 115
        exp_q     = requantize_int32(
            acc_v, bias_v, mult_v, shift_v,
            zp_out=zp_out, clamp_min=clamp_min, clamp_max=clamp_max,
        )

        # Verify `TileEngine` CSR bank auto-collection and full Verilog compilation in `xvlog`.
        eng     = TileEngine(HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128))
        csr_names = [csr.name for csr in eng.get_csrs()]
        expected_csrs = [
            "caps0", "caps1", "dtype_mask", "ctrl", "status", "flags",
            "in_base", "weight_base", "epi_base", "out_base",
            "in_row_stride", "out_row_stride", "k_len", "quant_cfg",
            "perf_cycles", "perf_stall_cycles",
            "feature_mask", "in2_base", "in2_stride",
            "spatial_cfg", "window_cfg", "pad_zp_cfg", "tile_coord",
            "addr_space_cfg",
            *[
                name
                for s_idx in range(8)
                for name in (f"base_reg{s_idx}_lo", f"base_reg{s_idx}_hi")
            ],
            "dma_timeout_cycles",
            "irq_status", "irq_enable",
            "topology_info", "vram_bytes_lo", "vram_bytes_hi",
        ]
        self.assertEqual(csr_names, expected_csrs)

        os.makedirs("/tmp/opencode/litexnn", exist_ok=True)
        tmp_dir = tempfile.mkdtemp(prefix="xsim_u4_", dir="/tmp/opencode/litexnn")
        try:
            eng_v_path = os.path.join(tmp_dir, "litexnn_tile_engine_check.v")
            dut_v_path = os.path.join(tmp_dir, "requant_epilogue.v")
            tb_v_path  = os.path.join(tmp_dir, "tb_requant_epilogue.sv")
            verilog.convert(eng, name="litexnn_tile_engine_check").write(eng_v_path)
            verilog.convert(dut, ios=ios, name="requant_epilogue").write(dut_v_path)

            # Inspect exact port names emitted by Migen `verilog.convert`.
            with open(dut_v_path, "r", encoding="utf-8") as f:
                dut_src = f.read()

            # Build self-checking SystemVerilog testbench with random backpressure.
            vec_lines = []
            for i in range(n_vecs):
                u_acc  = int(acc_v[i]) & 0xFFFFFFFF
                u_bias = int(bias_v[i]) & 0xFFFFFFFF
                u_mult = int(mult_v[i]) & 0xFFFFFFFF
                u_sh   = int(shift_v[i]) & 0xFF
                u_exp  = int(exp_q[i]) & 0xFF
                vec_lines.append(
                    f"        acc_vec[{i}] = 32'h{u_acc:08x}; "
                    f"bias_vec[{i}] = 32'h{u_bias:08x}; "
                    f"mult_vec[{i}] = 32'h{u_mult:08x}; "
                    f"shift_vec[{i}] = 8'h{u_sh:02x}; "
                    f"exp_vec[{i}] = 8'h{u_exp:02x};"
                )

            # Locate exact flattened endpoint port names from `requant_epilogue.v`.
            sink_prefix   = "sink_payload_"   if "sink_payload_acc_i32"   in dut_src else "epilogue_sink_payload_"
            sink_ctrl     = "sink_"           if "input wire sink_valid"  in dut_src or "input sink_valid" in dut_src else "epilogue_sink_"
            source_prefix = "source_payload_" if "source_payload_q_i8"    in dut_src else "epilogue_source_payload_"
            source_ctrl   = "source_"         if "output wire source_valid" in dut_src or "output source_valid" in dut_src else "epilogue_source_"

            tb_sv = f"""`timescale 1ns/1ps
module tb_requant_epilogue;
    reg sys_clk = 1'b0;
    reg sys_rst = 1'b1;
    always #5 sys_clk = ~sys_clk;

    reg               in_valid  = 1'b0;
    wire              in_ready;
    reg               in_last   = 1'b0;
    reg signed [31:0] in_acc    = 32'sd0;
    reg signed [31:0] in_bias   = 32'sd0;
    reg signed [31:0] in_mult   = 32'sd0;
    reg        [7:0]  in_rshift = 8'd0;

    wire              out_valid;
    reg               out_ready = 1'b0;
    wire              out_last;
    wire signed [7:0] out_q;

    reg signed [15:0] cfg_zp   = -16'sd19;
    reg signed [15:0] cfg_cmin = -16'sd100;
    reg signed [15:0] cfg_cmax = 16'sd115;

    requant_epilogue dut (
        .sys_clk(sys_clk),
        .sys_rst(sys_rst),
        .{sink_ctrl}valid(in_valid),
        .{sink_ctrl}ready(in_ready),
        .{sink_ctrl}last(in_last),
        .{sink_prefix}acc_i32(in_acc),
        .{sink_prefix}bias_i32(in_bias),
        .{sink_prefix}mult_i32(in_mult),
        .{sink_prefix}rshift_u8(in_rshift),
        .{source_ctrl}valid(out_valid),
        .{source_ctrl}ready(out_ready),
        .{source_ctrl}last(out_last),
        .{source_prefix}q_i8(out_q),
        .zp_out(cfg_zp),
        .clamp_min(cfg_cmin),
        .clamp_max(cfg_cmax)
    );

    reg [31:0] acc_vec   [0:{n_vecs - 1}];
    reg [31:0] bias_vec  [0:{n_vecs - 1}];
    reg [31:0] mult_vec  [0:{n_vecs - 1}];
    reg [7:0]  shift_vec [0:{n_vecs - 1}];
    reg [7:0]  exp_vec   [0:{n_vecs - 1}];

    integer send_idx = 0;
    integer recv_idx = 0;
    integer cyc      = 0;
    reg [31:0] lfsr  = 32'hACE1_1234;

    initial begin
{chr(10).join(vec_lines)}
        repeat (4) @(posedge sys_clk);
        sys_rst <= 1'b0;
    end

    always @(posedge sys_clk) begin
        if (!sys_rst) begin
            cyc  <= cyc + 1;
            lfsr <= {{lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]}};

            if (in_valid && in_ready) begin
                send_idx <= send_idx + 1;
            end

            if (out_valid && out_ready) begin
                if (out_q !== $signed(exp_vec[recv_idx])) begin
                    $display("FAIL idx=%0d got=%0d exp=%0d", recv_idx, out_q, $signed(exp_vec[recv_idx]));
                    $fatal(1);
                end
                if (out_last !== (recv_idx == {n_vecs - 1})) begin
                    $display("FAIL last idx=%0d got=%0d", recv_idx, out_last);
                    $fatal(1);
                end
                recv_idx <= recv_idx + 1;
                if (recv_idx + 1 == {n_vecs}) begin
                    $display("XSIM_U4_PASS %0d vectors", {n_vecs});
                    $finish;
                end
            end

            if (cyc > 2000) begin
                $display("FAIL timeout recv_idx=%0d", recv_idx);
                $fatal(1);
            end
        end
    end

    always @(*) begin
        if (sys_rst) begin
            in_valid  = 1'b0;
            in_last   = 1'b0;
            in_acc    = 32'sd0;
            in_bias   = 32'sd0;
            in_mult   = 32'sd0;
            in_rshift = 8'd0;
            out_ready = 1'b0;
        end else begin
            out_ready = lfsr[0] | lfsr[2];
            if ((send_idx < {n_vecs}) && (lfsr[1] | lfsr[3])) begin
                in_valid  = 1'b1;
                in_last   = (send_idx == {n_vecs - 1});
                in_acc    = $signed(acc_vec[send_idx]);
                in_bias   = $signed(bias_vec[send_idx]);
                in_mult   = $signed(mult_vec[send_idx]);
                in_rshift = shift_vec[send_idx];
            end else begin
                in_valid  = 1'b0;
                in_last   = 1'b0;
                in_acc    = 32'sd0;
                in_bias   = 32'sd0;
                in_mult   = 32'sd0;
                in_rshift = 8'd0;
            end
        end
    end
endmodule
"""
            with open(tb_v_path, "w", encoding="utf-8") as f:
                f.write(tb_sv)

            env = os.environ.copy()
            multiarch_lib = "/usr/lib/x86_64-linux-gnu"
            if os.path.isdir(multiarch_lib):
                prev_lp = env.get("LIBRARY_PATH", "")
                env["LIBRARY_PATH"] = f"{multiarch_lib}:{prev_lp}" if prev_lp else multiarch_lib

            def _run_tool(cmd):
                proc = subprocess.run(cmd, cwd=tmp_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if proc.returncode != 0:
                    self.fail(f"Command {cmd} failed:\n{proc.stdout}")
                return proc.stdout

            _run_tool([xvlog, eng_v_path])
            _run_tool([xvlog, dut_v_path])
            _run_tool([xvlog, "--sv", tb_v_path])
            _run_tool([xelab, "tb_requant_epilogue", "-s", "sim_u4"])
            out = _run_tool([xsim, "sim_u4", "-R"])
            self.assertIn("XSIM_U4_PASS", out)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
