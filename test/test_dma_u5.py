#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit U5 Verification Suite: TensorDMA (LiteDRAMNativePort & Wishbone) + TileEngine Multi-Tile GEMM."""

import unittest

import numpy as np

from migen import *

from litex.gen import *
from litex.soc.interconnect import wishbone

from litedram.common import LiteDRAMNativePort

from litexnn.common import (
    DType,
    HardwareConfig,
    quantize_multiplier,
    requantize_int32,
)
from litexnn.core import TileEngine
from litexnn.frontend import TensorDMA

from test.test_core_u4 import (
    pack_epilogue_table,
    pack_tile_weights,
    read_mem_bytes,
    write_mem_bytes,
)


# Bus Simulation Models ----------------------------------------------------------------------------

def make_litedram_native_model(rd_port, wr_port, mem_bytes: bytearray, rd_latency: int = 12, seed: int = 0):
    """Cycle-accurate `LiteDRAMNativePort` simulation model with latency & random command/wdata stalls."""
    rng       = np.random.default_rng(seed)
    dma_bytes = rd_port.data_width // 8

    @passive
    def dram_model():
        rd_pipe = []
        wr_pipe = []
        while True:
            rd_cmd_rdy = 1 if rng.random() > 0.25 else 0
            wr_cmd_rdy = 1 if rng.random() > 0.25 else 0
            yield rd_port.cmd.ready.eq(rd_cmd_rdy)
            yield wr_port.cmd.ready.eq(wr_cmd_rdy)
            yield rd_port.rdata.valid.eq(0)
            yield wr_port.wdata.ready.eq(0)

            # Advance read latency pipeline (emit at most 1 beat per cycle in strict FIFO order).
            next_rd = []
            emitted_rd = False
            for idx, (rem, word_addr) in enumerate(rd_pipe):
                if idx == 0 and rem == 0 and not emitted_rd:
                    emitted_rd = True
                    yield rd_port.rdata.valid.eq(1)
                    yield rd_port.rdata.data.eq(read_mem_bytes(mem_bytes, word_addr * dma_bytes, dma_bytes))
                else:
                    next_rd.append((max(0, rem - 1), word_addr))
            rd_pipe = next_rd

            # Advance write command -> write data acceptance pipeline in strict FIFO order.
            next_wr = []
            capture_addr = None
            wdata_allow = (rng.random() > 0.30)
            for idx, (rem, word_addr) in enumerate(wr_pipe):
                if idx == 0 and rem == 0 and capture_addr is None and wdata_allow:
                    yield wr_port.wdata.ready.eq(1)
                    capture_addr = word_addr
                else:
                    next_wr.append((max(0, rem - 1), word_addr))
            wr_pipe = next_wr

            yield

            if (yield rd_port.cmd.valid) and (yield rd_port.cmd.ready):
                rd_pipe.append((rd_latency, (yield rd_port.cmd.addr)))

            if (yield wr_port.cmd.valid) and (yield wr_port.cmd.ready):
                wr_delay = int(rng.integers(0, 4))
                wr_pipe.append((wr_delay, (yield wr_port.cmd.addr)))

            if capture_addr is not None and (yield wr_port.wdata.valid) and (yield wr_port.wdata.ready):
                wval  = (yield wr_port.wdata.data)
                we_bm = (yield wr_port.wdata.we)
                base_b = capture_addr * dma_bytes
                for b in range(dma_bytes):
                    if (we_bm >> b) & 1:
                        mem_bytes[base_b + b] = (wval >> (8 * b)) & 0xFF
            elif capture_addr is not None:
                # `wdata.valid` was not yet high when `wdata.ready` pulsed: keep command queued!
                wr_pipe.insert(0, (0, capture_addr))

    return dram_model()


def make_wishbone_slave_model(bus: wishbone.Interface, mem_bytes: bytearray, base_byte_offset: int = 0, seed: int = 0):
    """Wishbone slave memory model with random multi-cycle `ack` latency and little-endian byte lanes."""
    rng       = np.random.default_rng(seed)
    dma_bytes = bus.data_width // 8
    is_byte   = (bus.addressing == "byte")

    @passive
    def wb_model():
        wait_cnt = -1
        while True:
            if (yield bus.ack):
                yield bus.ack.eq(0)
                wait_cnt = -1
                yield
                continue

            cyc = (yield bus.cyc)
            stb = (yield bus.stb)
            if cyc and stb:
                if wait_cnt < 0:
                    wait_cnt = int(rng.integers(0, 3))
                if wait_cnt == 0:
                    raw_adr = (yield bus.adr)
                    byte_addr = (raw_adr if is_byte else (raw_adr * dma_bytes)) - base_byte_offset
                    if (yield bus.we):
                        wval = (yield bus.dat_w)
                        sel  = (yield bus.sel)
                        for b in range(dma_bytes):
                            if (sel >> b) & 1:
                                mem_bytes[byte_addr + b] = (wval >> (8 * b)) & 0xFF
                    else:
                        yield bus.dat_r.eq(read_mem_bytes(mem_bytes, byte_addr, dma_bytes))
                    yield bus.ack.eq(1)
                    wait_cnt = -1
                else:
                    wait_cnt -= 1
            else:
                wait_cnt = -1
            yield

    return wb_model()


class _EngineWithDMA(LiteXModule):
    """Test harness pairing `TileEngine` (U4) with `TensorDMA` (U5)."""
    def __init__(self, cfg: HardwareConfig, **dma_kwargs):
        self.engine = TileEngine(cfg)
        self.dma    = TensorDMA(**dma_kwargs)
        self.comb += self.dma.connect_engine(self.engine)


# Unit U5 Test Cases -------------------------------------------------------------------------------

class TestDMAU5(unittest.TestCase):
    def test_wishbone_and_native_byte_lane_endianness(self):
        """Verify byte `b` in memory maps to `rd_data.data[8*b+7:8*b]` and vice-versa on both backends."""
        pattern = bytes(range(0x10, 0x30))  # 32 distinct ascending bytes

        # 1. Wishbone 32-bit backend.
        wb_mem = bytearray(256)
        wb_mem[0x20 : 0x40] = pattern
        wb_bus = wishbone.Interface(data_width=32, adr_width=30, addressing="word")
        wb_dma = TensorDMA(wb_rd=wb_bus)

        def tb_wb():
            # Read 2 rows of 8 bytes with stride 16 bytes -> copy to 0x80 with stride 16 bytes.
            yield wb_dma.rd_cmd.base.eq(0x20)
            yield wb_dma.rd_cmd.row_bytes.eq(8)
            yield wb_dma.rd_cmd.num_rows.eq(2)
            yield wb_dma.rd_cmd.row_stride.eq(16)
            yield wb_dma.rd_cmd.valid.eq(1)
            yield wb_dma.wr_cmd.base.eq(0x80)
            yield wb_dma.wr_cmd.row_bytes.eq(8)
            yield wb_dma.wr_cmd.num_rows.eq(2)
            yield wb_dma.wr_cmd.row_stride.eq(16)
            yield wb_dma.wr_cmd.valid.eq(1)
            yield
            while not (yield wb_dma.rd_cmd.ready):
                yield
            yield wb_dma.rd_cmd.valid.eq(0)
            while not (yield wb_dma.wr_cmd.ready):
                yield
            yield wb_dma.wr_cmd.valid.eq(0)

            read_words = []
            while len(read_words) < 4:
                yield wb_dma.rd_data.ready.eq(1)
                yield
                if (yield wb_dma.rd_data.valid):
                    w = (yield wb_dma.rd_data.data)
                    read_words.append(w)
                    yield wb_dma.rd_data.ready.eq(0)
                    yield wb_dma.wr_data.data.eq(w)
                    yield wb_dma.wr_data.valid.eq(1)
                    yield
                    while not (yield wb_dma.wr_data.ready):
                        yield
                    yield wb_dma.wr_data.valid.eq(0)

            # Byte 0 at 0x20 is 0x10 -> must sit in bits [7:0] of word 0 (`0x13121110`).
            self.assertEqual(read_words[0], 0x13121110)
            self.assertEqual(read_words[1], 0x17161514)
            self.assertEqual(read_words[2], 0x23222120)
            self.assertEqual(read_words[3], 0x27262524)

            for _ in range(50):
                if (yield wb_dma.wr_done):
                    break
                yield
            self.assertEqual((yield wb_dma.wr_done), 1)

        run_simulation(wb_dma, [tb_wb(), make_wishbone_slave_model(wb_bus, wb_mem, seed=11)])
        self.assertEqual(bytes(wb_mem[0x80 : 0x88]), pattern[0:8])
        self.assertEqual(bytes(wb_mem[0x90 : 0x98]), pattern[16:24])

        # 2. LiteDRAMNativePort 128-bit backend.
        dram_mem = bytearray(512)
        dram_mem[0x00 : 0x20] = pattern
        rd_p = LiteDRAMNativePort("read",  address_width=16, data_width=128)
        wr_p = LiteDRAMNativePort("write", address_width=16, data_width=128)
        nat_dma = TensorDMA(rd_port=rd_p, wr_port=wr_p, fifo_depth=32)

        def tb_nat():
            yield nat_dma.rd_cmd.base.eq(0x00)
            yield nat_dma.rd_cmd.row_bytes.eq(16)
            yield nat_dma.rd_cmd.num_rows.eq(2)
            yield nat_dma.rd_cmd.row_stride.eq(16)
            yield nat_dma.rd_cmd.valid.eq(1)
            yield nat_dma.wr_cmd.base.eq(0x100)
            yield nat_dma.wr_cmd.row_bytes.eq(16)
            yield nat_dma.wr_cmd.num_rows.eq(2)
            yield nat_dma.wr_cmd.row_stride.eq(16)
            yield nat_dma.wr_cmd.valid.eq(1)
            yield
            yield nat_dma.rd_cmd.valid.eq(0)
            yield nat_dma.wr_cmd.valid.eq(0)

            got = []
            while len(got) < 2:
                yield nat_dma.rd_data.ready.eq(1)
                yield
                if (yield nat_dma.rd_data.valid):
                    w = (yield nat_dma.rd_data.data)
                    got.append(w)
                    yield nat_dma.rd_data.ready.eq(0)
                    yield nat_dma.wr_data.data.eq(w)
                    yield nat_dma.wr_data.valid.eq(1)
                    yield
                    while not (yield nat_dma.wr_data.ready):
                        yield
                    yield nat_dma.wr_data.valid.eq(0)

            self.assertEqual(got[0] & 0xFFFFFFFF, 0x13121110)
            for _ in range(80):
                if (yield nat_dma.wr_done):
                    break
                yield
            self.assertEqual((yield nat_dma.wr_done), 1)

        run_simulation(nat_dma, [tb_nat(), make_litedram_native_model(rd_p, wr_p, dram_mem, rd_latency=8, seed=22)])
        self.assertEqual(bytes(dram_mem[0x100 : 0x120]), pattern)

    def _run_full_multitile_gemm(
        self,
        cfg: HardwareConfig,
        m_padded: int,
        n_padded: int,
        k_padded: int,
        backend: str,
        seed: int = 500,
    ) -> None:
        """Run a full 4-tile `[M_padded, N_padded] x K_padded` GEMM over `TensorDMA` and check 0-ULP match."""
        rng = np.random.default_rng(seed)
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        assert m_padded % tm == 0 and n_padded % tn == 0 and k_padded % tk == 0

        x_mat = rng.integers(-128, 128, size=(m_padded, k_padded), dtype=np.int8)
        w_mat = rng.integers(-127, 128, size=(n_padded, k_padded), dtype=np.int8)
        b_i32 = rng.integers(-25_000, 25_000, size=(n_padded,), dtype=np.int32)

        zp_x      = -52
        zp_y      = -128
        clamp_min = -128
        clamp_max = 127

        eff_bias = b_i32 - zp_x * w_mat.astype(np.int32).sum(axis=1)
        scales   = rng.uniform(0.0008, 0.025, size=(n_padded,))
        mult_i32, rshift_u8 = quantize_multiplier(scales)

        acc_ref = x_mat.astype(np.int32) @ w_mat.astype(np.int32).T
        y_ref   = requantize_int32(
            acc_ref,
            eff_bias[None, :],
            mult_i32[None, :],
            rshift_u8[None, :],
            zp_out=zp_y,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
        )

        # Layout full-layer buffers in simulated memory (64B aligned, matching `litexnn_pkg.bin` & arena).
        mem_bytes   = bytearray(131072)
        base_bus    = 0x40000000 if backend.startswith("wishbone") else 0x00000000
        in_off      = 0x001000
        weight_off  = 0x004000
        epi_off     = 0x00C000
        out_off     = 0x010000

        mem_bytes[in_off : in_off + x_mat.nbytes] = x_mat.tobytes()

        # Pack weights per `n_tile` in exact U2/U3 layout `[N // TN, K // SIMD_K, TN, SIMD_K]`.
        n_tiles      = n_padded // tn
        m_tiles      = m_padded // tm
        w_tile_bytes = tn * k_padded
        for nt in range(n_tiles):
            wt_blob = pack_tile_weights(w_mat[nt * tn : (nt + 1) * tn, :], cfg.simd_k)
            assert len(wt_blob) == w_tile_bytes
            mem_bytes[weight_off + nt * w_tile_bytes : weight_off + (nt + 1) * w_tile_bytes] = wt_blob

        epi_blob = pack_epilogue_table(eff_bias, mult_i32, rshift_u8)
        mem_bytes[epi_off : epi_off + len(epi_blob)] = epi_blob

        # Pre-fill output matrix + guard band with `0x3C`.
        guard_bytes = m_padded * n_padded + 128
        mem_bytes[out_off : out_off + guard_bytes] = b"\x3C" * guard_bytes

        if backend == "native":
            rd_port = LiteDRAMNativePort("read",  address_width=20, data_width=cfg.dma_bus_width)
            wr_port = LiteDRAMNativePort("write", address_width=20, data_width=cfg.dma_bus_width)
            dut = _EngineWithDMA(cfg, rd_port=rd_port, wr_port=wr_port, fifo_depth=32)
            bus_procs = [make_litedram_native_model(rd_port, wr_port, mem_bytes, rd_latency=12, seed=seed + 1)]
        elif backend == "wishbone_shared":
            wb_bus = wishbone.Interface(data_width=cfg.dma_bus_width, address_width=32, addressing="word")
            dut = _EngineWithDMA(cfg, wb_rd=wb_bus, fifo_depth=16)
            bus_procs = [make_wishbone_slave_model(wb_bus, mem_bytes, base_byte_offset=base_bus, seed=seed + 2)]
        elif backend == "wishbone_split":
            wb_rd = wishbone.Interface(data_width=cfg.dma_bus_width, address_width=32, addressing="word", mode="r")
            wb_wr = wishbone.Interface(data_width=cfg.dma_bus_width, address_width=32, addressing="word", mode="w")
            dut = _EngineWithDMA(cfg, wb_rd=wb_rd, wb_wr=wb_wr, fifo_depth=16)
            bus_procs = [
                make_wishbone_slave_model(wb_rd, mem_bytes, base_byte_offset=base_bus, seed=seed + 3),
                make_wishbone_slave_model(wb_wr, mem_bytes, base_byte_offset=base_bus, seed=seed + 4),
            ]
        else:
            raise ValueError(backend)

        eng = dut.engine

        def tb():
            yield eng.flags.fields.accum_init.eq(1)
            yield eng.flags.fields.accum_out.eq(1)
            yield eng.flags.fields.per_channel.eq(1)
            yield eng.flags.fields.in_dtype.eq(int(DType.INT8))
            yield eng.flags.fields.w_dtype.eq(int(DType.INT8))
            yield eng.in_row_stride.storage.eq(k_padded)
            yield eng.out_row_stride.storage.eq(n_padded)
            yield eng.k_len.storage.eq(k_padded)
            yield eng.quant_cfg.fields.out_zp.eq(zp_y & 0xFF)
            yield eng.quant_cfg.fields.clamp_min.eq(clamp_min & 0xFF)
            yield eng.quant_cfg.fields.clamp_max.eq(clamp_max & 0xFF)
            yield

            # Schedule all `(mt, nt)` output tiles without moving/repacking any activations or outputs!
            for nt in range(n_tiles):
                for mt in range(m_tiles):
                    tile_in_addr  = base_bus + in_off + (mt * tm) * k_padded
                    tile_w_addr   = base_bus + weight_off + nt * w_tile_bytes
                    tile_epi_addr = base_bus + epi_off + (nt * tn) * 12
                    tile_out_addr = base_bus + out_off + (mt * tm) * n_padded + (nt * tn)

                    yield eng.in_base.storage.eq(tile_in_addr)
                    yield eng.weight_base.storage.eq(tile_w_addr)
                    yield eng.epi_base.storage.eq(tile_epi_addr)
                    yield eng.out_base.storage.eq(tile_out_addr)
                    yield

                    yield eng.ctrl.fields.start.eq(1)
                    yield
                    yield eng.ctrl.fields.start.eq(0)
                    yield

                    for _ in range(40000):
                        if (yield eng.status.fields.done) and not (yield eng.status.fields.busy):
                            break
                        yield

                    self.assertEqual((yield eng.status.fields.done), 1)
                    self.assertEqual((yield eng.status.fields.dma_err), 0)
                    self.assertEqual((yield eng.status.fields.cfg_err), 0)

        run_simulation(dut, [tb(), *bus_procs])

        y_got = np.frombuffer(
            bytes(mem_bytes[out_off : out_off + m_padded * n_padded]), dtype=np.int8
        ).reshape(m_padded, n_padded)
        np.testing.assert_array_equal(y_got, y_ref)
        # Verify trailing guard bytes after `m_padded * n_padded` were untouched.
        self.assertEqual(bytes(mem_bytes[out_off + m_padded * n_padded : out_off + guard_bytes]), b"\x3C" * 128)

    def test_litedram_native_128bit_multitile_32x32x48(self):
        cfg = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128)
        self._run_full_multitile_gemm(cfg, m_padded=32, n_padded=32, k_padded=48, backend="native", seed=601)

    def test_litedram_native_64bit_multitile(self):
        cfg = HardwareConfig(tile_m=8, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=64)
        self._run_full_multitile_gemm(cfg, m_padded=16, n_padded=32, k_padded=32, backend="native", seed=602)

    def test_wishbone_32bit_and_64bit_multitile(self):
        cfg32 = HardwareConfig(tile_m=8, tile_n=8, tile_k=8, simd_k=4, lanes_n=4, dma_bus_width=32)
        self._run_full_multitile_gemm(cfg32, m_padded=16, n_padded=16, k_padded=24, backend="wishbone_shared", seed=701)

        cfg64 = HardwareConfig(tile_m=8, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=64)
        self._run_full_multitile_gemm(cfg64, m_padded=16, n_padded=32, k_padded=32, backend="wishbone_split", seed=702)

    def test_unaligned_dma_command_raises_dma_err(self):
        cfg = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128)
        rd_port = LiteDRAMNativePort("read",  address_width=16, data_width=128)
        wr_port = LiteDRAMNativePort("write", address_width=16, data_width=128)
        dut = _EngineWithDMA(cfg, rd_port=rd_port, wr_port=wr_port)
        eng = dut.engine

        def tb():
            # `epi_base = 0x1004` is misaligned for 128-bit (16-byte) DMA -> `dma_err` must assert cleanly.
            yield eng.epi_base.storage.eq(0x1004)
            yield eng.in_base.storage.eq(0x2000)
            yield eng.weight_base.storage.eq(0x3000)
            yield eng.out_base.storage.eq(0x4000)
            yield eng.in_row_stride.storage.eq(16)
            yield eng.out_row_stride.storage.eq(16)
            yield eng.k_len.storage.eq(16)
            yield
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)
            for _ in range(20):
                if (yield eng.status.fields.done):
                    break
                yield
            self.assertEqual((yield eng.status.fields.dma_err), 1)
            self.assertEqual((yield eng.status.fields.done), 1)

            # Clear via `soft_reset`.
            yield eng.ctrl.fields.soft_reset.eq(1)
            yield
            yield eng.ctrl.fields.soft_reset.eq(0)
            yield
            self.assertEqual((yield eng.status.fields.dma_err), 0)

        run_simulation(dut, tb())


if __name__ == "__main__":
    unittest.main()
