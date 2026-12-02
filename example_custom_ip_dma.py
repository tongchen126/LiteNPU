#!/usr/bin/env python3
#
# Standalone Reference File: High-Bandwidth LiteDRAM DMA Integration Guide & Template
#
# This single file is completely self-contained (zero project-specific dependencies) and can be
# copied directly into any LiteX FPGA project as a reference for achieving ~90% of physical DRAM
# peak bandwidth (~1.4 - 2.0+ GB/s on 32-bit DDR2; ~3.0 - 10+ GB/s on DDR3/DDR4).
#
# Run this file directly to execute its built-in cycle-accurate Migen simulation self-test:
#   /root/conda_envs/litexR1/bin/python3 example_custom_ip_dma.py
#
# ==================================================================================================
# GOLDEN RULES FOR HIGH-SPEED DRAM ACCESS IN LITEX
# ==================================================================================================
#
# 1. DO NOT attach high-bandwidth DMA to `self.bus` (Wishbone):
#    - `self.bus` is a 32-bit non-pipelined Wishbone bus shared with the CPU and L2 cache (~40-80 MiB/s).
#    - Instead, request dedicated `LiteDRAMNativePort`s directly from `self.sdram.crossbar.get_port()`:
#        rd_port = self.sdram.crossbar.get_port(mode="read")   # Full controller width (e.g. 128-bit)
#        wr_port = self.sdram.crossbar.get_port(mode="write")  # Full controller width (e.g. 128-bit)
#
# 2. Set `fifo_depth >= 32` on `LiteDRAMDMAReader`:
#    - LiteDRAM's read round-trip latency is ~13-16 clock cycles. `LiteDRAMDMAReader` pre-reserves
#      FIFO slots before issuing read commands, so `fifo_depth` bounds maximum in-flight reads.
#    - `fifo_depth=1` gives ~7% bandwidth; `fifo_depth >= 16..32` saturates ~90% of wire peak.
#
# 3. Keep `fifo_buffered=False` (default) on `LiteDRAMDMAWriter`:
#    - LiteDRAM Native Write Ports sample `wdata` as early as 1-2 cycles after command acceptance.
#      Distributed LUTRAM (`fifo_buffered=False`) has 1-cycle fallthrough and meets this contract;
#      BRAM SyncFIFO (`fifo_buffered=True`) has a 2-cycle read latency and can miss short-CWL pulses.
#
# 4. Native Port Addressing Starts at `0x0000_0000` (NOT `0x4000_0000`!):
#    - On CPU Wishbone, `MAIN_RAM` is mapped at `0x4000_0000`.
#    - On `LiteDRAMNativePort`, offset `0` IS the start of `MAIN_RAM`:
#        dram_byte_offset = cpu_phys_addr - 0x4000_0000
#    - Note: `with_csr=True` registers (`_base`, `_length`) take **byte** offsets (word-aligned);
#      raw stream `sink.address` (when `with_csr=False`) takes **port-word** addresses (`byte_offset >> log2(dw/8)`).
#
# 5. Cache Coherency with CPU:
#    - Native ports bypass both CPU D-Cache and Wishbone L2 Cache.
#    - In C firmware, call `flush_cpu_dcache()` + `flush_l2_cache()` after CPU writes input buffers
#      (before starting DMA) and before CPU reads output buffers written by DMA.
#
# 6. Access Continuity & Optional Clock-Domain Crossing (CDC):
#    - Issue contiguous bursts (>= 256B - 4KiB) into on-chip BRAM tiles; avoid 4KiB/32KiB single-word strides.
#    - If your accelerator runs in a slower/separate clock domain `cd_accel`, simply pass:
#        rd_port = self.sdram.crossbar.get_port(mode="read", clock_domain="accel")
#      and wrap your module with `ClockDomainsRenamer("accel")(...)`.
#
# ==================================================================================================
# SOC INTEGRATION & C FIRMWARE SNIPPET
# ==================================================================================================
#
# A) In your SoC's `__init__` (after `self.add_sdram(...)`):
#
#     from litedram.core.controller import ControllerSettings
#     # Recommended controller settings passed to self.add_sdram(..., controller_settings=...):
#     #   ControllerSettings(cmd_buffer_depth=16, read_time=128, write_time=64, refresh_postponing=4)
#
#     rd_port = self.sdram.crossbar.get_port(mode="read")
#     wr_port = self.sdram.crossbar.get_port(mode="write")
#     self.accel = CustomAcceleratorDMA(rd_port, wr_port, fifo_depth=32)
#
# B) In your C firmware / BIOS app (using LiteX's auto-generated `<generated/csr.h>`):
#
#     flush_cpu_dcache();
#     flush_l2_cache();
#
#     accel_src_enable_write(0);
#     accel_dst_enable_write(0);
#     accel_shift_write(2);
#     accel_src_base_write(src_cpu_addr - MAIN_RAM_BASE); // e.g. 0x01000000
#     accel_src_length_write(num_bytes);                  // Multiple of 16 bytes (for 128-bit port)
#     accel_dst_base_write(dst_cpu_addr - MAIN_RAM_BASE); // e.g. 0x02000000
#     accel_dst_length_write(num_bytes);
#
#     accel_dst_enable_write(1);
#     accel_src_enable_write(1);
#     while (!accel_all_done_read());                     // Wait until final write burst hits DRAM
#
#     flush_l2_cache();
#     flush_cpu_dcache();
#
# SPDX-License-Identifier: BSD-2-Clause

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect.csr import *

from litedram.frontend.dma import LiteDRAMDMAReader, LiteDRAMDMAWriter


# 1. Example Streaming Compute Kernel --------------------------------------------------------------

class StreamVectorReLU(LiteXModule):
    """Example 128-bit streaming compute kernel (processes 4x int32 = 16 bytes EVERY clock cycle).

    Computes `y[lane] = max(x[lane], 0) << shift` across all 32-bit lanes in parallel.
    Replace this module with your own GEMM/Conv feeder, FFT, image pipeline, or data mover.
    """
    def __init__(self, data_width=128):
        assert data_width % 32 == 0
        self.sink   = sink   = stream.Endpoint([("data", data_width)])
        self.source = source = stream.Endpoint([("data", data_width)])
        self.shift  = Signal(4)

        # # #

        nlanes = data_width // 32

        # Standard zero-bubble 1-stage AXI-Stream / LiteX-Stream pipeline register.
        valid_r   = Signal()
        last_r    = Signal()
        out_lanes = [Signal(32, reset_less=True) for _ in range(nlanes)]
        pipe_ce   = Signal()

        self.comb += [
            pipe_ce.eq(~valid_r | source.ready),
            sink.ready.eq(pipe_ce),
            source.valid.eq(valid_r),
            source.last.eq(last_r),
            source.data.eq(Cat(*out_lanes)),
        ]

        self.sync += If(pipe_ce,
            valid_r.eq(sink.valid),
            last_r.eq(sink.last),
            *[
                If(sink.data[32*i + 31],  # Sign bit == 1 (negative int32) -> clamp to 0
                    out_lanes[i].eq(0)
                ).Else(
                    out_lanes[i].eq(sink.data[32*i:32*(i + 1)] << self.shift)
                )
                for i in range(nlanes)
            ]
        )


# 2. Reusable LiteDRAM Native DMA Wrapper ----------------------------------------------------------

class CustomAcceleratorDMA(LiteXModule):
    """Connects a streaming compute kernel directly to LiteDRAM native read/write ports."""
    def __init__(self, rd_port, wr_port, fifo_depth=32):
        assert rd_port.data_width == wr_port.data_width
        data_width = rd_port.data_width

        # User CSRs.
        self.port_width = CSRStatus(16, reset=data_width, description="Native DRAM port width in bits.")
        self.shift      = CSRStorage(4, reset=0,          description="Post-ReLU left shift.")
        self.all_done   = CSRStatus(1,                    description="1 when all writes have drained to DRAM.")
        self.ticks      = CSRStatus(32,                   description="Elapsed clock cycles for last transfer.")

        # LiteDRAM DMA Reader & Writer:
        # - `fifo_depth=32` keeps up to 32 read bursts in flight to hide DRAM CAS/PHY latency.
        # - `fifo_buffered=False` ensures 1-cycle write data availability after command acceptance.
        # - `with_csr=True` exposes `_base` (bytes), `_length` (bytes), `_enable`, `_done`, `_loop`, `_offset`.
        self.src = LiteDRAMDMAReader(rd_port, fifo_depth=fifo_depth, fifo_buffered=False, with_csr=True)
        self.dst = LiteDRAMDMAWriter(wr_port, fifo_depth=fifo_depth, fifo_buffered=False, with_csr=True)

        # Compute pipeline + elastic FIFO decoupler between read stream and write stream.
        self.kernel    = StreamVectorReLU(data_width=data_width)
        self.pipe_fifo = stream.SyncFIFO([("data", data_width)], depth=fifo_depth, buffered=True)

        # # #

        self.comb += [
            self.kernel.shift.eq(self.shift.storage),
            self.src.source.connect(self.kernel.sink),
            self.kernel.source.connect(self.pipe_fifo.sink),
            self.pipe_fifo.source.connect(self.dst.sink),
        ]

        # Note: `dst._done` asserts when the last write COMMAND is accepted; waiting for
        # `~dst.fifo.source.valid` guarantees the final write DATA burst has drained to DFI.
        active      = Signal()
        all_drained = Signal()
        self.comb += [
            active.eq(self.src._enable.storage | self.dst._enable.storage),
            all_drained.eq(self.dst._done.status & ~self.dst.fifo.source.valid),
            self.all_done.status.eq(all_drained),
        ]
        self.sync += [
            If(~active,
                self.ticks.status.eq(0),
            ).Elif(~all_drained,
                self.ticks.status.eq(self.ticks.status + 1),
            )
        ]


# 3. Built-In Standalone Migen Simulation Self-Test ------------------------------------------------

def _run_self_test():
    from litedram.common import LiteDRAMNativePort

    rd_port = LiteDRAMNativePort("read",  address_width=12, data_width=128)
    wr_port = LiteDRAMNativePort("write", address_width=12, data_width=128)
    dut = CustomAcceleratorDMA(rd_port, wr_port, fifo_depth=32)

    mem = {}
    nwords = 64  # 64 x 16B = 1024B burst
    for w in range(nwords):
        l0 = (w + 1) & 0xFFFFFFFF
        l1 = (-10 - w) & 0xFFFFFFFF
        l2 = (100 + w) & 0xFFFFFFFF
        l3 = (-1) & 0xFFFFFFFF
        mem[w] = l0 | (l1 << 32) | (l2 << 64) | (l3 << 96)

    @passive
    def dram_model():
        rd_pipe, wr_pipe = [], []
        while True:
            yield rd_port.cmd.ready.eq(1)
            yield wr_port.cmd.ready.eq(1)
            yield rd_port.rdata.valid.eq(0)
            yield wr_port.wdata.ready.eq(0)

            next_rd = []
            for rem, addr in rd_pipe:
                if rem == 0:
                    yield rd_port.rdata.valid.eq(1)
                    yield rd_port.rdata.data.eq(mem.get(addr, 0))
                else:
                    next_rd.append((rem - 1, addr))
            rd_pipe = next_rd

            next_wr, capture = [], []
            for rem, addr in wr_pipe:
                if rem == 0:
                    yield wr_port.wdata.ready.eq(1)
                    capture.append(addr)
                else:
                    next_wr.append((rem - 1, addr))
            wr_pipe = next_wr

            yield

            if (yield rd_port.cmd.valid) and (yield rd_port.cmd.ready):
                rd_pipe.append((9, (yield rd_port.cmd.addr)))  # 10-cycle read latency
            if (yield wr_port.cmd.valid) and (yield wr_port.cmd.ready):
                wr_pipe.append((0, (yield wr_port.cmd.addr)))  # 1-cycle write latency
            for addr in capture:
                mem[addr] = (yield wr_port.wdata.data)

    def testbench():
        byte_len = nwords * 16
        dst_byte_offset = 0x1000  # Word offset 0x100
        yield dut.shift.storage.eq(2)
        yield dut.src._base.storage.eq(0x0000)
        yield dut.src._length.storage.eq(byte_len)
        yield dut.dst._base.storage.eq(dst_byte_offset)
        yield dut.dst._length.storage.eq(byte_len)
        yield
        yield dut.dst._enable.storage.eq(1)
        yield dut.src._enable.storage.eq(1)
        for _ in range(500):
            if (yield dut.all_done.status):
                break
            yield
        ticks = (yield dut.ticks.status)
        assert (yield dut.all_done.status) == 1, "DMA did not complete!"
        for w in range(nwords):
            got = mem[(dst_byte_offset >> 4) + w]
            exp = ((w + 1) << 2) | (0 << 32) | (((100 + w) << 2) << 64) | (0 << 96)
            assert got == exp, f"Mismatch at word {w}: got 0x{got:032x}, expected 0x{exp:032x}"
        print(f"[PASS] Transferred & computed {byte_len} bytes ({nwords} x 128-bit words) in {ticks} cycles "
              f"({nwords / ticks * 100:.1f}% pipeline utilization).")

    run_simulation(dut, [testbench(), dram_model()])


if __name__ == "__main__":
    _run_self_test()
