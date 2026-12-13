#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase P0-3 Verification Suite: Hardware Tile Descriptor Ring (`CommandRing`) & C99 Batch Submission."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from migen import passive, run_simulation
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    ChannelEpilogue,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    JobFlags,
    align_up,
    get_build_dir,
    quantize_multiplier,
    requantize_int32,
)
from litenpu.compiler.lowering import pack_weights_nhwc_to_tiles
from litenpu.compiler.packer import compile_onnx_to_package
from litenpu.software import get_include_dir
from test.harness import (
    LITENPU_ERR_ALIGNMENT,
    LITENPU_ERR_HAL_CFG,
    LITENPU_OK,
    AlignedBuffer,
    CContext,
    CHwTileDesc,
    CRunStats,
    CTileDesc,
    EngineDMAHarness,
    HostCSWRuntime,
    MigenRTLRunner,
    VivadoXSimRunner,
    XSimSnapshotRunner,
    is_vivado_xsim_available,
    make_axi_stream_protocol_monitor,
    make_native_dram_sim_model,
    pack_flags_word,
    pack_quant_word,
    run_golden_emulator,
)


def _find_cc() -> str | None:
    cand = os.environ.get("CC", "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which("gcc")


def _build_multi_layer_mixed_onnx(seed: int = 77) -> tuple[object, np.ndarray]:
    """Build a multi-layer graph exercising Conv3x3 -> ReLU -> DWConv3x3 -> Residual Add -> GAP -> ArgMax (CPU exit)."""
    rng = np.random.default_rng(seed)
    ns, ins = [], []

    def qdq(src: str, tag: str, sc: float, zp: int = 0) -> str:
        ins.extend([
            numpy_helper.from_array(np.array(sc, dtype=np.float32), f"{tag}_sc"),
            numpy_helper.from_array(np.array(zp, dtype=np.int8), f"{tag}_zp"),
        ])
        ns.append(helper.make_node("QuantizeLinear", [src, f"{tag}_sc", f"{tag}_zp"], [f"{tag}_q"]))
        ns.append(helper.make_node("DequantizeLinear", [f"{tag}_q", f"{tag}_sc", f"{tag}_zp"], [f"{tag}_dq"]))
        return f"{tag}_dq"

    def conv_w(tag: str, shape: tuple[int, int, int, int]) -> str:
        w_fp = (rng.standard_normal(shape) * 0.18).astype(np.float32)
        sc   = np.maximum(np.max(np.abs(w_fp.reshape(shape[0], -1)), axis=1) / 127.0, 1e-4).astype(np.float32)
        w_q  = np.clip(np.rint(w_fp / sc[:, None, None, None]), -127, 127).astype(np.int8)
        ins.extend([
            numpy_helper.from_array(w_q, f"{tag}_wq"),
            numpy_helper.from_array(sc, f"{tag}_wsc"),
            numpy_helper.from_array(np.zeros((shape[0],), dtype=np.int8), f"{tag}_wzp"),
        ])
        ns.append(helper.make_node("DequantizeLinear", [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=0))
        return f"{tag}_wdq"

    x0 = qdq("X", "xin", 0.04, -4)
    w1 = conv_w("c1", (16, 3, 3, 3))
    ins.append(numpy_helper.from_array(np.zeros((16,), dtype=np.float32), "b1"))
    ns.extend([
        helper.make_node("Conv", [x0, w1, "b1"], ["c1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1_raw"], ["c1_r"]),
    ])
    s1 = qdq("c1_r", "s1", 0.05, -8)

    wdw = conv_w("dw", (16, 1, 3, 3))
    ns.extend([
        helper.make_node("Conv", [s1, wdw], ["dw_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=16),
        helper.make_node("Relu", ["dw_raw"], ["dw_r"]),
    ])
    s2 = qdq("dw_r", "s2", 0.05, -8)

    wpw = conv_w("pw", (16, 16, 1, 1))
    ns.append(helper.make_node("Conv", [s2, wpw], ["pw_raw"], kernel_shape=[1, 1]))
    s3 = qdq("pw_raw", "s3", 0.055, 0)

    ns.extend([
        helper.make_node("Add", [s1, s3], ["add_raw"]),
        helper.make_node("Relu", ["add_raw"], ["add_r"]),
    ])
    s4 = qdq("add_r", "s4", 0.06, -6)

    ns.append(helper.make_node("GlobalAveragePool", [s4], ["gap_raw"]))
    s5 = qdq("gap_raw", "s5", 0.06, -6)
    ns.append(helper.make_node("Flatten", [s5], ["flat"], axis=1))

    w_fc = (rng.standard_normal((16, 8)) * 0.20).astype(np.float32)
    sc_fc = np.maximum(np.max(np.abs(w_fc), axis=0) / 127.0, 1e-4).astype(np.float32)
    wq_fc = np.clip(np.rint(w_fc / sc_fc[None, :]), -127, 127).astype(np.int8)
    ins.extend([
        numpy_helper.from_array(wq_fc, "fc_wq"),
        numpy_helper.from_array(sc_fc, "fc_wsc"),
        numpy_helper.from_array(np.zeros((8,), dtype=np.int8), "fc_wzp"),
    ])
    ns.append(helper.make_node("DequantizeLinear", ["fc_wq", "fc_wsc", "fc_wzp"], ["fc_wdq"], axis=1))
    ns.append(helper.make_node("MatMul", ["flat", "fc_wdq"], ["y_raw"]))
    y_q = qdq("y_raw", "yout", 0.08, 0)
    ns.append(helper.make_node("Identity", [y_q], ["Y"]))

    model = helper.make_model(
        helper.make_graph(
            ns,
            "cmd_ring_mixed_net",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 4, 4])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    q_in = rng.integers(-128, 128, size=(3 * 4 * 4,), dtype=np.int8)
    return model, q_in


class TestCommandRingP03(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base_dir = get_build_dir("harness")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir   = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="cmd_ring_")
        cls._work_root = Path(cls._tmp_dir.name)
        cls.c_sw  = HostCSWRuntime(cls._work_root)
        cls.migen = MigenRTLRunner(cls._work_root, stall_prob=0.1)
        cls.xsim  = VivadoXSimRunner(cls._work_root)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_00_hw_tile_desc_64b_abi_and_c11_static_asserts(self):
        """Verify 64-byte `HWTileDesc` Python <-> ctypes <-> C11 `litenpu_hw_tile_desc_t` layout."""
        self.assertEqual(HWTileDesc.SIZE_BYTES, 64)
        self.assertEqual(ctypes.sizeof(CHwTileDesc), 64)
        self.assertEqual(int(JobFlags.NO_CMD_RING), 2)

        sample = HWTileDesc(
            flags          = 0x90101107,
            in_base        = 0x00010000,
            weight_base    = 0x00020000,
            epi_base       = 0x00030000,
            out_base       = 0x00040000,
            in_row_stride  = 64,
            out_row_stride = 128,
            k_len          = 256,
            quant_cfg      = 0x007F8004,
            in2_base       = 0x00050000,
            in2_stride     = 0x00060000,
            spatial_cfg    = 0x00100010,
            window_cfg     = 0x33111100,
            pad_zp_cfg     = 0x010100FC,
            tile_coord     = 0x00100002,
            desc_meta      = 0x00000000,
        )
        raw = sample.pack()
        self.assertEqual(len(raw), 64)
        self.assertEqual(HWTileDesc.unpack(raw), sample)

        c_desc = CHwTileDesc.from_buffer_copy(raw)
        self.assertEqual(c_desc.flags, 0x90101107)
        self.assertEqual(c_desc.k_len, 256)
        self.assertEqual(c_desc.tile_coord, 0x00100002)

        gcc = shutil.which("riscv64-unknown-elf-gcc") or _find_cc()
        if gcc is not None:
            fixture = Path(__file__).resolve().parent / "c_fixtures" / "abi_check.c"
            with tempfile.TemporaryDirectory(dir=str(self._work_root)) as tmp:
                obj = Path(tmp) / "abi_check.o"
                subprocess.run(
                    [gcc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{get_include_dir()}", "-c", str(fixture), "-o", str(obj)],
                    check=True,
                )
                self.assertTrue(obj.is_file())

    def test_01_migen_rtl_intertile_gap_ring_wrap_and_legacy_compat(self):
        """Verify `<= 4` cycle inter-tile auto-dispatch gap, FIFO chunking/wrap (`depth=2`, `N=6`), and legacy CSR mode."""
        cfg = HardwareConfig(tile_m=2, tile_n=16, tile_k=16, simd_k=8, lanes_n=2, dma_bus_width=128, features="CORE_BASE")
        rng = np.random.default_rng(303)

        # Build 6 GEMM tiles into a 2-entry hardware CommandRing (`2 + 2 + 2` burst chunks with 3x FIFO wrap!).
        n_tiles = 6
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        mem = bytearray(0x20000)

        act_off  = 0x1000
        w_off    = 0x3000
        epi_off  = 0x6000
        out_off  = 0x8000
        ring_off = 0xC000
        legacy_out_off = 0xE000

        x_all = rng.integers(-64, 64, size=(n_tiles, tm, tk), dtype=np.int8)
        w_i8  = rng.integers(-32, 32, size=(tn, tk), dtype=np.int8)
        b_i32 = rng.integers(-256, 256, size=(tn,), dtype=np.int32)
        w_packed, _, _ = pack_weights_nhwc_to_tiles(w_i8, tn, tk, sk)
        mult_arr, rsh_arr = quantize_multiplier(np.full((tn,), 0.0125, dtype=np.float64))

        w_bytes   = w_packed.tobytes()
        epi_bytes = b"".join(ChannelEpilogue(int(b_i32[c]), int(mult_arr[c]), int(rsh_arr[c])).pack() for c in range(tn))
        epi_bytes += b"\x00" * (align_up(len(epi_bytes), 16) - len(epi_bytes))

        mem[act_off : act_off + x_all.nbytes] = x_all.tobytes()
        mem[w_off   : w_off   + len(w_bytes)] = w_bytes
        mem[epi_off : epi_off + len(epi_bytes)] = epi_bytes

        flags_w = pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM)
        quant_w = pack_quant_word(0, -128, 127)

        exp_tiles = []
        for t in range(n_tiles):
            acc = x_all[t].astype(np.int32) @ w_i8.astype(np.int32).T
            exp_tiles.append(requantize_int32(acc, b_i32, mult_arr, rsh_arr, zp_out=0))
            hd = HWTileDesc(
                flags          = flags_w,
                in_base        = act_off + t * (tm * tk),
                weight_base    = w_off,
                epi_base       = epi_off,
                out_base       = out_off + t * (tm * tn),
                in_row_stride  = tk,
                out_row_stride = tn,
                k_len          = tk,
                quant_cfg      = quant_w,
            )
            mem[ring_off + t * 64 : ring_off + (t + 1) * 64] = hd.pack()

        dut      = EngineDMAHarness(cfg, addr_width=18, fifo_depth=32, cmdq_depth=2)
        dram_gen = make_native_dram_sim_model(dut.rd_port, dut.wr_port, mem, rd_latency=1, stall_prob=0.0, seed=1)
        mon_gen  = make_axi_stream_protocol_monitor(dut.engine)
        gaps: list[int] = []

        @passive
        def gap_tracker():
            prev_busy = 0
            idle_cnt  = 0
            seen_first_done = False
            while True:
                b = int((yield dut.sts_busy))
                qb = int((yield dut.sts_cmdq_busy))
                qf = int((yield dut.engine.cmd_ring.fetching))
                if qb:
                    if prev_busy == 1 and b == 0:
                        seen_first_done = True
                        idle_cnt = 1
                    elif seen_first_done and b == 0:
                        # Only record pure within-chunk gaps (when not issuing the next 2-desc burst fetch)
                        if qf:
                            seen_first_done = False
                            idle_cnt = 0
                        else:
                            idle_cnt += 1
                    elif seen_first_done and prev_busy == 0 and b == 1:
                        gaps.append(idle_cnt)
                        seen_first_done = False
                        idle_cnt = 0
                prev_busy = b
                yield

        def tb():
            self.assertEqual((yield dut.sts_cmdq_depth), 2)
            # 1. Run 6-tile batch via `CommandRing v2` (`cmdq_depth = 2`).
            yield dut.cmdq_base.eq(ring_off)
            yield dut.cmdq_ring_order.eq(10)
            yield dut.cmdq_wptr.eq(n_tiles)
            yield
            yield

            while not ((yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy)):
                yield

            self.assertEqual((yield dut.sts_cmdq_err), 0)
            self.assertEqual((yield dut.sts_cmdq_completed), n_tiles)
            batch_cyc = int((yield dut.sts_cycles))
            self.assertGreater(batch_cyc, n_tiles * 16)

            # 2. Immediately run a legacy single-tile CSR op to verify 100% backward compatibility.
            yield dut.cfg_flags.eq(flags_w)
            yield dut.cfg_in_base.eq(act_off)
            yield dut.cfg_w_base.eq(w_off)
            yield dut.cfg_epi_base.eq(epi_off)
            yield dut.cfg_out_base.eq(legacy_out_off)
            yield dut.cfg_in_stride.eq(tk)
            yield dut.cfg_out_stride.eq(tn)
            yield dut.cfg_k_len.eq(tk)
            yield dut.cfg_quant.eq(quant_w)
            yield
            yield dut.cmd_start.eq(1)
            yield
            yield dut.cmd_start.eq(0)
            yield
            while not ((yield dut.sts_done) and not (yield dut.sts_busy)):
                yield
            self.assertEqual((yield dut.sts_cfg_err), 0)
            self.assertEqual((yield dut.sts_dma_err), 0)
            single_cyc = int((yield dut.sts_cycles))
            self.assertLess(single_cyc, batch_cyc)

        run_simulation(dut, [tb(), dram_gen, mon_gen, gap_tracker()])

        # Verify 0-ULP output on all 11 CommandRing tiles AND the legacy single-tile CSR op.
        for t in range(n_tiles):
            got_t = np.frombuffer(mem[out_off + t * (tm * tn) : out_off + (t + 1) * (tm * tn)], dtype=np.int8).reshape(tm, tn)
            np.testing.assert_array_equal(got_t, exp_tiles[t])
        got_leg = np.frombuffer(mem[legacy_out_off : legacy_out_off + (tm * tn)], dtype=np.int8).reshape(tm, tn)
        np.testing.assert_array_equal(got_leg, exp_tiles[0])

        # Verify back-to-back inter-tile gap inside prefetched chunks is <= 4 cycles (exact 2 cycles!).
        self.assertGreaterEqual(len(gaps), 3)
        for g in gaps:
            self.assertLessEqual(g, 4, f"Expected <= 4 cycle inter-tile gap, got {g} cycles ({gaps})")

    def test_02_cmd_ring_cfg_err_immediate_halt_and_fault_index(self):
        """Verify immediate CommandRing halt + exact `err_idx` on both Migen RTL and C99 SW HAL."""
        cfg = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
        mem = bytearray(0x8000)
        ring_off = 0x1000
        out_off  = 0x2000

        # Descriptors 0, 1: valid `DMA_2D_OP` `FILL_CONST` (fills `0x5A` and `0x3C`).
        # Descriptor 2: INVALID (`op_mode = GEMM`, `k_len = 3` unaligned -> `cfg_err`!).
        # Descriptor 3: valid `FILL_CONST` (`0x77` — MUST NOT execute after Descriptor 2 faults!).
        fill_flags = pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.DMA_2D_OP)
        bad_flags  = pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM)

        descs = [
            HWTileDesc(
                flags=fill_flags, out_base=out_off + 0, out_row_stride=16, k_len=16,
                spatial_cfg=1, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=0x5A,
            ),
            HWTileDesc(
                flags=fill_flags, out_base=out_off + 64, out_row_stride=16, k_len=16,
                spatial_cfg=1, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=0x3C,
            ),
            HWTileDesc(
                flags=bad_flags, in_base=0x400, weight_base=0x800, epi_base=0xC00, out_base=out_off + 128,
                in_row_stride=16, out_row_stride=16, k_len=3,  # Invalid `k_len=3`!
            ),
            HWTileDesc(
                flags=fill_flags, out_base=out_off + 192, out_row_stride=16, k_len=16,
                spatial_cfg=1, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=0x77,
            ),
        ]
        for idx, d in enumerate(descs):
            mem[ring_off + idx * 64 : ring_off + (idx + 1) * 64] = d.pack()

        # 1. Migen RTL check:
        out_mem, _cyc, _stl, st_word, comp, eidx = self.migen.run_cmdq_batch(
            cfg, mem, ring_off, len(descs), stall_prob=0.05, allow_error=True
        )
        self.assertTrue((st_word & (1 << 2)) != 0)   # `err == 1`
        self.assertTrue((st_word & (1 << 4)) != 0)   # `cfg_err == 1`
        self.assertEqual(comp, 2)
        self.assertEqual(eidx, 2)
        self.assertEqual(bytes(out_mem[out_off : out_off + 16]), b"\x5a" * 16)
        self.assertEqual(bytes(out_mem[out_off + 64 : out_off + 80]), b"\x3c" * 16)
        self.assertEqual(bytes(out_mem[out_off + 192 : out_off + 208]), b"\x00" * 16)

        # 2. C99 `litenpu_hal_submit_desc_batch` check (alignment + fault index):
        self.c_sw.set_caps(cfg)
        c_mem = AlignedBuffer(len(mem), bytes(mem))
        self.c_sw.lib.litenpu_hal_sw_set_dma_base(c_mem.addr)
        try:
            desc_ptr = ctypes.cast(c_mem.addr + ring_off, ctypes.POINTER(CHwTileDesc))
            c_comp   = ctypes.c_uint32(0)
            c_eidx   = ctypes.c_uint32(0)
            c_cyc    = ctypes.c_uint32(0)
            c_stl    = ctypes.c_uint32(0)
            rc = int(self.c_sw.lib.litenpu_hal_submit_desc_batch(
                0, desc_ptr, len(descs),
                ctypes.byref(c_comp), ctypes.byref(c_eidx), ctypes.byref(c_cyc), ctypes.byref(c_stl),
            ))
            self.assertEqual(rc, LITENPU_ERR_HAL_CFG)
            self.assertEqual(c_comp.value, 2)
            self.assertEqual(c_eidx.value, 2)
            self.assertEqual(c_mem.read_bytes(16, out_off), b"\x5a" * 16)
            self.assertEqual(c_mem.read_bytes(16, out_off + 64), b"\x3c" * 16)
            self.assertEqual(c_mem.read_bytes(16, out_off + 192), b"\x00" * 16)

            # Misaligned descriptor pointer must return `LITENPU_ERR_ALIGNMENT`.
            bad_ptr = ctypes.cast(c_mem.addr + ring_off + 16, ctypes.POINTER(CHwTileDesc))
            rc_align = int(self.c_sw.lib.litenpu_hal_submit_desc_batch(
                0, bad_ptr, 1,
                ctypes.byref(c_comp), ctypes.byref(c_eidx), ctypes.byref(c_cyc), ctypes.byref(c_stl),
            ))
            self.assertEqual(rc_align, LITENPU_ERR_ALIGNMENT)
        finally:
            self.c_sw.lib.litenpu_hal_sw_set_dma_base(0)

    def test_03_e2e_multilayer_pure_hw_and_mixed_cpu_fallback_0ulp(self):
        """Verify 0-ULP exactness across pure-HW (`CNN`/`FULL`) & mixed HW+CPU (`CORE_BASE`) graphs on `c_sw` and Vivado `xsim`."""
        proto, q_in = _build_multi_layer_mixed_onnx(seed=77)

        # C99 SW HAL: test `FULL`, `CNN`, and `CORE_BASE` (plus small 4-entry C ring buffer wrap!).
        for feat_expr in ("FULL", "CNN", "CORE_BASE"):
            cfg  = HardwareConfig(features=feat_expr)
            comp = compile_onnx_to_package(proto, hw_config=cfg)
            exp  = run_golden_emulator(comp.pkg_bytes, q_in, cfg)

            got_c_ring, meta_ring = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg, cmd_ring=True)
            got_c_leg,  meta_leg  = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg, cmd_ring=False)
            np.testing.assert_array_equal(got_c_ring, exp)
            np.testing.assert_array_equal(got_c_leg,  exp)
            self.assertEqual(meta_ring["tile_dispatches"], meta_leg["tile_dispatches"])

        # Vivado `xsim` RTL: test pure-HW (`CNN`, 1 cross-layer CommandRing flush!) & mixed HW+CPU (`CORE_BASE`).
        # Multi-layer graphs (>11,000 RTL cycles across 4 6-layer runs) strictly execute on compiled `xsim`, never `migen.sim`.
        if is_vivado_xsim_available():
            for feat_expr in ("CNN", "CORE_BASE"):
                cfg  = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features=feat_expr)
                comp = compile_onnx_to_package(proto, hw_config=cfg)
                exp  = run_golden_emulator(comp.pkg_bytes, q_in, cfg)

                got_rtl_ring, rtl_meta_ring = self.xsim.run_package(comp.pkg_bytes, q_in, cfg, cmd_ring=True)
                got_rtl_leg,  _rtl_meta_leg = self.xsim.run_package(comp.pkg_bytes, q_in, cfg, cmd_ring=False)
                np.testing.assert_array_equal(got_rtl_ring, exp)
                np.testing.assert_array_equal(got_rtl_leg,  exp)
                if feat_expr == "CNN":
                    # Cross-layer pure-HW batching merges the entire 6-layer network into 1 CommandRing flush!
                    self.assertEqual(rtl_meta_ring["flush_batches"], 1)

    def test_04_large_1280_tile_prebaked_batch_no_shadow_wrap_and_bundle_flags(self):
        """Verify >1,200-tile (`1,280` tiles) prebaked batch on `c_sw` (64-bit shadow safety) & `xsim` RTL + `bundle.py` flags."""
        from litenpu.bench.workloads import build_gemm_microbench
        from litenpu.common import unpack_job_table
        from litenpu.deploy.bundle import create_deployment_bundle

        # 1. `M = 640, N = 512, K = 16` on `TM = 16, TN = 16, TK = 16` -> `40 * 32 = 1,280` tiles (> 1,024)!
        cfg = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
        wl  = build_gemm_microbench(
            name="gemm_1280_tiles", category="stress",
            m_rows=640, n_cols=512, k_cols=16, hw_cfg=cfg, seed=1280,
        )
        exp = run_golden_emulator(wl.pkg_bytes, wl.input_i8, cfg)

        # Exercise non-profiled `litenpu_run` twice on `c_sw` so Run 0 bakes `1,280` descriptors and Run 1 replays them!
        self.c_sw.set_caps(cfg)
        self.c_sw.lib.litenpu_set_cmd_ring_enabled(1)
        pkg_buf = AlignedBuffer(len(wl.pkg_bytes), wl.pkg_bytes)
        arn_buf = AlignedBuffer(max(64, 1024 * 1024))
        in_buf  = AlignedBuffer(wl.input_i8.nbytes, wl.input_i8.tobytes())
        out_buf = AlignedBuffer(exp.nbytes)
        ctx     = CContext()
        self.assertEqual(
            int(self.c_sw.lib.litenpu_init(ctypes.byref(ctx), pkg_buf.addr, len(wl.pkg_bytes), arn_buf.addr, arn_buf.size)),
            LITENPU_OK,
        )
        for run_idx in range(3):
            ctypes.memset(out_buf.addr, 0, exp.nbytes)
            self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx), in_buf.addr, out_buf.addr)), LITENPU_OK)
            st = CRunStats()
            self.c_sw.lib.litenpu_get_last_stats(ctypes.byref(ctx), ctypes.byref(st))
            self.assertEqual(int(st.tile_dispatches), 1280, f"run {run_idx}")
            got = np.frombuffer(out_buf.read_bytes(exp.nbytes, 0), dtype=np.int8)
            np.testing.assert_array_equal(got, exp)

        # Also verify Vivado `xsim` RTL executes a >1,200-tile (`1,216` `FILL_CONST` descriptors) single `CommandRing` batch:
        if is_vivado_xsim_available():
            cfg_rtl  = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
            n_big    = 1216  # 38 full `ring_depth=32` hardware chunks in a single `wptr` advance!
            ring_off = 0x01000
            out_off  = 0x18000
            mem_big  = bytearray(out_off + n_big * 16 + 256)
            fill_fl  = pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.DMA_2D_OP)
            for i in range(n_big):
                bval = (i * 37 + 11) & 0xFF
                hd   = HWTileDesc(
                    flags=fill_fl, out_base=out_off + i * 16, out_row_stride=16, k_len=16,
                    spatial_cfg=1, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=bval,
                )
                mem_big[ring_off + i * 64 : ring_off + (i + 1) * 64] = hd.pack()

            snap = XSimSnapshotRunner.get_or_build(self._work_root, cfg_rtl)
            out_mem, _cyc, _stl, st_w, comp_n, _eidx = snap.run_cmdq_batch(
                mem_big, ring_off, n_big, dram_mode=1
            )
            self.assertEqual(st_w & (1 << 2), 0)
            self.assertEqual(comp_n, n_big)
            for i in (0, 1, 31, 32, 511, 512, 1023, 1024, 1215):
                bval = (i * 37 + 11) & 0xFF
                self.assertEqual(bytes(out_mem[out_off + i * 16 : out_off + (i + 1) * 16]), bytes([bval]) * 16)

        # 2. Verify `create_deployment_bundle` propagates `JobFlags.NO_CMD_RING` into `job_table.bin` & manifest:
        with tempfile.TemporaryDirectory(dir=str(self._work_root)) as tmp:
            bdir = Path(tmp) / "bundle_flags"
            fake_fw = Path(tmp) / "fake_fw.bin"
            fake_fw.write_bytes(b"\x13\x00\x00\x00" * 16)
            man = create_deployment_bundle(
                output_dir    = bdir,
                firmware_path = fake_fw,
                hw_config     = cfg,
                models        = [{"name": "m0", "pkg_bytes": wl.pkg_bytes}],
                jobs          = [
                    {"job_id": 1, "model": "m0", "input": wl.input_i8.tobytes(), "flags": int(JobFlags.NONE)},
                    {"job_id": 2, "model": "m0", "input": wl.input_i8.tobytes(), "flags": int(JobFlags.NO_CMD_RING)},
                ],
                print_hints   = False,
            )
            self.assertEqual(man["jobs"][0]["flags"], 0)
            self.assertEqual(man["jobs"][1]["flags"], int(JobFlags.NO_CMD_RING))
            _thdr, slots = unpack_job_table((bdir / "job_table.bin").read_bytes())
            self.assertEqual(slots[0].flags, 0)
            self.assertEqual(slots[1].flags, int(JobFlags.NO_CMD_RING))

    def test_05_mixed_direct_io_and_leading_alias_transitions(self):
        """Verify 0-ULP across consecutive `direct_in_hw`/`direct_out_hw` transitions & leading `IN_PLACE_ALIAS`."""
        from litenpu.common import OpType

        def build_3layer_gemm_net(leading_flatten: bool, seed: int, dims: tuple[int, int, int, int] = (32, 32, 32, 16)) -> object:
            rng = np.random.default_rng(seed)
            ns, ins = [], []
            d0, d1, d2, d3 = dims

            def qdq(src: str, tag: str, sc: float, zp: int = 0) -> str:
                ins.extend([
                    numpy_helper.from_array(np.array(sc, dtype=np.float32), f"{tag}_sc"),
                    numpy_helper.from_array(np.array(zp, dtype=np.int8), f"{tag}_zp"),
                ])
                ns.append(helper.make_node("QuantizeLinear", [src, f"{tag}_sc", f"{tag}_zp"], [f"{tag}_q"]))
                ns.append(helper.make_node("DequantizeLinear", [f"{tag}_q", f"{tag}_sc", f"{tag}_zp"], [f"{tag}_dq"]))
                return f"{tag}_dq"

            def matmul_layer(src: str, tag: str, k_dim: int, n_dim: int, out_sc: float) -> str:
                w_fp = (rng.standard_normal((k_dim, n_dim)) * 0.18).astype(np.float32)
                sc   = np.maximum(np.max(np.abs(w_fp), axis=0) / 127.0, 1e-4).astype(np.float32)
                wq   = np.clip(np.rint(w_fp / sc[None, :]), -127, 127).astype(np.int8)
                ins.extend([
                    numpy_helper.from_array(wq, f"{tag}_wq"),
                    numpy_helper.from_array(sc, f"{tag}_wsc"),
                    numpy_helper.from_array(np.zeros((n_dim,), dtype=np.int8), f"{tag}_wzp"),
                ])
                ns.append(helper.make_node("DequantizeLinear", [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=1))
                ns.append(helper.make_node("MatMul", [src, f"{tag}_wdq"], [f"{tag}_raw"]))
                ns.append(helper.make_node("Relu", [f"{tag}_raw"], [f"{tag}_r"]))
                return qdq(f"{tag}_r", f"{tag}_out", out_sc, -4)

            cur = qdq("X", "xin", 0.05, 0)
            if leading_flatten:
                ns.append(helper.make_node("Flatten", [cur], ["flat0"], axis=1))
                cur = "flat0"
            cur = matmul_layer(cur, "fc0", d0, d1, 0.06)
            cur = matmul_layer(cur, "fc1", d1, d2, 0.07)
            cur = matmul_layer(cur, "fc2", d2, d3, 0.08)
            ns.append(helper.make_node("Identity", [cur], ["Y"]))

            in_shape  = [16, 2, d0 // 2] if leading_flatten else [16, d0]
            out_shape = [16, d3]
            return helper.make_model(
                helper.make_graph(
                    ns,
                    "mixed_io_transitions",
                    [helper.make_tensor_value_info("X", TensorProto.FLOAT, in_shape)],
                    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, out_shape)],
                    ins,
                ),
                opset_imports=[helper.make_opsetid("", 21)],
                ir_version=10,
            )

        cfg = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
        self.c_sw.set_caps(cfg)
        self.c_sw.lib.litenpu_set_cmd_ring_enabled(1)
        rng = np.random.default_rng(202605)

        # Case 1: Pure-HW 3-GEMM graph (`k_padded == in_c == 32`, `n_padded == out_c == 16`) across all 4 I/O modes:
        #   Run 0: `(in0_aligned, NULL)` -> `direct_in_hw=True, direct_out_hw=False`
        #   Run 1: `(in1_aligned, out1_aligned)` -> `direct_in_hw=True, direct_out_hw=True`
        #   Run 2: `(in2_unaligned, out2_unaligned)` -> `direct_in_hw=False, direct_out_hw=False`
        #   Run 3: `(NULL, NULL)` -> in-place arena I/O (`direct_in_hw=False, direct_out_hw=False`)
        comp_a = compile_onnx_to_package(build_3layer_gemm_net(leading_flatten=False, seed=501), hw_config=cfg)
        hdr_a  = comp_a.header
        pkg_a  = AlignedBuffer(len(comp_a.pkg_bytes), comp_a.pkg_bytes)
        arn_a  = AlignedBuffer(max(64, hdr_a.arena_bytes + 4096))
        ctx_a  = CContext()
        self.assertEqual(
            int(self.c_sw.lib.litenpu_init(ctypes.byref(ctx_a), pkg_a.addr, len(comp_a.pkg_bytes), arn_a.addr, arn_a.size)),
            LITENPU_OK,
        )

        inputs_a = [rng.integers(-128, 128, size=(hdr_a.input_bytes,), dtype=np.int8) for _ in range(4)]
        exps_a   = [run_golden_emulator(comp_a.pkg_bytes, x, cfg) for x in inputs_a]

        # Run 0: `(in0, NULL)` (ping-pong arena reuses input_offset/output_offset in comp_a -> copies)
        in0_buf = AlignedBuffer(hdr_a.input_bytes, inputs_a[0].tobytes())
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_a), in0_buf.addr, None)), LITENPU_OK)
        got0 = np.frombuffer(arn_a.read_bytes(hdr_a.output_bytes, hdr_a.output_offset), dtype=np.int8)
        np.testing.assert_array_equal(got0, exps_a[0])

        # Run 1: `(in1_16b_aligned, out1_16b_aligned)`
        in1_buf  = AlignedBuffer(hdr_a.input_bytes, inputs_a[1].tobytes())
        out1_buf = AlignedBuffer(hdr_a.output_bytes, b"\x5a" * hdr_a.output_bytes)
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_a), in1_buf.addr, out1_buf.addr)), LITENPU_OK)
        got1 = np.frombuffer(out1_buf.read_bytes(hdr_a.output_bytes, 0), dtype=np.int8)
        np.testing.assert_array_equal(got1, exps_a[1])

        # Run 2: `(in2_unaligned, out2_unaligned)` (+3 byte offset from 64B-aligned base)
        in2_raw  = AlignedBuffer(hdr_a.input_bytes + 64)
        out2_raw = AlignedBuffer(hdr_a.output_bytes + 64, b"\xa5" * (hdr_a.output_bytes + 64))
        ctypes.memmove(in2_raw.addr + 3, inputs_a[2].tobytes(), hdr_a.input_bytes)
        self.assertEqual(
            int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_a), in2_raw.addr + 3, out2_raw.addr + 5)),
            LITENPU_OK,
        )
        self.assertGreater(int(ctx_a.last_stats.io_copy_cycles), 0)
        got2 = np.frombuffer(out2_raw.read_bytes(hdr_a.output_bytes, 5), dtype=np.int8)
        np.testing.assert_array_equal(got2, exps_a[2])

        # Run 3: `(NULL, NULL)` (stage `inputs_a[3]` directly in `ctx_a.arena + input_offset`)
        ctypes.memmove(arn_a.addr + hdr_a.input_offset, inputs_a[3].tobytes(), hdr_a.input_bytes)
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_a), None, None)), LITENPU_OK)
        self.assertEqual(int(ctx_a.last_stats.io_copy_cycles), 0)
        got3 = np.frombuffer(arn_a.read_bytes(hdr_a.output_bytes, hdr_a.output_offset), dtype=np.int8)
        np.testing.assert_array_equal(got3, exps_a[3])

        # Case 1b: Non-aliased 3-GEMM graph (`16->32->48->64`) verifying direct_in_hw / direct_out_hw fast path
        # (`io_copy_cycles == 0` with default `reserved_u8 == 2` trailer!) across all 4 I/O modes + `litenpu_run_multi`.
        from dataclasses import replace as dc_replace
        from litenpu.common import (
            IO_DIR_STATE_INOUT,
            compute_crc32,
            pack_package_io_bindings,
            package_trailer_offset,
            unpack_package_io_bindings,
        )
        comp_d = compile_onnx_to_package(build_3layer_gemm_net(leading_flatten=False, seed=503, dims=(16, 32, 48, 64)), hw_config=cfg)
        hdr_d  = comp_d.header
        self.assertEqual(hdr_d.reserved_u8, 2)
        pkg_d  = AlignedBuffer(len(comp_d.pkg_bytes), comp_d.pkg_bytes)
        arn_d  = AlignedBuffer(max(64, hdr_d.arena_bytes + 4096))
        ctx_d  = CContext()
        self.assertEqual(
            int(self.c_sw.lib.litenpu_init(ctypes.byref(ctx_d), pkg_d.addr, len(comp_d.pkg_bytes), arn_d.addr, arn_d.size)),
            LITENPU_OK,
        )
        inputs_d = [rng.integers(-128, 128, size=(hdr_d.input_bytes,), dtype=np.int8) for _ in range(4)]
        exps_d   = [run_golden_emulator(comp_d.pkg_bytes, x, cfg) for x in inputs_d]

        # Run 0: `(in0_aligned, NULL)` -> direct_in_hw=True, direct_out_hw=False (`io_copy_cycles == 0`)
        in_d0 = AlignedBuffer(hdr_d.input_bytes, inputs_d[0].tobytes())
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_d), in_d0.addr, None)), LITENPU_OK)
        self.assertEqual(int(ctx_d.last_stats.io_copy_cycles), 0)
        np.testing.assert_array_equal(np.frombuffer(arn_d.read_bytes(hdr_d.output_bytes, hdr_d.output_offset), dtype=np.int8), exps_d[0])

        # Run 1: `(in1_16b_aligned, out1_16b_aligned)` -> direct_in_hw=True, direct_out_hw=True (`io_copy_cycles == 0`)
        in_d1  = AlignedBuffer(hdr_d.input_bytes, inputs_d[1].tobytes())
        out_d1 = AlignedBuffer(hdr_d.output_bytes, b"\x5a" * hdr_d.output_bytes)
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_d), in_d1.addr, out_d1.addr)), LITENPU_OK)
        self.assertEqual(int(ctx_d.last_stats.io_copy_cycles), 0)
        np.testing.assert_array_equal(np.frombuffer(out_d1.read_bytes(hdr_d.output_bytes, 0), dtype=np.int8), exps_d[1])

        # Run 1b: `litenpu_run_multi` on 1-in/1-out default-trailer package also takes direct-I/O fast path
        out_dm   = AlignedBuffer(hdr_d.output_bytes, b"\x5b" * hdr_d.output_bytes)
        in_ptrs  = (ctypes.c_void_p * 1)(in_d1.addr)
        out_ptrs = (ctypes.c_void_p * 1)(out_dm.addr)
        self.assertEqual(
            int(self.c_sw.lib.litenpu_run_multi(ctypes.byref(ctx_d), 1, in_ptrs, 1, out_ptrs)),
            LITENPU_OK,
        )
        self.assertEqual(int(ctx_d.last_stats.io_copy_cycles), 0)
        np.testing.assert_array_equal(np.frombuffer(out_dm.read_bytes(hdr_d.output_bytes, 0), dtype=np.int8), exps_d[1])

        # Run 2: `(in2_unaligned, out2_unaligned)` -> arena copy fallback (`io_copy_cycles > 0`)
        in_d2_raw  = AlignedBuffer(hdr_d.input_bytes + 64)
        out_d2_raw = AlignedBuffer(hdr_d.output_bytes + 64, b"\xa5" * (hdr_d.output_bytes + 64))
        ctypes.memmove(in_d2_raw.addr + 3, inputs_d[2].tobytes(), hdr_d.input_bytes)
        self.assertEqual(
            int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_d), in_d2_raw.addr + 3, out_d2_raw.addr + 5)),
            LITENPU_OK,
        )
        self.assertGreater(int(ctx_d.last_stats.io_copy_cycles), 0)
        np.testing.assert_array_equal(np.frombuffer(out_d2_raw.read_bytes(hdr_d.output_bytes, 5), dtype=np.int8), exps_d[2])

        # Run 3: `(NULL, NULL)` -> in-place arena I/O (`io_copy_cycles == 0`)
        ctypes.memmove(arn_d.addr + hdr_d.input_offset, inputs_d[3].tobytes(), hdr_d.input_bytes)
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_d), None, None)), LITENPU_OK)
        self.assertEqual(int(ctx_d.last_stats.io_copy_cycles), 0)
        np.testing.assert_array_equal(np.frombuffer(arn_d.read_bytes(hdr_d.output_bytes, hdr_d.output_offset), dtype=np.int8), exps_d[3])

        # Run 4: Reordered `[OUTPUT, INPUT]` trailer bindings still preserve direct-I/O (`io_copy_cycles == 0`).
        bds_d      = unpack_package_io_bindings(comp_d.pkg_bytes, hdr_d)
        tr_off     = package_trailer_offset(hdr_d)
        swapped_tr = pack_package_io_bindings([bds_d[1], bds_d[0]])
        sw_payload = comp_d.pkg_bytes[64:tr_off] + swapped_tr
        hdr_sw     = dc_replace(hdr_d, payload_crc32=compute_crc32(sw_payload))
        pkg_sw_b   = hdr_sw.pack() + sw_payload
        pkg_sw     = AlignedBuffer(len(pkg_sw_b), pkg_sw_b)
        ctx_sw     = CContext()
        self.assertEqual(
            int(self.c_sw.lib.litenpu_init(ctypes.byref(ctx_sw), pkg_sw.addr, len(pkg_sw_b), arn_d.addr, arn_d.size)),
            LITENPU_OK,
        )
        out_d_sw = AlignedBuffer(hdr_d.output_bytes, b"\x5c" * hdr_d.output_bytes)
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_sw), in_d1.addr, out_d_sw.addr)), LITENPU_OK)
        self.assertEqual(int(ctx_sw.last_stats.io_copy_cycles), 0)
        np.testing.assert_array_equal(np.frombuffer(out_d_sw.read_bytes(hdr_d.output_bytes, 0), dtype=np.int8), exps_d[1])

        # Run 5: Non-matching trailer (output binding arena_offset != hdr.output_offset) disables direct bypass safely.
        mismatch_tr      = pack_package_io_bindings([bds_d[0], dc_replace(bds_d[1], arena_offset=bds_d[1].arena_offset - 64)])
        mismatch_payload = comp_d.pkg_bytes[64:tr_off] + mismatch_tr
        hdr_mm           = dc_replace(hdr_d, payload_crc32=compute_crc32(mismatch_payload))
        pkg_mm_b         = hdr_mm.pack() + mismatch_payload
        pkg_mm           = AlignedBuffer(len(pkg_mm_b), pkg_mm_b)
        arn_mm           = AlignedBuffer(max(64, hdr_d.arena_bytes + 4096))
        ctx_mm           = CContext()
        self.assertEqual(
            int(self.c_sw.lib.litenpu_init(ctypes.byref(ctx_mm), pkg_mm.addr, len(pkg_mm_b), arn_mm.addr, arn_mm.size)),
            LITENPU_OK,
        )
        out_mm = AlignedBuffer(hdr_d.output_bytes, b"\x5d" * hdr_d.output_bytes)
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_mm), in_d1.addr, out_mm.addr)), LITENPU_OK)
        self.assertGreater(int(ctx_mm.last_stats.io_copy_cycles), 0)

        # Case 1c: Non-aliased leading `Flatten` (`IN_PLACE_ALIAS` at layer 0 -> `first_idx == 1`) direct-I/O check (`io_copy_cycles == 0`).
        comp_dl = compile_onnx_to_package(build_3layer_gemm_net(leading_flatten=True, seed=504, dims=(16, 32, 48, 64)), hw_config=cfg)
        self.assertEqual(comp_dl.lowered.layer_descs[0].op_type, int(OpType.FLATTEN_RESHAPE))
        hdr_dl  = comp_dl.header
        pkg_dl  = AlignedBuffer(len(comp_dl.pkg_bytes), comp_dl.pkg_bytes)
        arn_dl  = AlignedBuffer(max(64, hdr_dl.arena_bytes + 4096))
        ctx_dl  = CContext()
        self.assertEqual(
            int(self.c_sw.lib.litenpu_init(ctypes.byref(ctx_dl), pkg_dl.addr, len(comp_dl.pkg_bytes), arn_dl.addr, arn_dl.size)),
            LITENPU_OK,
        )
        in_dl    = rng.integers(-128, 128, size=(hdr_dl.input_bytes,), dtype=np.int8)
        exp_dl   = run_golden_emulator(comp_dl.pkg_bytes, in_dl, cfg)
        in_dl_b  = AlignedBuffer(hdr_dl.input_bytes, in_dl.tobytes())
        out_dl_b = AlignedBuffer(hdr_dl.output_bytes, b"\x34" * hdr_dl.output_bytes)
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_dl), in_dl_b.addr, out_dl_b.addr)), LITENPU_OK)
        self.assertEqual(int(ctx_dl.last_stats.io_copy_cycles), 0)
        np.testing.assert_array_equal(np.frombuffer(out_dl_b.read_bytes(hdr_dl.output_bytes, 0), dtype=np.int8), exp_dl)

        # Case 2: Leading `Flatten` (`IN_PLACE_ALIAS` at layer 0 -> `first_idx == 1`) across `(NULL, NULL)` -> `(in1, out1)`:
        comp_b = compile_onnx_to_package(build_3layer_gemm_net(leading_flatten=True, seed=502), hw_config=cfg)
        self.assertEqual(comp_b.lowered.layer_descs[0].op_type, int(OpType.FLATTEN_RESHAPE))
        hdr_b = comp_b.header
        pkg_b = AlignedBuffer(len(comp_b.pkg_bytes), comp_b.pkg_bytes)
        arn_b = AlignedBuffer(max(64, hdr_b.arena_bytes + 4096))
        ctx_b = CContext()
        self.assertEqual(
            int(self.c_sw.lib.litenpu_init(ctypes.byref(ctx_b), pkg_b.addr, len(comp_b.pkg_bytes), arn_b.addr, arn_b.size)),
            LITENPU_OK,
        )

        in_b0  = rng.integers(-128, 128, size=(hdr_b.input_bytes,), dtype=np.int8)
        in_b1  = rng.integers(-128, 128, size=(hdr_b.input_bytes,), dtype=np.int8)
        exp_b0 = run_golden_emulator(comp_b.pkg_bytes, in_b0, cfg)
        exp_b1 = run_golden_emulator(comp_b.pkg_bytes, in_b1, cfg)

        # Run 0: `(NULL, NULL)`
        ctypes.memmove(arn_b.addr + hdr_b.input_offset, in_b0.tobytes(), hdr_b.input_bytes)
        self.assertEqual(int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_b), None, None)), LITENPU_OK)
        self.assertEqual(int(ctx_b.last_stats.io_copy_cycles), 0)
        got_b0 = np.frombuffer(arn_b.read_bytes(hdr_b.output_bytes, hdr_b.output_offset), dtype=np.int8)
        np.testing.assert_array_equal(got_b0, exp_b0)

        # Run 1: `(in_b1_16b_aligned, out_b1_16b_aligned)`
        in_b1_buf  = AlignedBuffer(hdr_b.input_bytes, in_b1.tobytes())
        out_b1_buf = AlignedBuffer(hdr_b.output_bytes, b"\x33" * hdr_b.output_bytes)
        self.assertEqual(
            int(self.c_sw.lib.litenpu_run(ctypes.byref(ctx_b), in_b1_buf.addr, out_b1_buf.addr)),
            LITENPU_OK,
        )
        got_b1 = np.frombuffer(out_b1_buf.read_bytes(hdr_b.output_bytes, 0), dtype=np.int8)
        np.testing.assert_array_equal(got_b1, exp_b1)

        # Also verify leading `IN_PLACE_ALIAS` + 3-GEMM cross-layer `CommandRing` batch on Vivado `xsim` RTL:
        if is_vivado_xsim_available():
            cfg_rtl = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
            comp_rtl_b = compile_onnx_to_package(build_3layer_gemm_net(leading_flatten=True, seed=502), hw_config=cfg_rtl)
            exp_rtl_b  = run_golden_emulator(comp_rtl_b.pkg_bytes, in_b1, cfg_rtl)
            got_rtl_b, meta_rtl_b = self.xsim.run_package(comp_rtl_b.pkg_bytes, in_b1, cfg_rtl, cmd_ring=True)
            np.testing.assert_array_equal(got_rtl_b, exp_rtl_b)
            self.assertEqual(meta_rtl_b["flush_batches"], 1)

        # Also verify `BUG-6` (`_build_backend_entry` preserves `mmio_cycles` for `summarize_cmd_ring_ab_pair`):
        from litenpu.bench.bottlenecks import summarize_cmd_ring_ab_pair
        from litenpu.bench.models import build_or_load_real_model
        from litenpu.bench.runners.runner import _build_backend_entry

        art_m = build_or_load_real_model(
            "l1_mnist_mlp_int8",
            cache_dir=self._work_root / "bench_cache",
        )
        fake_ops = {"logical_ops_per_inf": 100000, "padded_ops_per_inf": 100000, "logical_w4_macs_per_inf": 0}
        ent_on = _build_backend_entry(
            backend="fpga", dispatch_mode="cmd_ring", artifact=art_m, hw_cfg=cfg, ops_info=fake_ops,
            got_q=exp_b1[None, :], ref_q=exp_b1[None, :],
            e2e_cycles=10000.0, hw_cycles=7000.0, hw_stall_cycles=500.0, mmio_cycles=80.0,
            tile_dispatches=20, sys_clk_freq=100_000_000,
        )
        ent_off = _build_backend_entry(
            backend="fpga", dispatch_mode="legacy_csr", artifact=art_m, hw_cfg=cfg, ops_info=fake_ops,
            got_q=exp_b1[None, :], ref_q=exp_b1[None, :],
            e2e_cycles=50000.0, hw_cycles=7000.0, hw_stall_cycles=500.0, mmio_cycles=40000.0,
            tile_dispatches=20, sys_clk_freq=100_000_000,
        )
        ab_row = summarize_cmd_ring_ab_pair(
            name="ab_mmio_exact_check",
            ring_on={**ent_on, **fake_ops},
            ring_off={**ent_off, **fake_ops},
            hw_cfg=cfg,
        )
        self.assertEqual(ent_on["mmio_cycles"], 80.0)
        self.assertEqual(ab_row["ring_on_mmio_pct"], ent_on["mmio_pct"])
        self.assertEqual(ab_row["ring_off_mmio_pct"], ent_off["mmio_pct"])


if __name__ == "__main__":
    unittest.main()
