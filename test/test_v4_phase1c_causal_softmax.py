#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1C-B1b Vivado `xsim` Verification for `ROW_SOFTMAX` `NORM_AUX_CAUSAL_ROW_INC`."""

from __future__ import annotations

import math
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from litenpu.common import (
    AddrSpaceID, ChannelEpilogue, DMAOpSubMode, DType, HWOpMode, HWTileDesc, HardwareConfig,
    NORM_AUX_CAUSAL_ROW_INC, align_up, compute_softmax_lut_quantized, eval_softmax_rows_from_params,
    get_build_dir, pack_addr_space_cfg, quantize_multiplier,
)
from test.harness import XSimSnapshotRunner, is_vivado_xsim_available, pack_flags_word, pack_quant_word

_CP_FLAGS = pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.DMA_2D_OP)


def _pack_sm_epi(in_scale: float, out_scale: float) -> tuple[bytes, int, int, int]:
    exp_m, exp_sh = quantize_multiplier(float(in_scale) * 32.0)
    inv_u32       = max(1, int(math.floor((1.0 / float(out_scale)) * 65536.0 + 0.5)))
    inv_i32       = inv_u32 if inv_u32 < (1 << 31) else (inv_u32 - (1 << 32))
    return ChannelEpilogue(int(inv_i32), int(exp_m), int(exp_sh)).pack() + (b"\x00" * 4), int(exp_m), int(exp_sh), int(inv_u32)


def _sm_desc(
    in_base: int, epi_base: int, out_base: int, row_bytes: int, num_rows: int, c_valid: int, *,
    op_mode: HWOpMode = HWOpMode.ROW_SOFTMAX, in_dt: DType = DType.INT8, out_dt: DType = DType.INT8,
    in_zp: int = 0, out_zp: int = -128, cmin: int = -128, cmax: int = 127,
    window_cfg: int = NORM_AUX_CAUSAL_ROW_INC, max_c_valid: int = 0,
    in_stride: int | None = None, out_stride: int | None = None, in_sp: int = 0, epi_sp: int = 0, out_sp: int = 0,
) -> HWTileDesc:
    fl = pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=op_mode, in_dtype=in_dt, w_dtype=DType.INT8, m_valid=0, out_dtype=out_dt)
    return HWTileDesc(
        flags=fl, in_base=in_base, epi_base=epi_base, out_base=out_base,
        in_row_stride=row_bytes if in_stride is None else in_stride, out_row_stride=row_bytes if out_stride is None else out_stride,
        k_len=row_bytes, quant_cfg=pack_quant_word(out_zp, cmin, cmax), spatial_cfg=((c_valid & 0xFFFF) << 16) | (num_rows & 0xFFFF),
        window_cfg=window_cfg, pad_zp_cfg=in_zp & 0xFF, tile_coord=max_c_valid & 0xFFFF,
        addr_space_cfg=pack_addr_space_cfg(in_space=in_sp, epi_space=epi_sp, out_space=out_sp),
    )


def _gen_causal_input(rng: np.random.Generator, nr: int, s_len: int, rb: int, dist: str, np_dt, c_base: int) -> np.ndarray:
    lo, hi = (0, 255) if np_dt == np.uint8 else (-128, 127)
    if dist == "uniform":
        core = rng.integers(lo, hi + 1, size=(nr, s_len), dtype=np_dt)
    elif dist == "extreme":
        core = rng.choice(np.array([lo, lo + 1, (lo + hi) // 2, hi - 1, hi], dtype=np_dt), size=(nr, s_len))
    else:
        r_ix, c_ix = np.arange(nr, dtype=np.int32)[:, None], np.arange(s_len, dtype=np.int32)[None, :]
        core = np.clip(lo + ((r_ix * 19 + c_ix * 7) % 251), lo, hi).astype(np_dt)
    buf = np.full((nr, rb), hi, dtype=np_dt)  # Extreme max (+127 / 255) noise in all masked & padding cols!
    for r in range(nr):
        buf[r, :min(s_len, c_base + r)] = core[r, :min(s_len, c_base + r)]
    return buf


@unittest.skipUnless(is_vivado_xsim_available(), "Vivado xsim is required for Phase 1C-B1b verification.")
class TestV4Phase1CCausalSoftmax(unittest.TestCase):
    """Vivado `xsim` verification of `ROW_SOFTMAX` `NORM_AUX_CAUSAL_ROW_INC` (`1 << 0`)."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("phase1c_verify")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir  = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="b1b_causal_")
        cls._work_dir = Path(cls._tmp_dir.name)
        cls.cfg  = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="SEQ_TF", onchip_arena_bytes=32768)
        cls.snap = XSimSnapshotRunner.get_or_build(cls._work_dir, cls.cfg)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def _run_xsim(self, mem: bytes | bytearray, ring_off: int, count: int, *, allow_error: bool = False):
        err_log, out_mem, comp = "", bytearray(), 0
        try:
            out_mem, _cy, _st, _stw, comp, _ = self.snap.run_cmdq_batch(mem, ring_off, count, dram_mode=0)
        except AssertionError as exc:
            if not allow_error:
                raise
            err_log = str(exc)
        log = err_log + "\n" + (self.snap.sim_dir / "xsim.log").read_text(encoding="utf-8")
        m   = re.search(r"XSIM_CMDQ_FAIL done=(\d+) busy=(\d+) err=(\d+) derr=(\d+) cerr=(\d+) comp=(\d+) eidx=(\d+)", log)
        if not allow_error:
            self.assertIsNone(m, f"Unexpected xsim cmdq failure:\n{log}")
            self.assertEqual(comp, count)
        return out_mem, comp, (tuple(int(g) for g in m.groups()) if m else None)

    def test_01_odd_scales_dtypes_distributions_and_noise_isolation(self) -> None:
        """Verify `S = 1, 7, 13, 16, 50, 197` x `INT8/UINT8` x 3 distributions with `+127/255` masked noise."""
        rng, ring_off, cur_off = np.random.default_rng(0x1CB1B01), 0x1000, 0x5000
        mem, descs, checks, row_map = bytearray(0x90000), [], [], {1: 3, 7: 10, 13: 15, 16: 6, 50: 7, 197: 5}
        dt_specs = ((DType.INT8, np.int8, 0.0625, 1.0 / 256.0, -7, -128, -128, 127), (DType.UINT8, np.uint8, 0.085, 1.0 / 255.0, 120, 0, 0, 255))
        for dt_i, (dt, np_dt, in_sc, out_sc, in_zp, out_zp, cmin, cmax) in enumerate(dt_specs):
            epi_b, exp_m, exp_sh, inv_q16 = _pack_sm_epi(in_sc, out_sc)
            epi_off = align_up(cur_off, 64)
            mem[epi_off : epi_off + len(epi_b)], cur_off = epi_b, epi_off + 64
            for s_i, s_len in enumerate((1, 7, 13, 16, 50, 197)):
                rb, nr = align_up(s_len, 16), row_map[s_len]
                for d_i, dist in enumerate(("uniform", "extreme", "ramp")):
                    in_str, out_str = rb + (16 if ((s_i + d_i) & 1) and nr > 1 else 0), rb + (32 if ((dt_i + d_i) & 1) and nr > 1 else 0)
                    x_mat, in_off   = _gen_causal_input(rng, nr, s_len, rb, dist, np_dt, 1), align_up(cur_off, 64)
                    for r in range(nr):
                        mem[in_off + r * in_str : in_off + r * in_str + rb] = x_mat[r].tobytes()
                    span, out_off = (nr - 1) * out_str + rb, align_up(in_off + nr * in_str + 64, 64)
                    mem[out_off - 32 : out_off + span + 32], cur_off = b"\xA5" * (span + 64), out_off + span + 64
                    ref_s = eval_softmax_rows_from_params(x_mat[:, :s_len], exp_m, exp_sh, inv_q16, out_zp, cmin, cmax, np_dt, causal_mask=True, causal_base=1, seq_rows_per_head=nr + 4)
                    if s_i == 2 and d_i == 0:
                        self.assertTrue(np.array_equal(ref_s, compute_softmax_lut_quantized(x_mat[:, :s_len], in_sc, out_sc, out_zp, cmin, cmax, np_dt, causal_mask=True, causal_base=1, seq_rows_per_head=nr + 4)))
                    mz, exp = int(np.clip(out_zp, cmin, cmax)), bytearray(b"\xA5" * span)
                    for r in range(nr):
                        row_exp = np.full((rb,), mz, dtype=np_dt); row_exp[:s_len] = ref_s[r]
                        exp[r * out_str : r * out_str + rb] = row_exp.tobytes()
                    descs.append(_sm_desc(in_off, epi_off, out_off, rb, nr, 1, in_dt=dt, out_dt=dt, in_zp=in_zp, out_zp=out_zp, cmin=cmin, cmax=cmax, max_c_valid=s_len, in_stride=in_str, out_stride=out_str))
                    checks.append((f"S={s_len} dt={dt.name} {dist}", out_off, span, bytes(exp)))

        for i, d in enumerate(descs):
            mem[ring_off + i * 64 : ring_off + (i + 1) * 64] = d.pack()
        self.snap.reset_onchip_state()
        out_mem, _, _ = self._run_xsim(mem[:align_up(cur_off, 64)], ring_off, len(descs))
        for tag, out_off, span, exp_b in checks:
            self.assertEqual(bytes(out_mem[out_off - 32 : out_off]), b"\xA5" * 32, tag)
            self.assertEqual(bytes(out_mem[out_off : out_off + span]), exp_b, tag)
            self.assertEqual(bytes(out_mem[out_off + span : out_off + span + 32]), b"\xA5" * 32, tag)

    def test_02_chunked_c_valid_base_kv_offset_onchip_and_custom_clamps(self) -> None:
        """Verify `c_valid_base = 1, 17, 33`, `AddrSpaceID.ONCHIP (7)` & custom `[clamp_min, clamp_max]`."""
        rng, mem = np.random.default_rng(0x1CB1B02), bytearray(0x30000)
        epi_i8, em_i, es_i, iv_i = _pack_sm_epi(0.075, 1.0 / 200.0)
        epi_u8, em_u, es_u, iv_u = _pack_sm_epi(0.055, 1.0 / 220.0)
        i_base, kv_base, e_base, o_base = 0x4000, 0x6000, 0x9000, 0xB000
        mem[e_base : e_base + 0x10], mem[e_base + 0x40 : e_base + 0x50] = epi_i8, epi_u8

        # A) Chunked `c_valid_base = 1` (rows 0..15) + `c_valid_base = 17` (rows 16..26), `clamp_min (-60) > out_zp (-120)`:
        s_a, rb_a, nr_a, oz_a, cmn_a, cmx_a = 27, 32, 27, -120, -60, 95
        x_a = _gen_causal_input(rng, nr_a, s_a, rb_a, "uniform", np.int8, 1)
        mem[i_base : i_base + x_a.nbytes] = x_a.tobytes()
        ref_a = np.full((nr_a, rb_a), -60, dtype=np.int8)
        ref_a[:, :s_a] = eval_softmax_rows_from_params(x_a[:, :s_a], em_i, es_i, iv_i, oz_a, cmn_a, cmx_a, np.int8, causal_mask=True, causal_base=1)

        # B) KV-cache `c_valid_base = 33` (`S = 45`, `rb = 48`, `nr = 15`), UINT8 `clamp_min (48) > out_zp (12)` in OnChip (7):
        s_b, rb_b, nr_b, oz_b, cmn_b, cmx_b = 45, 48, 15, 12, 48, 215
        x_b = _gen_causal_input(rng, nr_b, s_b, rb_b, "extreme", np.uint8, 33)
        mem[kv_base : kv_base + x_b.nbytes] = x_b.tobytes()
        ref_b = np.full((nr_b, rb_b), 48, dtype=np.uint8)
        ref_b[:, :s_b] = eval_softmax_rows_from_params(x_b[:, :s_b], em_u, es_u, iv_u, oz_b, cmn_b, cmx_b, np.uint8, causal_mask=True, causal_base=33, seq_rows_per_head=nr_b + 4)

        # C) Upper-clamp masked zero (`clamp_max = 25 < out_zp = 60 -> mz = 25`) in `SpaceID=7` -> DRAM:
        s_c, rb_c, nr_c, oz_c, cmn_c, cmx_c = 19, 32, 6, 60, -100, 25
        x_c = _gen_causal_input(rng, nr_c, s_c, rb_c, "ramp", np.int8, 17)
        mem[i_base + 0x800 : i_base + 0x800 + x_c.nbytes] = x_c.tobytes()
        ref_c = np.full((nr_c, rb_c), 25, dtype=np.int8)
        ref_c[:, :s_c] = eval_softmax_rows_from_params(x_c[:, :s_c], em_i, es_i, iv_i, oz_c, cmn_c, cmx_c, np.int8, causal_mask=True, causal_base=17, seq_rows_per_head=16)

        cp = lambda s, d, n, ss, ds: HWTileDesc(flags=_CP_FLAGS, in_base=s, out_base=d, in_row_stride=n, out_row_stride=n, k_len=n, spatial_cfg=1, window_cfg=int(DMAOpSubMode.COPY_2D), addr_space_cfg=pack_addr_space_cfg(in_space=ss, out_space=ds))
        descs = [
            HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, e_base), HWTileDesc.make_set_base(AddrSpaceID.INPUT, i_base),
            HWTileDesc.make_set_base(AddrSpaceID.OUTPUT,  o_base), HWTileDesc.make_set_base(AddrSpaceID.AUX_KV, kv_base),
            _sm_desc(0x000, 0x00, 0x000, rb_a, 16, 1, out_zp=oz_a, cmin=cmn_a, cmax=cmx_a, max_c_valid=s_a, in_sp=3, epi_sp=1, out_sp=4),
            _sm_desc(16 * rb_a, 0x00, 16 * rb_a, rb_a, 11, 17, out_zp=oz_a, cmin=cmn_a, cmax=cmx_a, max_c_valid=s_a, in_sp=3, epi_sp=1, out_sp=4),
            cp(0x000, 0x0000, x_b.nbytes, 5, 7), cp(0x040, 0x1000, 16, 1, 7),
            _sm_desc(0x0000, 0x1000, 0x2000, rb_b, nr_b, 33, in_dt=DType.UINT8, out_dt=DType.UINT8, out_zp=oz_b, cmin=cmn_b, cmax=cmx_b, max_c_valid=s_b, in_sp=7, epi_sp=7, out_sp=7),
            cp(0x2000, 0x1000, ref_b.nbytes, 7, 4), cp(0x800, 0x3000, x_c.nbytes, 3, 7),
            _sm_desc(0x3000, 0x00, 0x1800, rb_c, nr_c, 17, out_zp=oz_c, cmin=cmn_c, cmax=cmx_c, max_c_valid=s_c, in_sp=7, epi_sp=1, out_sp=4),
        ]
        for i, d in enumerate(descs):
            mem[0x1000 + i * 64 : 0x1000 + (i + 1) * 64] = d.pack()
        self.snap.reset_onchip_state()
        out_mem, _, _ = self._run_xsim(mem, 0x1000, len(descs))
        self.assertEqual(bytes(out_mem[o_base : o_base + ref_a.nbytes]), ref_a.tobytes())
        self.assertEqual(bytes(out_mem[o_base + 0x1000 : o_base + 0x1000 + ref_b.nbytes]), ref_b.tobytes())
        self.assertEqual(bytes(out_mem[o_base + 0x1800 : o_base + 0x1800 + ref_c.nbytes]), ref_c.tobytes())

    def test_03_illegal_window_cfg_halt_and_legacy_softmax_recovery(self) -> None:
        """Verify `LAYERNORM/RMSNORM` `window_cfg=1` & `ROW_SOFTMAX` `window_cfg=2` `cfg_err` halt + recovery."""
        rng = np.random.default_rng(0x1CB1B03)
        epi_sm, em, es, iv = _pack_sm_epi(0.0625, 1.0 / 256.0)
        epi_nm = ChannelEpilogue(65, 0, 0).pack() + ChannelEpilogue(0, 65536, 0).pack() + (b"\x00" * 8)
        x_ok   = _gen_causal_input(rng, 4, 13, 16, "uniform", np.int8, 1)
        bad_cases = (
            _sm_desc(0x2000, 0x3040, 0x4200, 16, 4, 13, op_mode=HWOpMode.LAYERNORM,   window_cfg=NORM_AUX_CAUSAL_ROW_INC),
            _sm_desc(0x2000, 0x3040, 0x4200, 16, 4, 13, op_mode=HWOpMode.RMSNORM,     window_cfg=NORM_AUX_CAUSAL_ROW_INC),
            _sm_desc(0x2000, 0x3000, 0x4200, 16, 4,  1, op_mode=HWOpMode.ROW_SOFTMAX, window_cfg=2, max_c_valid=13),
            _sm_desc(0x2000, 0x3000, 0x4200, 16, 4, 14, op_mode=HWOpMode.ROW_SOFTMAX, window_cfg=1, max_c_valid=13),
        )
        for bad_d in bad_cases:
            mem = bytearray(0x6000)
            mem[0x2000 : 0x2000 + x_ok.nbytes], mem[0x3000 : 0x3010], mem[0x3040 : 0x3060] = x_ok.tobytes(), epi_sm, epi_nm
            ring = [_sm_desc(0x2000, 0x3000, 0x4000, 16, 4, 1, max_c_valid=13), bad_d, _sm_desc(0x2000, 0x3000, 0x4400, 16, 4, 1, max_c_valid=13)]
            for i, d in enumerate(ring):
                mem[0x1000 + i * 64 : 0x1000 + (i + 1) * 64] = d.pack()
            _, _, err_info = self._run_xsim(mem, 0x1000, len(ring), allow_error=True)
            self.assertEqual(err_info, (1, 0, 1, 0, 1, 1, 1))

        rec   = bytearray(0x8000)
        x_leg = np.full((6, 16), 127, dtype=np.int8); x_leg[:, :13] = rng.integers(-128, 128, size=(6, 13), dtype=np.int8)
        x_cau = _gen_causal_input(rng, 7, 19, 32, "ramp", np.int8, 3)
        rec[0x2000 : 0x2000 + x_leg.nbytes], rec[0x2400 : 0x2400 + x_cau.nbytes], rec[0x3000 : 0x3010] = x_leg.tobytes(), x_cau.tobytes(), epi_sm
        r_descs = [
            _sm_desc(0x2000, 0x3000, 0x4000, 16, 6, 13, out_zp=-100, cmin=-90, cmax=120, window_cfg=0, max_c_valid=0),
            _sm_desc(0x2400, 0x3000, 0x4400, 32, 7,  3, out_zp=-100, cmin=-90, cmax=120, window_cfg=NORM_AUX_CAUSAL_ROW_INC, max_c_valid=19),
        ]
        for i, d in enumerate(r_descs):
            rec[0x1000 + i * 64 : 0x1000 + (i + 1) * 64] = d.pack()
        out_r, _, _ = self._run_xsim(rec, 0x1000, len(r_descs))
        exp_leg = np.full((6, 16), -100, dtype=np.int8)  # Legacy `window_cfg = 0` pads tail `13..15` with `out_zp`
        exp_leg[:, :13] = eval_softmax_rows_from_params(x_leg[:, :13], em, es, iv, -100, -90, 120, np.int8, causal_mask=False)
        exp_cau = np.full((7, 32), -90, dtype=np.int8)   # Causal `window_cfg = 1` pads masked & tail with `clamp(out_zp)`
        exp_cau[:, :19] = eval_softmax_rows_from_params(x_cau[:, :19], em, es, iv, -100, -90, 120, np.int8, causal_mask=True, causal_base=3, seq_rows_per_head=16)
        self.assertEqual(bytes(out_r[0x4000 : 0x4000 + exp_leg.nbytes]), exp_leg.tobytes())
        self.assertEqual(bytes(out_r[0x4400 : 0x4400 + exp_cau.nbytes]), exp_cau.tobytes())


if __name__ == "__main__":
    unittest.main()
