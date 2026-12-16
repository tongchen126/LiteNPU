# Verification Guide

LiteNPU targets **bit-exact equivalence** across the verification stack: for any supported operator and feature set, the Graph IR reference (`ir`), the independent v6 `GoldenTileEmulator` (`emulator`), and the v6 mechanical ExecutionPlan runtime (`mockplan`) should produce byte-identical quantized outputs (0 ULP, not a float tolerance). Later phases add production runtime, RTL, and board verification; **final board verification is planned for Phase 8** and is not claimed by this document.

> **Phase 4 implementation status (working tree; independently verified PASS; ready for the Phase 4 commit — no commit hash claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 4 implementation is complete and independently verified: `V-STATIC-P4` PASS zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile, no RTL/target changes all PASS) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin` unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix 3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix; no board tests/no large `migen.sim`). Full 41/41 3-tier sweep passes, required-5/W4 proxies pass, 63 test files, one documented opt-in skip. The reusable harness registers exactly three canonical tiers: **`ir`**, **`emulator`**, and **`mockplan`**; all operate on v6-only packages (v4/v5/unknown cleanly rejected with `LITENPU_ERR_BAD_ABI`). Former hardware/software harness tiers were removed. Clean-build bitstreams and `.pkg.bin` packages have no compatibility with pre-3B artifacts.

This guide covers the canonical verification tiers, when to use each, and how the [model-matrix suite](../test/model_matrix/README.md) fits in.

---

## 1. Verification tiers

| Tier | What runs | Requires | Cost | Best for |
|---|---|---|---|---|
| `ir` | Pure-Python Graph IR evaluator (`evaluate_graph_ir`) | Python + ONNX | seconds | Golden reference for all other tiers |
| `emulator` | `GoldenTileEmulator` — clean-room v6 package reader/executor (`compiler/emulator.py`; bytes-only API) | Python | seconds–minutes | v6 package/oracle checks, lowering bugs, feature gating |
| `mockplan` | v6 mechanical ExecutionPlan mock/host runtime (`test/harness/mock_plan_runtime.py`: LCP2/OpRecord/V6IoRecord, real 64B templates/relocs/tile-loop) | Python | seconds–minutes | Full v6 plan emission/execution contract checks, required/W4 proxies, relocation and mock stage replay |

- **`mockplan` scope caveat:** the `mockplan` tier is the v6 mechanical ExecutionPlan mock/host runtime. It is not a host C backend; it implements full CPU/layout opcode coverage including `CONV_TRANSPOSE2D`, `RESIZE_BILINEAR`, `GROUPNORM`, `WHERE_SELECT`, `PRELU`, and standalone `QUANTIZE_INPUT`/`DEQUANTIZE_OUTPUT`; truly unknown/unsupported opcodes fail loudly (`MockPlanUnsupportedError`) rather than silently skipping. Required model-matrix proxies (`resnet18`, `mobilenetv3_small`, `bert_base`, `vit_b16`, `yolov8n_w4`) and W4 proxies pass 3-tier 0-ULP in Phase 4 implementation logs, and the **full 41-row catalog 3-tier sweep passes 41/41 (failed_models=0, checked_bytes=37404, 0-ULP)** in `build/refactor/P4/WP5C/full/report.json`; independent verification PASSED (`V-STATIC-P4` zero remaining defects `build/refactor/verify/P4/static/report_r2.md`; `V-SIM-P4` PASS `build/refactor/verify/P4/sim/report_r2.md`/`report_r3.md`; ready for the Phase 4 commit, no commit hash claimed). Its stage/wave replay is deterministic mock replay, not a hardware overlap or pipelining claim (`mock_only=True`, `hardware_overlap_measured=False`).
- `--tiers all` is rejected; pass explicit canonical tiers. At least two tiers are required for 0-ULP comparison.
- Every requested tier is checked against the first requested tier using `assert_0ulp_byte_exact()`, which requires matching dtype, element count, and zero byte differences.
- Hardware-independent contract checks and directed RTL unit checks live in the canonical `unittest` suite (see [`test/README.md`](../test/README.md)); the reusable harness itself exposes only the three canonical host tiers above.

---

## 2. Common commands

```sh
source env.sh

# Canonical unit/regression suite (ABI, compiler, RTL, runtime, SoC, E2E matrix)
python3 -m unittest discover -s test -v

# Broad host 2-tier sweep (IR Reference == GoldenTileEmulator)
python3 test/verify_harness.py \
  --tiers ir,emulator \
  --scales all \
  --distributions all \
  --work-dir build/harness_sw

# Canonical 3-tier v6 minimal vertical slice (v6 package + mechanical mockplan runtime, 0-ULP)
python3 test/verify_harness.py \
  --tiers ir,emulator,mockplan \
  --models micro_gemm_odd_m1 \
  --distributions uniform,boundary \
  --work-dir build/harness_mockplan

# Required model-matrix proxies on all 3 canonical v6 tiers (0-ULP)
python3 test/verify_harness.py \
  --tiers ir,emulator,mockplan \
  --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
  --distributions uniform,boundary \
  --work-dir build/harness_v6_models

# Feature-compatibility matrix (v6 compile + feature coverage + minimality + gating + 0-ULP)
python3 test/model_matrix/run_matrix.py \
  --tiers ir,emulator,mockplan \
  --work-dir build/model_matrix \
  --out-json build/model_matrix/report.json
```

All outputs (models, packages, logs, JSON reports) go under `$LITENPU_BUILD_DIR` (default `build/`); the verifier never modifies `--hw-dir`.

---

## 3. What the model-matrix suite checks

For each model family in [`docs/feature_compatibility_matrix.md`](feature_compatibility_matrix.md), the suite verifies:

1. **Clean compilation** for the declared minimum `HWFeature` mask on `16×16×16` tiles, `SIMD_K=8`, `LANES_N=8`, 128-bit DMA.
2. **No feature-gated CPU fallback:** Every compute layer is `HW_ACCELERATED`; only `FLATTEN_RESHAPE`/`PAD` glue may run on the soft core. Layers needing a CPU `im2col` prepass on stride/group edge cases are tracked separately as `im2col_layers`.
3. **Minimal mask** (optional probe): Any strictly smaller preset mask fails to compile, still requires missing bits, pushes a compute layer onto CPU, or increases `im2col_layers` (`IM2COL_NEEDED`).
4. **Capability gating:** Loading the package on a smaller mask fails with `LITENPU_ERR_HW_CAPS_MISMATCH` in the emulator.
5. **Bit-exact output (0 ULP)** across the requested canonical tiers on deterministic inputs (`uniform`, `boundary`).

The matrix suite's canonical tiers are `ir`, `emulator`, and `mockplan` (default CLI tiers). Required representative proxies and W4 proxies pass all three tiers in Phase 4 implementation logs; the **full 41-row 3-tier sweep passes 41/41 (failed_models=0, checked_bytes=37404, 0-ULP)** in `build/refactor/P4/WP5C/full/report.json` (see §1 caveat). `mockplan` implements full CPU/layout opcode coverage; truly unknown/unsupported opcodes fail loudly; no silent skip is allowed. Independent verification PASSED (`V-STATIC-P4` zero remaining defects `build/refactor/verify/P4/static/report_r2.md`; `V-SIM-P4` PASS `build/refactor/verify/P4/sim/report_r2.md`/`report_r3.md`; ready for the Phase 4 commit, no commit hash claimed). `test/model_matrix` retains one documented opt-in `LITENPU_MATRIX_SIM=1` skip for its slow full-sweep unittest.

*(Matrix proxies are compact versions of each architecture to keep host-tier simulation fast; real checkpoint quantization accuracy is evaluated separately in `bench/`.)*

### Runtime cost

The matrix proxies are deliberately small. The runner caches compiled artifacts per row/feature configuration, so a full software-tier sweep runs on a normal host without an FPGA toolchain. Use `--models` to restrict a run while iterating or to run the all-green required/W4 proxy set.

RTL and physical-board verification are planned for later phases, including final board verification in Phase 8. The current host-tier results are not RTL timing or board evidence.

---

## 4. Adding a new model or operator

1. Add the architecture proxy and catalog entry in `test/model_matrix/` (see its README).
2. Run `python3 test/model_matrix/run_matrix.py --models <name> --tiers ir,emulator,mockplan` and adjust the graph until required features match and no compute layer falls back; `mockplan` covers full CPU/layout opcodes, while truly unknown/unsupported opcodes fail loudly rather than silently skipping.
3. Also validate the proxy through the direct harness if needed: `python3 test/verify_harness.py --tiers ir,emulator,mockplan --models <name>`.
4. Update `docs/feature_compatibility_matrix.md` (and `docs/performance_estimation.md` if canonical MACs/weights changed).
5. For a new operator, extend `compiler/onnx_frontend/`, implement the RTL/CPU path, and add a `ModelSpec` to the harness so it gets swept automatically.

---

## 5. RTL and board verification (later phases)

The current Phase 4 working tree provides host verification tiers plus the Phase 4 C mock CommandRing minimal proof (`test_plan_executor_serial.py`); production C runtime execution is deferred to Phase 5 (execution APIs return `-9 UNSUPPORTED_OP`). RTL and physical-board verification are added in later phases, with **final board verification planned for Phase 8**. Do not interpret passes from `ir`, `emulator`, or `mockplan` as RTL cycle/timing evidence or as a completed board sign-off.

For the production build/compile/bundle/preflight artifact workflow and board bring-up commands, see [`deployment_workflow.md`](deployment_workflow.md) and [`test/README.md`](../test/README.md).
