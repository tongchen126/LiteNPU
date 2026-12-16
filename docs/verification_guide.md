# Verification Guide

LiteNPU targets **bit-exact equivalence** across the verification stack: for any supported operator and feature set, the Graph IR reference (`ir`), `GoldenTileEmulator` (`emulator`), and the Phase 3A mechanical plan runtime (`mockplan`) should produce byte-identical quantized outputs (0 ULP, not a float tolerance). Later phases add runtime, RTL, and board verification; **final board verification is planned for Phase 8** and is not claimed by this document.

> **Phase 3B clean-build status:** Phase 3A contracts are committed at `1cbdef5`; Phase 3B cleanup is in progress until independent verification. The reusable harness registers exactly three canonical tiers: **`ir`**, **`emulator`**, and **`mockplan`**. Former hardware/software harness tiers were removed. Clean-build bitstreams and `.pkg.bin` packages have no compatibility with pre-3B artifacts.

This guide covers the canonical verification tiers, when to use each, and how the [model-matrix suite](../test/model_matrix/README.md) fits in.

---

## 1. Verification tiers

| Tier | What runs | Requires | Cost | Best for |
|---|---|---|---|---|
| `ir` | Pure-Python Graph IR evaluator (`evaluate_graph_ir`) | Python + ONNX | seconds | Golden reference for all other tiers |
| `emulator` | `GoldenTileEmulator` — package loader + tile/CPU semantics | Python | seconds–minutes | Lowering bugs, feature gating |
| `mockplan` | Phase 3A mechanical v6 ExecutionPlan mock/host runtime (`test/harness/mock_plan_runtime.py`) | Python | seconds–minutes | Phase 3A R1 GEMM plan schema, relocation, and tile-loop replay validation |

- **`mockplan` scope caveat:** the `mockplan` tier is the Phase 3A mechanical v6 ExecutionPlan mock/host runtime. It is not a host C backend, and its current scope is **Phase 3A R1 GEMM plans**. Requesting `mockplan` for an unsupported non-GEMM model raises a clear error rather than silently skipping. Its stage/wave replay is deterministic mock replay, not a hardware overlap or pipelining claim.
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

# Canonical 3-tier Phase 3A R1 minimal vertical slice (v6 plan + mechanical mockplan runtime, 0-ULP)
python3 test/verify_harness.py \
  --tiers ir,emulator,mockplan \
  --models micro_gemm_odd_m1 \
  --distributions uniform,boundary \
  --work-dir build/harness_mockplan

# Feature-compatibility matrix (compile + feature coverage + minimality + gating + bit-exact)
python3 test/model_matrix/run_matrix.py \
  --tiers ir,emulator \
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
5. **Bit-exact output (0 ULP)** across `ir` and `emulator` on deterministic inputs (`uniform`, `boundary`).

The matrix suite's current tiers are `ir` and `emulator`. The harness `mockplan` tier is limited to Phase 3A R1 GEMM plans and is not part of the full model-matrix sweep.

*(Matrix proxies are compact versions of each architecture to keep host-tier simulation fast; real checkpoint quantization accuracy is evaluated separately in `bench/`.)*

### Runtime cost

The matrix proxies are deliberately small. The runner caches compiled artifacts per row/feature configuration, so a full two-tier (`ir`, `emulator`) sweep runs on a normal host without an FPGA toolchain. Use `--models` to restrict a run while iterating.

RTL and physical-board verification are planned for later phases, including final board verification in Phase 8. The current host-tier results are not RTL timing or board evidence.

---

## 4. Adding a new model or operator

1. Add the architecture proxy and catalog entry in `test/model_matrix/` (see its README).
2. Run `python3 test/model_matrix/run_matrix.py --models <name> --tiers ir,emulator` and adjust the graph until required features match and no compute layer falls back.
3. If the proxy is GEMM-only and intended for Phase 3A R1 plan replay, also validate it with `python3 test/verify_harness.py --tiers ir,emulator,mockplan --models <name>`.
4. Update `docs/feature_compatibility_matrix.md` (and `docs/performance_estimation.md` if canonical MACs/weights changed).
5. For a new operator, extend `compiler/onnx_frontend/`, implement the RTL/CPU path, and add a `ModelSpec` to the harness so it gets swept automatically.

---

## 5. RTL and board verification (later phases)

The Phase 3B clean-build tree provides host verification tiers only. Runtime, RTL, and physical-board verification are added in later phases, with **final board verification planned for Phase 8**. Do not interpret passes from `ir`, `emulator`, or `mockplan` as RTL cycle/timing evidence or as a completed board sign-off.

For the production build/compile/bundle/preflight artifact workflow and board bring-up commands, see [`deployment_workflow.md`](deployment_workflow.md) and [`test/README.md`](../test/README.md).
