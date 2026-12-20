# AGENTS.md — `LiteNPU` Guide

`LiteNPU` (`litenpu`) is an open-source, single-maintainer-friendly FPGA neural network deployment library built on the **LiteX** framework. It compiles quantized **ONNX** models (**`INT8` & `UINT8` QDQ / QAT** plus **`W4A8` `INT4`/`UINT4` Per-Channel & Group-Quant / `MatMulNBits`**) into a dynamic schedule + packed weights bundle (`litenpu_pkg.bin`) executed by a **VexRiscv soft-core + Modular Migen/LiteX Hardware Tile Engine** (`HWFeature`: `CORE_BASE`, `POINTWISE`, `SPATIAL2D`, `TRANSFORMER`, `LOWBIT`; presets **`CNN`** default, `SEQ_TF`, `VIT`, `FULL`) without re-synthesizing FPGA bitstreams per model.

---

## 1. Environment & Toolchain Map

| Item | Path / Version | Notes |
|------|----------------|-------|
| Project root | `.` (package root) | Editable Python package `litenpu` mapped directly to `.` (`package_dir={"litenpu": "."}`) — **no redundant inner `litenpu/` directory** |
| Parent board repo | `..` (parent workspace directory) | Custom `boards.platforms` & `boards.targets` (`xc7k70t_hyvision_pcie_opt01`, `xc7a50t_i9plus_baseboard`) |
| Python environment | Standard Python on `PATH` (`3.10+`) | LiteX + ONNX + ONNXRuntime; use `common.get_tool_env()` in Python or `source env.sh` (loads optional `.env.local`) |
| ML / ONNX stack | `numpy 2.4.6`, `onnx 1.23.2`, `onnxruntime 1.32.0` | Pass `skip_symbolic_shape=True` to `quant_pre_process()`, and use `ORT_DISABLE_ALL` when evaluating QDQ reference models (avoids an `onnxruntime 1.32.0` x86 fused-QGemm bug on `ActivationSymmetric=True` + `per_channel=True`) |
| LiteX ecosystem | Upstream LiteX on `PATH` / Python site-packages | Installs of `migen`, `litex`, `litex-boards`, `litedram`, `litespi`, `litesdcard`, `litescope`, `litedsp`, `litepcie`, `liteeth` |
| Vivado | `vivado` on `PATH` / `LITEX_ENV_VIVADO` | Upstream LiteX standard `LITEX_ENV_VIVADO` or `vivado` on `PATH` (`litenpu_source_vivado` in `env.sh`); synthesis, implementation, and bitstream generation |
| RISC-V GCC | `riscv64-unknown-elf-gcc` (via `PATH`) | Compiles LiteX BIOS, bare-metal demo firmware, and the production PCIe boot ROM (`software/pcie_boot_rom/`) |
| Host GCC | `gcc` (via `PATH` / `CC`) | Compiles the C99 `driver/` runtime (plus opt-in test `mock://` backend) for fast native bit-exact verification |
| JTAG & Serial | `openFPGALoader` (via `PATH`), USB-UART (e.g. `<serial-device>` / `$UART_PORT`) | `openFPGALoader -c digilent_hs2` (default 6 MHz) for `--load`; external USB-UART (`--uart-name=serial`, 115200) or `jtag_uart` (`openocd_xc7_ft232.cfg`) |
| Primary FPGA board | HyVision `HVS PCIe-OPT01 REV.F` (`XC7K70T-FBG676-1`) | 240 DSP48E1, 135 BRAM36 (4.86 Mb), 256 MiB 32-bit DDR2 (`128-bit` NativePort @ 100 MHz = 1.41 GB/s measured), 8 MiB SPI Flash, JTAG + J7 UART. **No onboard SD card slot.** |
| Secondary FPGA board | ColorLight `i9+` + Baseboard v1.0 (`XC7A50T-FGG484-1`) | 120 DSP48E1, 75 BRAM36, 8 MiB SDRAM, 16 MiB SPI Flash, CH340 USB-C UART, **MicroSD (`sdcard`/`spisdcard`)**, Dual GbE |
| Third FPGA board | AliExpress RK-XCKU5P (`XCKU5P-FFVB676-2-I`) | 1824 DSP48E2, 480 BRAM36 + 64 URAM, 2 GiB 32-bit DDR4 (256-bit NativePort), 64 MiB SPI Flash (MX25U51245G), microSD, RGMII GbE, PCIe Gen3 x4, FT2232 JTAG (`openFPGALoader -c ft2232`), serial UART; platform from litex-boards `aliexpress_rk_xcku5p` |
| Missing optional tools | `verilator`, `yosys`, `pytest`, `torch` | Do **not** rely on them; use `python3 -m unittest` and `migen.sim.run_simulation` where applicable |
| Build / cache / test dir | `build/` (`$LITENPU_BUILD_DIR`, default `"build"`) | **Always** redirect `--output-dir`, `--work-dir`, and generated test/model artifacts under `build/` (via `common.get_build_dir()`) to keep the repo clean |

---

## 2. Project Objective & Core Design Principles (v2)

1. **Overlay Architecture ("Fixed Tile Engine + Dynamic Model Package")**:
   - Hardware implements a parameterizable, high-density **Output-Stationary GEMM/Conv Tile Engine** (`Unpack -> SIMD MAC Array -> INT32 Accumulator -> Requant/Activation Epilogue`) with burst DMA.
   - Changing model topology, layer sizes, or weights **only regenerates `litenpu_pkg.bin`**, never the FPGA bitstream.
2. **Control Flow in Soft-Core (C), Dataflow Math in Hardware (Migen/LiteX)**:
   - **Single Source of Truth (`HWFeature` in `common.py` & `load_hw_config_from_dir()`)**: Hardware capabilities are controlled via `--features <EXPR>` (default `CNN = POINTWISE | SPATIAL2D`, plus `CORE_BASE`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`), exported into `csr.csv` / `hw_manifest.json` (`LITENPU_FEATURE_MASK`), exposed in silicon via `feature_mask` CSR, and verified against the v6 package header/plan `required_features` and `hw_geometry` fingerprint (`LITENPU_ERR_HW_CAPS_MISMATCH` on incompatible bitstreams).
   - **VexRiscv C runtime** owns package loading, CRC32 & `HW_CAPS` verification, topological graph execution, tile address calculation, cache maintenance, and bit-exact CPU fallbacks whenever optional `HWFeature` blocks are synthesized out.
   - **FPGA Tile Engine (`core/`)** combines a shared compute pipeline (`SIMDPEArray` + `WeightUnpacker` `128 MAC/cycle` 2× `W4A8` + `TileAccumulator` + 8× 64-bit `RequantEpilogue` + `256B` `FUSED_LUT` + `Spatial2DUnit` + `TileTransposeUnit`) with isolated peer streaming sub-engines behind `DMAStreamMux` (`DMA2DOpEngine` for `Concat/Slice/Pad/ResizeNearest` and `NormReduceEngine` for `LayerNorm/RMSNorm/Row-Softmax`), paired with a parameterized synchronous Block RAM `OnChipArenaScratchpad` (`--onchip-arena-kb`, `0x80000000` DMA bit) and optional asynchronous high-frequency `cd_npu` (`--npu-clk-freq`, `_EngineCDCBridge` + `LiteDRAMNativePortCDC`).
3. **Decoupled Three-Stage Deployment Pipeline (`targets/` -> `deploy/` -> `bench/`)**:
   - **Board SoC Targets (`targets/`)**: Pure LiteX SoC definitions (`xc7k70t_litenpu.py`, `xc7k70t_litenpu_baremetal.py`, `xc7k70t_litenpu_pcie.py`, `xc7k70t_litenpu_riscv_linux.py`, `rk_xcku5p_litenpu_baremetal.py`, `rk_xcku5p_litenpu_pcie.py`, `rk_xcku5p_litenpu_riscv_linux.py`, `zynq_litenpu_axi.py`, etc.). Downstream code **never `import`s board target files**; the sole interface is the LiteX `--output-dir` (`csr.csv` carries `LITENPU_TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, `ONCHIP_ARENA_BYTES`, `NPU_CLK_FREQ`, `xadc` CSRs, `main_ram` base/size, and `build_info.json`).
   - **File 1 — Universal Hardware Artifact Builder (`deploy/build_hw.py`)**: Runs any board target script (or reuses `--soc-dir`) to generate FPGA bitstreams (`fpga.bit`, SPI `fpga.bin`), ROM `bios.bin`, optional production PCIe boot ROM (`pcie_boot_rom.bin`), `csr.csv`, and `hw_manifest.json`.
   - **File 2 — Deployment Bundle Generator (`deploy/bundle.py`)**: Combines bitstream + optional BIOS/production boot ROM + `csr.csv` + ONNX/`.pkg.bin` models (+ optional staged input payload) into a standalone, board-ready directory (`fpga.bit`, `fpga.bin`, `bios.bin`, `pcie_boot_rom.bin` when present, `csr.csv`, `payload.bin`, `models/*`, `bundle_manifest.json`) and prints copy-pasteable manual debug/UART helper commands (`python3 deploy/transport.py commands --dir <bundle>`).
   - **File 3 — Deployment Verification & Performance Runner (`bench/run_hw_test.py`)**: Validates a deployment bundle (`bundle_manifest.json` artifacts, hardware capability metadata, reconstructed `GoldenTileEmulator` outputs), optionally programs `fpga.bit` into volatile SRAM with `--load`, and records preflight/cycle/GOPS telemetry for canonical production URIs (`npu://`, `baremetal://`; test-only opt-in `mock://` requires `--allow-mock`).
   - **Phase 3B clean-build contract (committed at `3696a2a`)**: Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 3B cleanup and independent verification are complete (`V-STATIC-P3B` PASS zero remaining defects, `build/refactor/verify/P3B/static/report_r2.md`; `V-SIM-P3B` PASS, `build/refactor/verify/P3B/sim/report_r2.md` with prior full PASS `build/refactor/verify/P3B/sim/report.md`). Clean tree has no backward compatibility with pre-3B bitstreams or `.pkg.bin` packages (rebuild both). Only canonical URIs (`npu://`, `baremetal://`, test-only opt-in `mock://`) are accepted. Retained production `software/` assets are `software/include/litenpu_abi.h`, `software/include/litenpu_hal.h`, and `software/pcie_boot_rom/`; `litenpu.software` exposes only `get_include_dir()` / `get_boot_rom_dir()`.
   - **Phase 4 status (implementation complete and independently verified PASS; ready for the Phase 4 commit — no commit hash claimed)**: package ABI is now **v6-only** (single version, `LITENPU_PKG_ABI_VERSION=6`, no `PKG_ABI_VERSION_MIN`; v4/v5/unknown and removed `PackageHeader`/v5 trailer/prepack/layout64/`serialize_package` paths are cleanly rejected with `LITENPU_ERR_BAD_ABI`). Compiler emits full v6 plans (LCP2 `CONSTANTS` with 128B `LOP1` `OpRecord` + 64B `V6IoRecord`, canonical tensors/buffers/accesses, real 64B `HWTileDesc` templates with width32 relocs and width64 `OP_SET_BASE`, conflict-derived waits, `hw_geometry`/`source_op_index`/`NAMES`, single plan, `pipe_depth=0`), uses the explicit `compiler/passes/*` pipeline (`LoweringContext`/`PassDiagnostics`), diagnostics schema v1 + `--strict-hw`/`--json-diagnostics`/`--diagnostics-json`, and a clean-room v6 package-only numpy oracle (`compiler/emulator.py`). The C runtime has a zero-allocation v6 loader/binder (`driver/common/litenpu_plan_loader.c/.h`) for load/info/IO/capability/admission and clean-ABI rejects; production execution APIs deterministically return `-9 LITENPU_ERR_UNSUPPORTED_OP` pending Phase 5. The Phase 4 hard gate exercises real `HWTileDesc` templates through the C mock backend/default `CommandRing` (`test/test_plan_executor_serial.py`, minimal Phase 4 subset; full serial executor/context/scheduler is Phase 5). Independent verification PASSED: `V-STATIC-P4` zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile, no RTL/target changes all PASS) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin` unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix 3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix prod/mock/kernel/RV32/boot ROM syntax; no board tests/no large `migen.sim`). Full 41/41 3-tier sweep passes, required-5/W4 proxies pass, 63 root `test/test_*.py` files, one documented opt-in skip; implementation/verification evidence under `build/refactor/P4/` and `build/refactor/verify/P4/`; ready for the Phase 4 commit (no commit hash claimed).
4. **High-Bandwidth Memory Access Discipline**:
   - **Never** attach production tensor DMA solely to 32-bit Wishbone (`~40–80 MiB/s`). In DDR SoCs, allocate dedicated `LiteDRAMNativePort`s via `self.sdram.crossbar.get_port()` (`128-bit` on 32-bit DDR2 @ 100 MHz -> `~1.35 GiB/s` measured) with `fifo_depth >= 32` on `LiteDRAMDMAReader` and `fifo_buffered=False` on `LiteDRAMDMAWriter`.
   - **Native Port Base Offset**: CPU Wishbone sees `MAIN_RAM` at `0x40000000`, whereas `LiteDRAMNativePort` starts at byte offset `0x00000000` (`dram_offset = cpu_phys_addr - MAIN_RAM_BASE`). Wait for both command done AND write-FIFO drain (`~writer.fifo.source.valid`) before signaling tile `done`.
   - **Dual-Cache Coherency**: Native ports bypass both VexRiscv `D-Cache` and LiteX Wishbone `L2 Cache`. Software calls `flush_cpu_dcache()` + `flush_l2_cache()` **only at CPU<->HW graph/fallback boundaries**, never inside inner tile loops.
5. **Frozen C CPU Fallback Surface (P3.S2)**:
   - The four C CPU fallback/step modules (`driver/common/litenpu_cpu_fallback.c`, `litenpu_cpu_fallback_ops.c`, `litenpu_cpu_step.c`, `litenpu_cpu_step_helpers.c`) are frozen. Do not add new `litenpu_cpu_fallback*.c`/`litenpu_cpu_step*.c` files under `driver/`, do not add/remove/duplicate `LITENPU_OP_*` cases/branches/tokens in `cf_exec_op_with_layout` (30 cases), `cs_build_desc_impl` (27 cases / 30 op tokens / 52 token occurrences), or `cs_validate_operands` (28 cases / 34 token occurrences), and do not add top-level functions/static handlers or unregistered exports outside the explicit whitelists in `tools/check_layers.py` (`CPU_FALLBACK_FROZEN_*`). The complete frozen lists are in [`docs/operator_support.md`](docs/operator_support.md) §6.
   - Static guards `cpu_fallback_op_case_set`, `cpu_fallback_op_branch_set`, `cpu_fallback_file_set`, `cpu_fallback_symbol_set` (grouped as `CPU_FALLBACK_FREEZE_RULES`; no baseline exceptions) run in `python3 tools/check_layers.py`; synthetic positive/negative probes live in `test/test_p3a_boundary_rules.py`.
   - **Ownership guards (P5.S2–P5.S4 / P6.S1 / P6.S2 / P6.S3 / P6.S4)**: `tools/check_layers.py` exports `OWNERSHIP_MANIFEST` (owner groups, private structs/fields, pointer edges, header matrix, shared-header allowlist, P5.S3 session-shell allowlist/struct whitelist, P5.S4 single error/diag owner contract, P6.S1 runner split owner/header matrix, P6.S2 runtime caller-allocated contract, P6.S3 runtime probe guard, P6.S4 representative call-chain/tier map and forwarding-wrapper allowlist) plus `OWNERSHIP_RULES` (`ownership_private_field_access`, `ownership_include_direction`, `session_shell_ownership`, `single_error_diag_owner_failures`, `runtime_probe_direct_field_access`; never baselined). P5.S4 `single_error_diag_owner_failures` scans `driver/common/**/*.c` + `driver/include/internal/**/*.h` (comments/strings/generated/tests excluded): the unique public `char last_error[` storage member must be `struct litenpu_exec_error_state` in `driver/include/internal/litenpu_exec_error_internal.h` (same per-core owner struct also holds internal `ctx_last_error[]` + `err_spin`; global/static/by-value state objects, non-core pointer fields, and context/session/runner/delegate copies fail); context/session/runner/delegate/core must not store public `litenpu_load_diag_t` state fields/copies (only function args, caller out pointers, local temporaries); internal `lp_load_diag_t` state is allowed only as `litenpu_rt_model.load_diag` / `litenpu_rt_workspace.diag` runtime-owner fields in `litenpu_runtime.h` with const read-only getters; `litenpu_exec_error.c` holds the single non-static pure public converter (`litenpu_exec_error_load_diag_convert`) using `lp_load_diag_t*` sources; duplicate helpers, static/dead helpers, typedef/macro aliases, multiline macros, and comments/strings handling are covered by synthetic negatives. `test/test_ownership_rules.py` holds synthetic positive/negative field/alias/cast/chain, header/include-matrix, manifest-completeness (including session/context handle structs), session-shell field/macro/loop/direct-call/allowlist/context-storage/LOC, single-error storage/field/runtime/helper/alias/macro, and metrics CLI tests. `python3 tools/ownership_metrics.py --stage <id>` (P5.S2+) emits deterministic stage-gated JSON (`ownership_include_direction`/`cross_layer_private_field_accesses` active at P5.S2; `session_shell_violations=0` active at P5.S3; `single_error_diag_owner_failures=0`, `last_error_storage_declarations==1`, `call_chain_max_hops<=3` with recorded `call_chain_hop_baseline=3`, `direct_bypass_calls=0`, representative chains complete active at P5.S4/P5; unmigrated old accesses are informational `pending_legacy`, not a waiver; P5.S2/P5.S3 activation unchanged; `--stage P5.S1`/unknown rc=2; future unimplemented metrics fail closed; threshold failure writes JSON and returns rc=1). P5.S3 `session_shell_ownership` allows only `driver/common/litenpu_session.c` and `driver/include/internal/litenpu_session.h` (other `litenpu_session*` production `.c`/`.h` and the deleted `litenpu_session_internal.h` are forbidden), limits `struct litenpu_session`/`struct litenpu_context` fields to `{core, owns_heap_struct, static_slot}`, bans function-like/member/call macros and shell `.c` business loops/state caches/error buffers/static storage/direct runner/scheduler/backend calls, keeps context bound IO/batch storage in `exec_io`/`exec_async` only, and checks `litenpu_session.c` <=150 lines. Fixed core header matrix: five owner `.c` files (`litenpu_exec_core.c`, `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`, `litenpu_exec_error.c`), `litenpu_exec_core.h` (opaque handle/API), `litenpu_exec_core_internal.h` (declaration-only, only the five core owners), `litenpu_exec_core_private.h` (`litenpu_exec_core.c` only), `litenpu_exec_{io,shape_cache,async,error}_internal.h` (respective owner `.c`), `litenpu_model_internal.h` (`litenpu_model.c`); runtime caller-allocated `litenpu_rt_*_t` full types stay in `litenpu_runtime.h` under manifest field ownership. **P6.S1 runner split**: the single `runner` owner group contains `litenpu_runner.c` (lifecycle/init/destroy, host/device helpers, introspection), `litenpu_runner_io.c` (IO/prepack/cache/direct-IO/pinning/copies plus hot IO stats/workspace-sync helpers), `litenpu_runner_templates.c` (templates/reloc/baking), `litenpu_runner_kg.c` (kernel graph cache/CRC/bindings), `litenpu_runner_async.c` (synchronous/async/batch execution orchestration, scratch layout/async slots/batch, hot execution helpers/flag validation), and `litenpu_runner_rows.c`; `litenpu_runner_internal.h` is declaration-only (allowed for runner modules plus existing core callers `litenpu_exec_{core,io,async}.c`), `litenpu_runner_private.h` is declaration-only type layout (runner-owner-only; no function bodies/static inline/mutable globals; only explicit `allowed_headers` private header-to-header edge is `litenpu_runner_private.h -> litenpu_runner_internal.h`), and all new runner `.c`/`.h` plus prefix `litenpu_runner_` are in kernel forbidden sets. `--stage P6.S1` activates runner split include-direction/restricted-header edges (runner private fields stay `pending_legacy` until `--stage P6.S2`); `test/test_ownership_rules.py` adds synthetic P6.S1 include/header/field-deferral negatives and kernel prefix tests. No new public exports (nm unchanged 56); `litenpu_runner.c` is no longer monolithic. **P6.S2 runtime caller-allocated ownership**: `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` stay complete caller-allocated types in the shared internal `driver/include/internal/litenpu_runtime.h` (stack/static allocation, `litenpu_rt_workspace_cfg_t::sync_state` pointer API, zero heap/static pool/RV32 unchanged; no opaque creation API); the manifest `runtime_caller_allocated` contract (`owner_group=runtime`, complete-type structs, 88 required accessor/mutator declarations/definitions, accessor-backed `readonly_fields` vs owner-private mutable fields) is enforced by `ownership_runtime_caller_allocated_contract_failures`/`ownership_manifest_completeness_failures` and `test_ownership_rules.py`. `litenpu_runtime.c`/`litenpu_runtime_diag.c` form the `runtime` owner group; production non-owners (core/runner/executor/scheduler/backends/entry context/liveness/model_api) must use narrow getters/mutators (`litenpu_rt_model_get_*`/`set_plan_cache`, `litenpu_rt_workspace_get_*`, `litenpu_rt_sync_state_*` read views and cache/range/bind mutators) instead of direct field access (direct/value/deref/cast/alias/chained/accessor-return field accesses are scanned by module-level type binding; `litenpu_runtime.h` remains shared-include allowed). `--stage P6.S2` keeps P5/P6.S1 active metrics/thresholds unchanged while activating the `runtime`/`runner`/`executor`/`liveness`/`layout`/`plan_cache`/`bo`/`backend`/`cmd_builder`/`cpu_fallback`/`diag_*` owner-group field thresholds (`cross_layer_private_field_accesses=0`, `ownership_include_direction=0`) and reporting informational `metrics.runtime_caller_allocated_contract_failures`. **P6.S3 runtime probe migration**: all §4.1 runtime/workspace/model/sync test/profiling probes are migrated to the narrow accessors/mutators (full-type stack/static allocation and the `litenpu_rt_workspace_cfg_t::sync_state` pointer API still compile; no test field-exposing headers/macros). The new `runtime_probe_direct_field_access` rule scans embedded C harness strings in `test/test_*.py`/`test/profiling/**/*.py` (excluding the guard's own synthetic-fixture suite `test/test_ownership_rules.py`) with the same declaration/parameter/cast/alias/chain/accessor-return type binder plus `*.sync_state->field` deref detection; comments/strings and non-target files are ignored. `--stage P6.S3` activates `runtime_probe_direct_field_accesses=0` alongside all P5/P6.S2 thresholds (`cross_layer_private_field_accesses=0`, `ownership_include_direction=0`, `runtime_caller_allocated_contract_failures=0` informational, runtime/workspace `pending_legacy=[]`), and P6.S3/P6.S4/P6/P7/P8/P10 retain it; P6.S2 active metric keys/thresholds remain unchanged. **P6.S4 call-chain and graph-handle convergence**: representative public `litenpu_context_*`/`litenpu_session_*` entries resolve through Tier1 execution core (`litenpu_exec_*.c`) into Tier2 runner/executor/scheduler/runtime helpers and a Tier3 `backend_ops`/backend leaf with `max_public_to_leaf_hops<=3` (recorded baseline 3), `direct_bypass_calls=0`, all 12 representative `call_chains[].complete=true`, and representative `unresolved_calls=[]`; any unresolved non-ops/external symbol on the selected representative chain records `unresolved_calls` and fails `call_chain_incomplete:<entry>`, while non-representative auxiliary unknown symbols remain informational only. `tools/check_layers.py` resolves header-defined helpers (static inline and shared implementation headers), detects calls inside conditions/parenthesized expressions, skips indirect function-pointer calls, and exposes `ownership_forwarding_only_wrapper_findings()` with `OWNERSHIP_MANIFEST["call_chain_forwarding_wrapper_allowlist"]` (existing same-tier adapter wrappers only; no new forwarding-only wrapper on representative chains). Kernel graph-handle ownership is unified in the runner (`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`; prepared-graph/handle fields are never directly dereferenced by core/entry), and `--stage P6.S4`/`--stage P6` enforce the active 9-key P6 metric set (including `call_chains`, `max_public_to_leaf_hops`, `direct_bypass_calls`, and `unresolved_calls`); future P7/P8 unimplemented metrics remain fail-closed. P6.S2 also consolidates runner scratch offsets/capacities in the single layout helper (`litenpu_runner_scratch_layout_calc()` with compile-time worst-case/static-scratch budget assertions), moves kernel batch group-submission state out of the `kg_cache` tail into an explicit dedicated `batch_state` substructure with independent lifecycle, and makes static-profile capacity behavior explicit/tested (no silent capacity reduction).
   - **Future operator intake**: implement parsing in `compiler/onnx_frontend/` and decompose/lower in `compiler/passes/*` into existing HW primitives/step kinds or existing frozen CPU ops; never extend the C CPU fallback surface as a drive-by. **Exceptions** require a separate ADR under `doc/adr/` plus explicit user approval, followed by an intentional update to the frozen whitelists in `tools/check_layers.py`, `docs/operator_support.md`, and guard tests (never a baseline exception).

---

## 3. Clean LiteX-Style Repository Layout (Flat Root Package)

```text
LiteNPU/                                    # Package root (`import litenpu`)
├── AGENTS.md                               # Agent & developer reference (this file)
├── README.md                               # Project overview & quickstart commands
├── LICENSE                                 # BSD-2-Clause
├── env.sh                                  # Default environment variables & `litenpu_source_vivado` helper
├── pyproject.toml                          # Setuptools build config
├── setup.py                                # Flat package mapping (`package_dir={"litenpu": "."}`)
├── __init__.py                             # Top-level exports (`litenpu`)
├── common.py                               # Shared DType/OpType/ActType enums, HWTileDesc/epilogue/IO metadata, fixed-point math
├── compiler/                               # [U1-U3] `litenpu.compiler`: ONNX QDQ -> IR -> passes -> v6 plan/package -> emulator
│   ├── __init__.py
│   ├── ir.py
│   ├── frontend_onnx.py                    # ONNX QDQ/QLinear/W4A8 orchestrator facade
│   ├── onnx_frontend/                      # Modular operator-family ONNX parsers, context & IR evaluator
│   ├── lowering_context.py                 # `LoweringContext`/`PassDiagnostics` explicit pass-pipeline context
│   ├── passes/                             # 11 explicit pass modules (entry_binding, layout_normalize, pad_elimination, concat_slice, transpose, weight_plan, arena_plan, fallback_diagnostics, program_emit, pipeline, __init__)
│   ├── lowering.py                         # Tile blocking, weight packing & `LayerDesc` lowering
│   ├── lowering_passes.py                  # Facade over explicit passes, HW predicates, metadata constraints & arena planning
│   ├── layout_normalize.py                 # Full v6 canonical layout normalization + LCP2/OpRecord/IO builders
│   ├── plan_ir.py                          # NormalizedPlanIR / normalized layout IR
│   ├── plan_emitter.py                     # Real 64B HWTileDesc templates, width32/64 relocs, waits/accesses emitter
│   ├── plan_builder.py                     # v6 plan/package builder (LCP2 CONSTANTS, single ExecutionPlan)
│   ├── plan_payload.py                     # LCP2/OpRecord/V6IoRecord/HWTileDesc wire payloads
│   ├── plan_schema.py                      # Frozen v6 schema/parser/validator + reloc apply
│   ├── geometry.py / capabilities.py       # Single-source geometry/capability rules
│   ├── diagnostics.py / compiler_diagnostics.py  # Schema v1 diagnostics, padded-op stats, constraints, `--strict-hw`
│   ├── packer.py                           # v6-only compiler API, metadata, C header
│   ├── emulator.py                         # Clean-room v6 package-only numpy oracle
│   ├── emulator_math.py                    # Private clean-room oracle math helpers (independence-guarded)
│   └── cli.py                              # Standalone compiler script (`python3 compiler/cli.py`)
├── core/                                   # [U4] `litenpu.core`: Modular Migen/LiteX compute datapath & sub-engines
│   ├── __init__.py
│   ├── pe.py
│   ├── accum.py
│   ├── epilogue.py
│   ├── buffers.py                          # `EpilogueParamBuffer`, `LutTableBuffer`, Ping-Pong & `OutputWordPacker`
│   ├── zp_comp.py                          # `ZeroPointCompensator` (`row_sum_x` & `col_sum_b` ZP correction)
│   ├── subengine.py                        # Shared 2D DMA command helpers & registered `DMAStreamMux`
│   ├── pointwise.py                        # `PointwiseEngine` (`ELEMWISE_ADD/MUL` & standalone `LUT_ACT`)
│   ├── dma_ops.py                          # `DMA2DOpEngine` (`Concat/Slice/Pad/ResizeNearest`)
│   ├── spatial2d.py                        # `Spatial2DUnit` (on-the-fly `im2col`/dilated, `DWConv`, `Pool`)
│   ├── transpose.py                        # `TileTransposeUnit` (dynamic `BMM_DYN` & `TRANSPOSE_2D`)
│   ├── norm_reduce.py                      # `NormReduceEngine` (`LayerNorm`, `RMSNorm`, `Row-Softmax`)
│   ├── unpack.py                           # `WeightUnpacker` (`W4A8` 2x-K `128 MAC/cycle` + `GROUP_QUANT`)
│   ├── cmd_ring.py                         # `CommandRing` 64B burst descriptor ring & 2-cyc auto-dispatch
│   └── engine.py                           # Top-level `TileEngine` matrix FSM & CSRs
├── frontend/                               # [U5] `litenpu.frontend`: 2D strided `TensorDMA`
│   ├── __init__.py
│   └── dma.py
├── software/                               # [U6] `litenpu.software`: retained production headers & PCIe boot ROM (`get_include_dir()` / `get_boot_rom_dir()`)
│   ├── __init__.py
│   ├── include/                            # Retained production ABI/HAL headers (`litenpu_abi.h`, `litenpu_hal.h`)
│   └── pcie_boot_rom/                      # Freestanding RV32 PCIe DDR2 calibration & CommandRing v2 self-test ROM (production)
├── driver/                                 # `litenpu.driver`: Unified C driver & hardware backends
├── demo/                                   # `litenpu.demo`: Multi-platform demos & `litenpu_demo_suite`
├── soc/                                    # [U7] `litenpu.soc`: `LiteNPUCore` & `add_litenpu(soc)`
│   ├── __init__.py
│   └── integration.py
├── targets/                                # [U7] Decoupled board-specific LiteX SoC targets (coupled ONLY via `--output-dir`)
│   ├── __init__.py
│   ├── xc7k70t_litenpu.py                  # HyVision XC7K70T DDR2 NativePort SoC target
│   ├── xc7k70t_litenpu_baremetal.py        # HyVision XC7K70T bare-metal CommandRing SoC target
│   ├── xc7k70t_litenpu_pcie.py             # HyVision XC7K70T PCIe DMA/MMIO bridge target
│   ├── xc7k70t_litenpu_riscv_linux.py      # HyVision XC7K70T Linux-capable RISC-V SoC target
│   ├── rk_xcku5p_litenpu_baremetal.py      # AliExpress RK-XCKU5P bare-metal CommandRing SoC target (DDR4)
│   ├── rk_xcku5p_litenpu_pcie.py           # AliExpress RK-XCKU5P PCIe Gen3/Gen2 x4 DMA/MMIO bridge target
│   ├── rk_xcku5p_litenpu_riscv_linux.py    # AliExpress RK-XCKU5P Linux-capable RISC-V SoC target
│   └── zynq_litenpu_axi.py                 # Zynq PS/PL AXI integration target
├── deploy/                                 # [U7] Core FPGA build, deployment bundler & host transport scripts
│   ├── __init__.py
│   ├── build_hw.py                         # [File 1] `python3 deploy/build_hw.py`: bitstream + BIOS + optional boot ROM + hw_manifest.json builder
│   ├── bundle.py                           # [File 2] `python3 deploy/bundle.py`: production deployment bundle builder
│   └── transport.py                        # `python3 deploy/transport.py`: SFL/JTAG/UART debug transport & manual bring-up helpers
├── bench/                                  # [U7] Modular benchmark, profiler & Level 1–3 model suite (`bench/README.md`)
│   ├── __init__.py
│   ├── README.md                           # `bench/` subpackage guide, Level 1–3 model zoo & CLI commands
│   ├── run_hw_test.py                      # [File 3] `python3 bench/run_hw_test.py`: validate bundle manifest/artifacts/golden records/caps, optional SRAM `--load` preflight & GOPS
│   ├── analyze_bottlenecks.py              # Offline Level 1–3 emulator model benchmark & analytical roofline/bottleneck analysis
│   ├── workloads.py                        # Synthetic microbenchmark workload generators
│   ├── fixtures/
│   │   └── mnist/                          # [U0] Self-contained MNIST training -> FP32 & INT8 QDQ ONNX + golden vectors
│   ├── profiler/                           # Generic cycle-share decomposition, analytical Roofline & XADC helpers
│   ├── bottlenecks/                        # Preset microbenchmark exports & static workload profile helpers
│   ├── models/                             # Cached Level 1–3 real trained models & datasets (`build/bench_cache`)
│   └── runners/                            # Unified `emulator` runner (`python3 bench/runners/cli.py`)
├── doc/                                    # Architecture & operator extensibility documentation
│   ├── 20261206_operator-extensibility-impl.md
│   └── 20261206_operator-extensibility-final-report.md
└── test/                                   # Canonical unit tests & reusable 0-ULP verification harness (`test/README.md`)
    ├── README.md                           # `test/` vs `bench/` boundary, file map, tiered commands & Stage B cookbook
    ├── verify_harness.py                   # Parameterized multi-tier CLI (`python3 test/verify_harness.py`)
    ├── harness/                            # Reusable canonical `ir`/`emulator`/`mockplan` v6 0-ULP harness
    ├── golden/                             # Frozen v6 numpy-oracle golden corpus + explicit `--refreeze` workflow
    ├── model_matrix/                       # Feature-compatibility matrix (v6 3-tier verifier/runner/tests)
    ├── profiling/                          # Static structural/catalog/adapter/bare-metal profiling helpers
    ├── c_fixtures/                         # C11 ABI layout checks, mock LiteX headers, Phase 3A/4 v6 loader & mock-CommandRing probes
    └── test_*.py                           # 116 canonical unittest suites (v6 ABI/compiler/oracle/loader/harness, Phase 4 suites, ownership rules, RTL/DMA/Runtime/SoC/E2E)
```

---

## 4. Coding Style & Guardrails

1. **LiteX Style** (upstream `litex/doc/{coding_style.md,architectural_style.md}`):
   - BSD-2-Clause header, `# Section ---` banners, `# # #` separator inside `LiteXModule.__init__`, named `CSRField` descriptions, explicit bit-widths on sums/shifts/products, and zero combinational `sink.ready <- sink.valid` loops.
2. **Board Target Decoupling**:
   - Never `import` anything from `targets/` inside `compiler/`, `core/`, `frontend/`, `soc/`, `software/`, `driver/`, `demo/`, `deploy/`, `bench/`, or `test/`. Always pass the LiteX build `--output-dir` (`csr.csv` / `hw_manifest.json`) between stages.
3. **Test Runner & Reusable Verification Harness** (see [`test/README.md`](./test/README.md) for full details & Stage B usage):
   ```sh
   source env.sh
   # Canonical offline unit + RTL regression suite (never scans untracked `test/stage/`)
   python3 -m unittest discover -s test -v

   # Canonical host 0-ULP harness tiers (`ir`, `emulator`, `mockplan`; mockplan covers full v6 plans)
   python3 test/verify_harness.py --tiers ir,emulator,mockplan --models micro_gemm_odd_m1 \
     --features FULL --work-dir build/harness_run
   ```
   **Test economy & test-agent discipline (user directive, all future phases)**:
   - Never rerun the same test across agents/steps if the files/targets it covers have not changed since the last green run; cite the prior log and covered-file hash/diff scope instead.
   - Implementation/migration agents run only the minimal affected tests for the files they changed (once), with logs under `build/`; do not dispatch redundant standalone test-only agents per work package. Keep test-file migration inside bounded implementation WPs where possible.
   - Full/matrix verification runs only once at phase end via independent `V-STATIC-Pn`/`V-SIM-Pn`. `V-SIM` must start from a test-target → last-green-log + covered-files/hash evidence registry: reuse prior green evidence for unchanged covered files (label reused-with-hash), and fresh-run only tests affected by files changed since their last green run plus mandatory phase hard gates not yet fresh on the final tree.
   - After a defect fix, do delta re-verification only on affected tests/gates; only widen scope when changed modules touch previously uncovered paths. Reports must separate fresh vs reused-with-hash vs skipped (with reason); missing tools/boards must never be reported as fresh PASS.
   - No slow large-graph multi-sample `migen.sim`; no board-level tests before Phase 8 `V-HW-FINAL`.
4. **Workspace Hygiene**: Never commit generated `.onnx`, `.bin`, `build/`, or Vivado logs; write all test, cache, and build artifacts under relative `build/` (gitignored, via `LITENPU_BUILD_DIR` / `common.get_build_dir()`).
5. **Hardware Safety**: Never modify external LiteX ecosystem repos or parent `boards/`; never write SPI flash (`--flash`) unless explicitly requested — always use volatile SRAM `--load`.
6. **No Hardcoded Absolute Paths**: Never hardcode absolute home/workspace, temporary, or system-binary paths in Python, shell scripts, tests, or docs; define environment defaults in `env.sh` (sourced in shell or loaded via `common.py` helpers / `shutil.which` / `sys.executable`), and use relative `build/` (or `$LITENPU_BUILD_DIR`) for all work, cache, and test directories.
