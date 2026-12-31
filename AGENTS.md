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

## 2. Project Objective, Contracts & Current Status

1. **Overlay Architecture ("Fixed Tile Engine + Dynamic Model Package")**:
   - Hardware implements a parameterizable, high-density **Output-Stationary GEMM/Conv Tile Engine** (`Unpack -> SIMD MAC Array -> INT32 Accumulator -> Requant/Activation Epilogue`) with burst DMA.
   - Changing model topology, layer sizes, or weights **only regenerates `litenpu_pkg.bin`**, never the FPGA bitstream.
2. **Control Flow in Soft-Core (C), Dataflow Math in Hardware (Migen/LiteX)**:
   - **Single Source of Truth (`HWFeature` in `common.py` & `load_hw_config_from_dir()`)**: Hardware capabilities are controlled via `--features <EXPR>` (default `CNN = POINTWISE | SPATIAL2D`, plus `CORE_BASE`, `SEQ_TF`, `VIT`, `CNN+LOWBIT`, `FULL`), exported into `csr.csv` / `hw_manifest.json` (`LITENPU_FEATURE_MASK`), exposed in silicon via `feature_mask` CSR, and verified against the v6 package header/plan `required_features` and `hw_geometry` fingerprint (`LITENPU_ERR_HW_CAPS_MISMATCH` on incompatible bitstreams). New `hw_manifest.json` / `bundle_manifest.json` `hw_config` blocks are emitted by `serialize_hw_config_manifest()` from the unique 23-field `HW_CONFIG_MANIFEST_KEYS` mapping (exact `HardwareConfig` dataclass fields in order; canonical `features` expression + `supported_dtypes` dtype-name list); `load_hw_config_from_dir()` uses the same mapping and preserves legacy manifest aliases (`feature_mask`/`dtype_mask`/`onchip_arena_kb`/`vram_bytes_lo/hi`/`dma_phys_offset_lo/hi`), CSR fallbacks, missing-field defaults and unknown-key tolerance while malformed values raise.
   - **VexRiscv C runtime** owns package loading, CRC32 & `HW_CAPS` verification, topological graph execution, tile address calculation, cache maintenance, and bit-exact CPU fallbacks whenever optional `HWFeature` blocks are synthesized out.
   - **FPGA Tile Engine (`core/`)** combines a shared compute pipeline (`SIMDPEArray` + `WeightUnpacker` `128 MAC/cycle` 2x `W4A8` + `TileAccumulator` + 8x 64-bit `RequantEpilogue` + `256B` `FUSED_LUT` + `Spatial2DUnit` + `TileTransposeUnit`) with isolated peer streaming sub-engines behind `DMAStreamMux` (`DMA2DOpEngine` for `Concat/Slice/Pad/ResizeNearest` and `NormReduceEngine` for `LayerNorm/RMSNorm/Row-Softmax`), paired with a parameterized synchronous Block RAM `OnChipArenaScratchpad` (`--onchip-arena-kb`, `0x80000000` DMA bit) and optional asynchronous high-frequency `cd_npu` (`--npu-clk-freq`, `_EngineCDCBridge` + `LiteDRAMNativePortCDC`).
3. **Decoupled Three-Stage Deployment Pipeline (`targets/` -> `deploy/` -> `bench/`)**:
   - **Board SoC Targets (`targets/`)**: Pure LiteX SoC definitions (`xc7k70t_litenpu.py`, `xc7k70t_litenpu_baremetal.py`, `xc7k70t_litenpu_pcie.py`, `xc7k70t_litenpu_riscv_linux.py`, `rk_xcku5p_litenpu_baremetal.py`, `rk_xcku5p_litenpu_pcie.py`, `rk_xcku5p_litenpu_riscv_linux.py`, `zynq_litenpu_axi.py`, etc.). Downstream code **never `import`s board target files**; the sole interface is the LiteX `--output-dir` (`csr.csv` carries `LITENPU_TILE_M/N/K`, `SIMD_K`, `LANES_N`, `DMA_BUS_WIDTH`, `ONCHIP_ARENA_BYTES`, `NPU_CLK_FREQ`, `xadc` CSRs, `main_ram` base/size, and `build_info.json`).
   - **File 1 — Universal Hardware Artifact Builder (`deploy/build_hw.py`)**: Runs any board target script (or reuses `--soc-dir`) to generate FPGA bitstreams (`fpga.bit`, SPI `fpga.bin`), ROM `bios.bin`, optional production PCIe boot ROM (`pcie_boot_rom.bin`), `csr.csv`, and `hw_manifest.json`.
   - **File 2 — Deployment Bundle Generator (`deploy/bundle.py`)**: Combines bitstream + optional BIOS/production boot ROM + `csr.csv` + ONNX/`.pkg.bin` models (+ optional staged input payload) into a standalone, board-ready directory (`fpga.bit`, `fpga.bin`, `bios.bin`, `pcie_boot_rom.bin` when present, `csr.csv`, `payload.bin`, `models/*`, `bundle_manifest.json`) and prints copy-pasteable manual debug/UART helper commands (`python3 deploy/transport.py commands --dir <bundle>`).
   - **File 3 — Deployment Verification & Performance Runner (`bench/run_hw_test.py`)**: Validates a deployment bundle (`bundle_manifest.json` artifacts, hardware capability metadata, reconstructed `GoldenTileEmulator` outputs), optionally programs `fpga.bit` into volatile SRAM with `--load`, and records preflight/cycle/GOPS telemetry for canonical production URIs (`npu://`, `baremetal://`; test-only opt-in `mock://` requires `--allow-mock`).
   - **Shared MNIST Fixture/CLI (`bench/fixtures/mnist/`)**: Canonical implementations live in `train_export.py` (28x28 trainer, INT8 QDQ exporter, golden vectors) and `dataset.py` (stroke-rendered MNIST/IDX loader), runnable via `python3 -m litenpu.bench.fixtures.mnist.train_export` or the direct script. No root-level `litenpu.mnist_demo`/`litenpu.mnist_dataset` modules exist; `model_builders.py` only lazily uses the fixture for the MNIST CNN `ModelSpec`.
   - **Clean-build contract**: The tree is v6-only and has no backward compatibility with pre-3B bitstreams or `.pkg.bin` packages (rebuild both). Only canonical URIs (`npu://`, `baremetal://`, test-only opt-in `mock://`) are accepted. Retained production `software/` assets are `software/include/litenpu_abi.h`, `software/include/litenpu_hal.h`, and `software/pcie_boot_rom/`; `litenpu.software` exposes only `get_include_dir()` / `get_boot_rom_dir()`. The PCIe boot ROM reuses `litenpu_requantize_scalar()` from `litenpu_hal.h` (no local requant math copy); `test/test_boot_rom_contract_parity.py` and `test/test_abi_compat.py` enforce CSR-offset, ABI/HAL numeric macro, topology/feature decode, boot magic/BAR, and requant semantics parity with strict C99 probes and mutation negatives.
4. **High-Bandwidth Memory Access Discipline**:
   - **Never** attach production tensor DMA solely to 32-bit Wishbone (`~40–80 MiB/s`). In DDR SoCs, allocate dedicated `LiteDRAMNativePort`s via `self.sdram.crossbar.get_port()` (`128-bit` on 32-bit DDR2 @ 100 MHz -> `~1.35 GiB/s` measured) with `fifo_depth >= 32` on `LiteDRAMDMAReader` and `fifo_buffered=False` on `LiteDRAMDMAWriter`.
   - **Native Port Base Offset**: CPU Wishbone sees `MAIN_RAM` at `0x40000000`, whereas `LiteDRAMNativePort` starts at byte offset `0x00000000` (`dram_offset = cpu_phys_addr - MAIN_RAM_BASE`). Wait for both command done AND write-FIFO drain (`~writer.fifo.source.valid`) before signaling tile `done`.
   - **Dual-Cache Coherency**: Native ports bypass both VexRiscv `D-Cache` and LiteX Wishbone `L2 Cache`. Software calls `flush_cpu_dcache()` + `flush_l2_cache()` **only at CPU<->HW graph/fallback boundaries**, never inside inner tile loops.
5. **Frozen C CPU Fallback Surface (P3.S2)**:
   - The four C CPU fallback/step modules (`driver/common/litenpu_cpu_fallback.c`, `litenpu_cpu_fallback_ops.c`, `litenpu_cpu_step.c`, `litenpu_cpu_step_helpers.c`) are frozen. Do not add new `litenpu_cpu_fallback*.c`/`litenpu_cpu_step*.c` files under `driver/`, do not add/remove/duplicate `LITENPU_OP_*` cases/branches/tokens in `cf_exec_op_with_layout` (30 cases), `cs_build_desc_impl` (27 cases / 30 op tokens / 52 token occurrences), or `cs_validate_operands` (28 cases / 34 token occurrences), and do not add top-level functions/static handlers or unregistered exports outside the explicit whitelists in `tools/check_layers.py` (`CPU_FALLBACK_FROZEN_*`). The complete frozen lists are in [`docs/operator_support.md`](docs/operator_support.md) §6.
   - Static guards `cpu_fallback_op_case_set`, `cpu_fallback_op_branch_set`, `cpu_fallback_file_set`, `cpu_fallback_symbol_set` (grouped as `CPU_FALLBACK_FREEZE_RULES`; no baseline exceptions) run in `python3 tools/check_layers.py`; synthetic positive/negative probes live in `test/test_p3a_boundary_rules.py`.
6. **Operator Metadata Single Source & Intake (P8)**:
   - [`spec/ops.json`](spec/ops.json) (`schema_version` 1: `aliases`, 32 canonical `ops[]`, 86 detailed `onnx_ops[]`) plus `spec/plan_contract.json` `enums.op_type`/`enum_aliases.op_type` (32 codes, 33 `OpType.__members__`, `SOFTMAX -> SOFTMAX_FP32`) and [`spec/ep_context.json`](spec/ep_context.json) (Stage 3A `com.microsoft::EPContext` standard attrs + binary envelope/TLV spec) are single-sourced via `tools/gen_contracts.py`, generating 11 artifacts (`GENERATED_RELS=11`; includes `compiler/_op_registry_gen.py`, `driver/include/internal/litenpu_op_registry_gen.h`, `adapters/onnxruntime/_ep_context_gen.py`, and adapter-local pure C99 `adapters/onnxruntime/_ep_context_gen.h`). `python3 tools/gen_contracts.py --check` guards freshness; `compiler/operators.py` is the thin pure-query truth source used by capabilities/diagnostics/frontend/C registry consumers. `DequantizeLinear` is the sole `dispatch=false` ONNX op (with `dispatch_note`, handled by the prepass/constant-expression path; no `_NODE_DISPATCH` handler).
   - The zero-baseline `operator_metadata_manual_mirror` rule (`OPERATOR_METADATA_RULES`) guards against hand-maintained op/ONNX-list mirrors, with exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS` (`capabilities.py::_W4_DTYPE_CAPABLE_ONNX_OPS`/`_CORE_BASE_EPILOGUE_PRODUCERS`/`_CORE_BASE_BIAS_PRODUCERS`, `passes/entry_binding.py::_FUSABLE_PRE_OPS`/`_SPATIAL_POOL_OPS`, `passes/pad_elimination.py::_STRIDED_ENTRY_CONSUMER_OPS`, `passes/fallback_diagnostics.py::_GLUE_CPU_OPS`), spec-derived `BOUNDARY_PASS_LAYER_OPS` (not exempt), and descriptor-opcode aliases `LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`.
   - **Future operator intake**: record metadata in `spec/ops.json` (regenerate the 11 artifacts via `python3 tools/gen_contracts.py --write`; query through `compiler/operators.py`; never hand-maintain op/ONNX lists), implement parsing in `compiler/onnx_frontend/`, and decompose/lower in `compiler/passes/*` into existing HW primitives/step kinds or existing frozen CPU ops; never extend the C CPU fallback surface as a drive-by. **Exceptions** require a separate ADR under `doc/adr/` plus explicit user approval, followed by an intentional update to the frozen whitelists/allowlists in `tools/check_layers.py`, `spec/ops.json` + regenerated artifacts where applicable, `docs/operator_support.md` (§6), and guard tests (never a baseline exception).
   - **Explicit non-goals/deferred (future independent ADR/plan + explicit user approval):** operator recipe split (`compiler/ops/*`, OE2), generic versioned `OpRecord`/`ComputePayload` envelope or schema bump (OE1), L3/L4 hardware-primitive governance (OE3), dynamic plugins/hooks/callback tables or function-pointer dispatch, new `LITENPU_OP_*`/C CPU fallback ops, and opaque runtime creation APIs/mandatory heap allocation (caller-allocated runtime types stay complete in `driver/include/internal/litenpu_runtime.h`).
7. **Ownership, Headers & Runtime Contracts (P5–P8)**:
   - `tools/check_layers.py` exports `OWNERSHIP_MANIFEST` (owner groups, private structs/fields, pointer edges, fixed header matrix, shared-header allowlist, session-shell allowlist, single error/diag contract, runner split/header matrix, runtime caller-allocated contract, runtime probe guard, representative call-chain/tier map and forwarding-wrapper allowlist, kernel graph boundary, validator submodule ownership, operator metadata guard) plus `OWNERSHIP_RULES` (`ownership_private_field_access`, `ownership_include_direction`, `session_shell_ownership`, `single_error_diag_owner_failures`, `runtime_probe_direct_field_access`, `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, `graph_handle_owner_violation`, `validator_submodule_ownership`; never baselined) and `OPERATOR_METADATA_RULES` (`operator_metadata_manual_mirror`). `tools/ownership_metrics.py --stage <id>` emits deterministic JSON; legal stages are `P5.S2`/`P5.S3`/`P5.S4`/`P5`, `P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`, `P7.S1`/`P7.S2`/`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`; `P5.S1`/unknown exits rc=2; threshold failure writes JSON and exits rc=1; 15-key active set at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10` (`threshold_failures=[]`, 12/12 complete representative call chains, `max_public_to_leaf_hops<=3`, `direct_bypass_calls=0`).
   - **Fixed execution-core header matrix:** five owner `.c` files `litenpu_exec_core.c`/`litenpu_exec_io.c`/`litenpu_exec_shape_cache.c`/`litenpu_exec_async.c`/`litenpu_exec_error.c`; opaque `litenpu_exec_core.h`; declaration-only `litenpu_exec_core_internal.h` (only the five core owners); core-private `litenpu_exec_core_private.h` (`litenpu_exec_core.c` only); per-owner `litenpu_exec_{io,shape_cache,async,error}_internal.h`; `litenpu_model_internal.h` for `litenpu_model.c` only. Session/Context are thin shells: only `litenpu_session.c`/`litenpu_session.h` under the session prefix (`litenpu_session_internal.h` deleted; `litenpu_session_io.c`/`litenpu_session_model.c` removed), handle fields `{core, owns_heap_struct, static_slot}`, no forwarding macros/loops/state caches/direct runner calls, `litenpu_session.c` ≤150 lines, context bound IO/batch storage owned by `exec_io`/`exec_async`.
   - **Single per-core error/diag owner:** unique public `char last_error[` storage member in `struct litenpu_exec_error_state` (`driver/include/internal/litenpu_exec_error_internal.h`, with internal `ctx_last_error[]`/`err_spin`; no global/static/by-value owner state); no public `litenpu_load_diag_t` state fields/copies in context/session/runner/delegate/core; internal `lp_load_diag_t` only in `litenpu_rt_model.load_diag`/`litenpu_rt_workspace.diag` with const getters; single pure converter `litenpu_exec_error_load_diag_convert()` in `litenpu_exec_error.c`.
   - **Runtime caller-allocated ownership:** `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` remain complete caller-allocated types in `driver/include/internal/litenpu_runtime.h` (stack/static allocation, `litenpu_rt_workspace_cfg_t::sync_state`, zero heap/static pool/RV32, no opaque creation API) with 88 narrow accessor/mutator declarations/definitions in `litenpu_runtime.h`/`litenpu_runtime.c` and accessor-backed readonly views vs owner-private mutable fields; production non-owners and test/profiling embedded-C probes use accessors only (`runtime_probe_direct_field_access` scans `test/test_*.py` and `test/profiling/**/*.py` excluding the guard's own synthetic fixture suite).
   - **Runner split & layout:** single `runner` owner group spans `litenpu_runner.c`, `litenpu_runner_io.c`, `litenpu_runner_templates.c`, `litenpu_runner_kg.c`, `litenpu_runner_async.c`, and retained `litenpu_runner_rows.c`; declaration-only `litenpu_runner_internal.h` is allowed for runner modules plus existing core callers `litenpu_exec_{core,io,async}.c`; owner-only declaration-only type-layout `litenpu_runner_private.h` allows named layout types via an explicit `allowed_headers` edge to `internal.h` (no function bodies/static inline/mutable globals); all runner `.c`/`.h` and prefix `litenpu_runner_` are in kernel forbidden sets. Runner scratch uses the single `litenpu_runner_scratch_layout_calc()` helper with compile-time worst-case/static-budget assertions; kernel batch state has an explicit dedicated `batch_state` substructure; static-profile capacity behavior is explicit/tested (no silent async-slot shrink; deterministic `ARENA_TOO_SMALL`). Call-chain audit: public Context/Session -> Tier1 core -> Tier2 runner/executor/scheduler/runtime helpers -> Tier3 `backend_ops`/backend leaf (`max_public_to_leaf_hops<=3`, `direct_bypass_calls=0`, 12/12 complete representative chains, no representative `unresolved_calls`; `ownership_forwarding_only_wrapper_findings()` with the forwarding-wrapper allowlist rejects new forwarding-only wrappers on representative chains).
   - **Kernel delegation/reloc authority:** freestanding `driver/common/litenpu_reloc_binding.c` + `driver/include/internal/litenpu_reloc_binding.h` (kernel shared subset via `driver/sources.mk` `LITENPU_DRIVER_KERNEL_SHARED_SRCS`) is the single relocation/binding semantic authority for width32 TILE fields/field-space mapping (`in2_stride` -> LUT), width64 address-free `OP_SET_BASE` resolution/payload-zero check, value/bias/template patching, bounds/span/address-fit checks, table validation, and per-space READ/WRITE/NO_SYNC derivation consuming generated `lp_hwd_*` constants; kernel `npu_graph.c` independently validates every user descriptor/reloc and derives `space_access_flags`; `npu_queue.c` uses narrow scheduler lifecycle APIs (no `litenpu_internal.h` or userspace scheduler/device-state access); `backend_npu_dev.c` forwards raw canonical UAPI relocs plus BO handle/offset only; kernel-shared source/header/internal-header lists are explicit in `driver/sources.mk`/`driver/kernel/Makefile`; runner kg cache is single graph-handle owner (`litenpu_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`; core/entry never hold `prepared_graph`/`kernel_graph_handle`); scheduler batch/fence delegation via `litenpu_sched_submit_batch_ext`/`wait_fence_ext`. UAPI/v6 schema/descriptor/reloc bytes/RTL are unchanged.
   - **Validator split:** five owner modules `litenpu_plan_validator.c` + `litenpu_plan_validator_{plan,reloc,payload,hardening}.c` behind declaration-only owner-only `driver/include/internal/litenpu_plan_validator_internal.h`; `validator_submodule_ownership` enforces owner-only includes, declaration-only body/no mutable globals, 9 narrow cross-module APIs, and validator prefix layout-derivation ban; direct harnesses share `test.harness.validator_sources._validator_sources()`.
   - **Test ownership/operator suites:** `test/test_ownership_rules.py` covers manifest/scanner/CLI/activation/determinism/rc=1 JSON/threshold-failure synthetic positives and negatives plus the 15-key P10 active set; `test/test_operator_registry.py` covers spec/generated/consumer parity, tamper/negative, frozen fallback, liveness 256 codes, dispatch exception, model-matrix/step-kind parity, P8.S2 interface, and P8.S8 manual-mirror positives/negatives. `test_architecture_boundaries.py` is the canonical single cached real-repo `check_layers` gate (plus one CLI smoke); `test_p3a_boundary_rules.py`/`test_phase6_lint_rules.py`/`test_perf_structures.py` keep cheap baseline/synthetic checks; `test/test_targets_contract.py` makes dependency skips explicit/warned and never hides failures. See [`docs/software_stack_cleanup_audit.md`](docs/software_stack_cleanup_audit.md) for the P10.S1 dead-code/rule-dedup audit and [`docs/verification_guide.md`](docs/verification_guide.md) for commands.
8. **Refactor Program Status (P1–P10)**:
   - Phases P1–P9 are committed: P1 `4dcd0dc`, P2 `141e6cf`, P3 `3671062`, P4 `45b2a1b`, P5 `6fea21c`, P6 `81be8df`, P7 `2e5d7ab`, P8 `b785924`, P9 `c5d2920`. Phase 10 cleanup (P10.S1 guard/test/dead-code/rule-dedup) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here).
   - P10.S1 audit summary: dual-reviewed removal of zero-caller C/header/fixture and Python/harness/test dead code, dead `tools/check_layers.py` aliases/helpers, `tools/capture_baseline.py` duplicate fallback, and consolidation of repeated guard scans (canonical cached architecture gate + one CLI smoke, pure-data `test/harness/contract_literals.py`, shared C comment/string stripper, cached ownership/operator real-repo payloads, explicit targets-contract skip policy). Actual net change was −639 LOC (tracked-only −898 + new 259-line pure-data module) vs the plan estimate −1,500～−2,300; reasons and exact per-item kept/rejected dispositions are in [`docs/software_stack_cleanup_audit.md`](docs/software_stack_cleanup_audit.md).
   - Current tree counts: 193 root `test/test_*.py`; 42 `driver/common/*.c`; informational raw `stride|STRIDED|PAD64` grep 25/42; profiling source-pattern audit 27 patterns across 9 files; 11 generated artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h`); `tools/architecture_baseline.json` 22 entries; `python3 tools/check_layers.py` `PASS: findings=98 baselined=98 non_baselined=0`; `python3 tools/gen_contracts.py --check` `Contract check OK`.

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
├── spec/                                   # Machine-readable contract specs consumed by `tools/gen_contracts.py`
│   ├── capability_geometry.json            # Capability/feature/geometry contract spec
│   ├── plan_contract.json                  # v6 plan/descriptor contract + P8.S2 `enums.op_type`/`enum_aliases.op_type` and wire/flag constants
│   ├── ops.json                            # Operator metadata single source (P8.S6: 32 canonical ops, aliases, 86 detailed ONNX ops; queried via compiler/operators.py; P8.S8 zero-baseline manual-mirror guard + exact 7 OPERATOR_METADATA_EXEMPT_SYMBOLS)
│   └── ep_context.json                     # Stage 3A com.microsoft::EPContext standard attrs + binary envelope/TLV contract (GENERATED_RELS=11: generates adapters/onnxruntime/_ep_context_gen.py and adapter-local pure C99 _ep_context_gen.h)
├── common.py                               # Shared DType/generated OpType/ActType/LayerFlags enums, HWTileDesc/epilogue/IO metadata, fixed-point math
├── model_builders.py                       # Shared ONNX QDQ/W4A8 graph builder, parametric model factories, and `ModelSpec` catalog (lazily uses `bench/fixtures/mnist` for the MNIST CNN spec)
├── compiler/                               # [U1-U3] `litenpu.compiler`: ONNX QDQ -> IR -> passes -> v6 plan/package -> emulator
│   ├── __init__.py
│   ├── _plan_contract_gen.py               # Generated plan/op/wire/flag constants + `LP_OP_TYPE_CODES/ALIASES/MEMBERS` (DO NOT EDIT)
│   ├── _op_registry_gen.py                 # Generated operator/ONNX registry tables + C `driver/include/internal/litenpu_op_registry_gen.h` (P8.S6; DO NOT EDIT)
│   ├── operators.py                        # Thin pure-query helpers over generated operator metadata (P8.S7; single query truth source for capabilities/diagnostics/onnx_frontend/C registry consumers; guarded by P8.S8 operator_metadata_manual_mirror)
│   ├── ir.py
│   ├── frontend_onnx.py                    # ONNX QDQ/QLinear/W4A8 orchestrator facade
│   ├── onnx_frontend/                      # Modular operator-family ONNX parsers, context & IR evaluator
│   ├── lowering_context.py                 # `LoweringContext`/`PassDiagnostics` explicit pass-pipeline context
│   ├── passes/                             # 11 explicit pass modules (entry_binding, layout_normalize, pad_elimination, concat_slice, transpose, weight_plan, arena_plan, fallback_diagnostics, program_emit, pipeline, __init__)
│   ├── lowering.py                         # Tile blocking, weight packing & `LayerDesc` lowering
│   ├── lowering_passes.py                  # Facade over explicit passes, HW predicates, metadata constraints & arena planning
│   ├── desc_layout.py                      # Canonical pure descriptor dimension/stride/padding helpers (shared by layout_normalize + plan_emitter)
│   ├── layout_normalize.py                 # Full v6 canonical layout normalization + LCP2/OpRecord/IO builders
│   ├── plan_ir.py                          # NormalizedPlanIR / normalized layout IR
│   ├── plan_emitter.py                     # Real 64B HWTileDesc templates, width32/64 relocs, waits/accesses emitter
│   ├── plan_builder.py                     # v6 plan/package builder (LCP2 CONSTANTS, single ExecutionPlan)
│   ├── plan_payload.py                     # LCP2/OpRecord/V6IoRecord/HWTileDesc wire payloads
│   ├── plan_schema.py                      # Frozen v6 schema/parser/validator + reloc apply
│   ├── geometry.py / capabilities.py       # Single-source geometry/feature predicates/fusion policy (operator capability metadata generated from spec/ops.json via operators.py)
│   ├── diagnostics.py / compiler_diagnostics.py  # Schema v1 diagnostics, padded-op stats, constraints, `--strict-hw`
│   ├── packer.py                           # v6-only compiler API, metadata, C header
│   ├── emulator.py                         # Clean-room v6 package-only numpy oracle (generated/constant imports only; no shared math)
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
├── software/                               # [U6] `litenpu.software`: production headers, PCIe boot ROM (`get_include_dir()` / `get_boot_rom_dir()`), and shared userspace apps
│   ├── __init__.py
│   ├── include/                            # Retained production ABI/HAL headers (`litenpu_abi.h`, `litenpu_hal.h`)
│   ├── pcie_boot_rom/                      # Freestanding RV32 PCIe DDR2 calibration & CommandRing v2 self-test ROM (production)
│   ├── demo_linux/                         # Shared Linux inference runner (`demo_linux_main.c` -> `litenpu_demo`)
│   ├── post_linux/                         # Shared dynamic Linux POST (`post_linux_main.c` -> `litenpu_post`)
│   ├── post_host/                          # Static/BIOS-style host POST (`post_host_main.c` -> `demo_post`)
│   ├── monitor/                            # Live telemetry monitor (`litenpu_monitor_main.c` -> `litenpu_monitor`)
│   ├── inference/                          # Python video inference & live GUI demos (`onnx/`, `et/`, `library/`)
│   ├── llm/                                # Userspace W4A8 LLM toolchain (`common/`, `model/`, `export/` [`BaseLlmExporter`, `HfSafetensorsExporter`, `OnnxRewriteExporter`], `backend/`, `frontend/`), unified exporter (`export_llm.py --from-hf|--from-onnx`), unified CLI (`chat_llm.py`), & OpenAI HTTP/SSE server (`serve_llm.py`)
│   ├── gen_demo_models.py                  # Build-time `generated_demo_pkgs.h` generator for POST suite
│   └── litenpu_demo_suite.{c,h}            # Shared POST workload suite
├── adapters/                               # `litenpu.adapters`: ORT/ET thin C/C++ adapters; shared pure header-only IO helpers in `common/litenpu_adapter_io.h`
├── driver/                                 # `litenpu.driver`: Unified C driver & hardware backends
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
├── deploy/                                 # [U7] Deployment tooling (`build_hw.py`, `bundle.py`, `transport.py`, `pcie_reload.sh`) & target runtime/OS packages
│   ├── __init__.py
│   ├── README.md                           # Platform deployment matrix & shared userspace program layout
│   ├── build_hw.py                         # [File 1] `python3 deploy/build_hw.py`: bitstream + BIOS + optional boot ROM + hw_manifest.json builder
│   ├── bundle.py                           # [File 2] `python3 deploy/bundle.py`: production deployment bundle builder
│   ├── transport.py                        # `python3 deploy/transport.py`: SFL/JTAG/UART debug transport & manual bring-up helpers
│   ├── pcie_linux/                         # Linux host PCIe build scripts, Makefile, `run_onnx.py` & guide
│   ├── riscv_linux/                        # RISC-V soft-core Linux image builder, DTS/rootfs overlay & guide
│   ├── baremetal/                          # Freestanding VexRiscv bare-metal firmware, Wishbone batch feeder & guide
│   └── zynq_linux/                         # Zynq / ZynqMP AXI4 export build script & guide
├── bench/                                  # [U7] Modular benchmark, profiler & Level 1–3 model suite (`bench/README.md`)
│   ├── __init__.py
│   ├── README.md                           # `bench/` subpackage guide, Level 1–3 model zoo & CLI commands
│   ├── run_hw_test.py                      # [File 3] `python3 bench/run_hw_test.py`: validate bundle manifest/artifacts/golden records/caps, optional SRAM `--load` preflight & GOPS
│   ├── analyze_bottlenecks.py              # Offline Level 1–3 emulator model benchmark & analytical roofline/bottleneck analysis
│   ├── workloads.py                        # Synthetic microbenchmark workload generators
│   ├── fixtures/
│   │   └── mnist/                          # [U0] Shared MNIST fixture/CLI package (`dataset.py`, `train_export.py`): training -> FP32 & INT8 QDQ ONNX + golden vectors
│   ├── profiler/                           # Generic cycle-share decomposition, analytical Roofline & XADC helpers
│   ├── bottlenecks/                        # Preset microbenchmark exports & static workload profile helpers
│   ├── models/                             # Cached Level 1–3 real trained models & datasets (`build/bench_cache`)
│   └── runners/                            # Unified `emulator` runner (`python3 bench/runners/cli.py`)
├── docs/                                   # Tracked user/API/verification guides
│   ├── software_stack_cleanup_audit.md     # P1–P9 phase table, P10.S1 dead-code/rule-dedup audit, test index
│   └── api_fpga.md / api_software.md / operator_support.md / verification_guide.md / ...
├── doc/                                    # Local ignored design/history plans (not tracked)
└── test/                                   # Canonical unit tests & reusable 0-ULP verification harness (`test/README.md`)
    ├── README.md                           # `test/` vs `bench/` boundary, file map, tiered commands & Stage B cookbook
    ├── verify_harness.py                   # Parameterized multi-tier CLI (`python3 test/verify_harness.py`)
    ├── harness/                            # Reusable canonical `ir`/`emulator`/`mockplan` v6 0-ULP harness (`contract_literals.py` = test-only pure P8.S2 literal tables)
    ├── golden/                             # Frozen v6 numpy-oracle golden corpus + explicit `--refreeze` workflow
    ├── model_matrix/                       # Feature-compatibility matrix (v6 3-tier verifier/runner/tests)
    ├── profiling/                          # Static structural/catalog/adapter/bare-metal profiling helpers
    ├── c_fixtures/                         # C11 ABI layout checks, mock LiteX headers, Phase 3A/4 v6 loader & mock-CommandRing probes
    └── test_*.py                           # 193 canonical unittest suites (v6 ABI/compiler/oracle/loader/harness, runtime/ownership/operator guards, kernel/UAPI, RTL/DMA/SoC/E2E; see test/README.md index)
```

---

## 4. Coding Style & Guardrails

1. **LiteX Style** (upstream `litex/doc/{coding_style.md,architectural_style.md}`):
   - BSD-2-Clause header, `# Section ---` banners, `# # #` separator inside `LiteXModule.__init__`, named `CSRField` descriptions, explicit bit-widths on sums/shifts/products, and zero combinational `sink.ready <- sink.valid` loops.
2. **Board Target Decoupling**:
   - Never `import` anything from `targets/` inside `compiler/`, `core/`, `frontend/`, `soc/`, `software/`, `driver/`, `deploy/`, `bench/`, or `test/`. Always pass the LiteX build `--output-dir` (`csr.csv` / `hw_manifest.json`) between stages.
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
   - No slow large-graph multi-sample `migen.sim`; board-level tests are out of scope for the software stack cleanup (no board test is run or claimed).
   - P10.S1 guard consolidation: `test_architecture_boundaries.py` caches one in-process real-repo `check_layers` scan plus one CLI smoke; other guard suites keep cheap baseline/synthetic checks; ownership/operator suites cache immutable real-repo metric payloads test-locally (synthetic roots never cached); `test/harness/contract_literals.py` is a non-exported pure-data test helper.
4. **Workspace Hygiene**: Never commit generated `.onnx`, `.bin`, `build/`, or Vivado logs; write all test, cache, and build artifacts under relative `build/` (gitignored, via `LITENPU_BUILD_DIR` / `common.get_build_dir()`).
5. **Hardware Safety**: Never modify external LiteX ecosystem repos or parent `boards/`; never write SPI flash (`--flash`) unless explicitly requested — always use volatile SRAM `--load`.
6. **No Hardcoded Absolute Paths**: Never hardcode absolute home/workspace, temporary, or system-binary paths in Python, shell scripts, tests, or docs; define environment defaults in `env.sh` (sourced in shell or loaded via `common.py` helpers / `shutil.which` / `sys.executable`), and use relative `build/` (or `$LITENPU_BUILD_DIR`) for all work, cache, and test directories.
7. **Guard Rule Growth Freeze (Stop Expanding `tools/check_layers.py`)**:
   - **Freeze fine-grained rule growth in `tools/check_layers.py`**. Keep only the coarse, high-value gates — cross-layer `import`/`include` direction, freestanding C99, `python3 tools/gen_contracts.py --check`, and the frozen CPU fallback surface.
   - **Do not add new field-level, line-count-level, or function-whitelist regex scanners** for future features.
   - **Prefer deleting a rule over adding an exemption**: if an internal private-field guard blocks legitimate evolution, removing the rule is cheaper and better than writing an exemption/baseline.
8. **Explicit Non-Goals — Do Not Do (Keep Current Structure)**:
   - **Do not split large files** (`core/engine.py` ~3.1k lines, `compiler/plan_emitter.py` ~3.2k lines, `driver/common/litenpu_runtime.c` ~5.7k lines): for a single maintainer, reading the full state machine/lifecycle top-to-bottom in one file is far easier than jumping across a dozen fragmented `.c` files and `_internal.h`/`_private.h` headers.
   - **Do not break up `common.py`, and do not introduce dynamic operator plugins or a versioned generic `OpRecord` envelope** (OE1–OE3 are already deferred in AGENTS.md): `common.py` has a stable interface and splitting it would trigger import churn across 64 files (only enforce that new host/script tools stop adding to it); the existing `spec/ops.json` static generation + explicit dispatch branches are optimal for single-maintainer debugging and RV32 bare-metal.
