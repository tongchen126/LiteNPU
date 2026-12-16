# LiteNPU Architecture

- **Date**: 2026-12-16
- **Status**: Authoritative architecture entry point for layer boundaries, ownership, contracts, and phase state (Phase 0/1 baseline + Phase 2 contract/header split; Phase 3A/3B/4/5/6/7/8 planned per accepted decisions).
- **Source plans / decisions**:
  - `doc/20261215_litenpu_software_refactor_plan.md` (historical; phase mapping superseded)
  - `doc/20261215_litenpu_software_stack_topology.md`
  - `doc/20261216_litenpu_software_refactor_execution_plan.md` (current execution plan, §1.3 frozen contracts, clarifications E-01..E-06)
  - `doc/adr/0000-template.md` and ADRs `0001`–`0012` (see Section 10)
- **Legend**: **[current]** verified in the repository at the Phase 2 working-tree checkpoint; **[planned: Phase N]** is a target contract/deliverable from the execution plan, not yet implemented. Phase numbers refer to `doc/20261216_litenpu_software_refactor_execution_plan.md` (Phase 3 = 3A additive + 3B legacy deletion).

---

## 1. System Scope & Layer Model

LiteNPU compiles quantized ONNX models into a dynamic model package (`litenpu_pkg.bin`) executed by a fixed FPGA tile engine. The same runtime core source serves Linux (PCIe and RISC-V Linux via the `npu://` kernel backend) and bare-metal (`demo/baremetal/main.c` via `backend_baremetal.c`). Compiler/packer is build-time only; RTL/CSR/CommandRing (`core/`, `soc/integration.py`) is frozen during the software refactor (ADR-0001).

```text
+---------------------------------------------------------------------------------------------------+
| L1  Adapters / Applications                                                                        |
|     ONNX Runtime plugin + ep_partitioner.py | ExecuTorch backend + aot_partitioner.py              |
|     Linux demos (demo/pcie_linux, demo/riscv_linux) | Bare-metal main (demo/baremetal/main.c)       |
|     Diagnostic tool (driver/tools/litenpu_diag.c)                                                |
+-------------------------------------------------+-------------------------------------------------+
                                                  | public C API: driver/include/litenpu.h
                                                  v
+---------------------------------------------------------------------------------------------------+
| L2  Runtime Core (driver/common)          [current monolithic; split planned: Phase 5]            |
|     session/context | runner | BO | scheduler | cmd_builder | weight_pack | CPU fallback | diag  |
|     OS-free core; platform services via injected hooks (ADR-0002/0007/0008)                       |
|     Phase 3A/4/5: canonical layout primitives, ExecutionPlan validator/executor, context/workspace |
+---------------------------+---------------------------------------------------+-------------------+
                            | Linux (PCIe + RISC-V)                             | Bare-metal
                            v                                                   v
+-------------------------------------------------------+   +---------------------------------------+
| L3a Linux Backend / Platform                          |   | L3b Bare-metal Backend               |
|     backend_npu_dev.c (`npu://`, `npu_dev://`         |   |     backend_baremetal.c               |
|       alias until Phase 3B, `npu://<index/BDF>`)      |   |     (`baremetal://`; `soc://`,        |
|     linux_platform.c / linux_backends_init.c /        |   |       `litex://` aliases until 3B)    |
|     linux_file_io.c                                   |   |     direct CSR/MMIO/DMA, cache sync,  |
|     (legacy uio/pcie backends removed, ADR-0004)      |   |     IRQ/wait, static pools            |
|                                                       |   |     demo/baremetal/main.c             |
+---------------------------+---------------------------+   +-------------------+-------------------+
                            | ioctl / mmap / BO sync                           |
                            v                                                   |
+-------------------------------------------------------+                       |
| L3c Linux Kernel Driver (`driver/kernel`)             |                       |
|     core: npu_main | npu_mem | npu_graph | npu_queue  |                       |
|     bus: npu_platform.c (RISC-V/DT/PLIC)              |                       |
|          npu_pci.c (PCIe BAR/MSI/VRAM H2C/C2H)        |                       |
+---------------------------+---------------------------+                       |
                            | MMIO / IRQ / DMA                                  |
                            +---------------------+-----------------------------+
                                                  v
+---------------------------------------------------------------------------------------------------+
| L4  RTL / FPGA Hardware (FROZEN during software refactor, see ADR-0001)                           |
|     core/ engines + TileEngine + CommandRing + CSR map + IRQ + DMA + soc/integration.py           |
|     SoC shells: PCIe DMA/MSI + VRAM + Boot ROM | VexRiscv + PLIC + DDR | bare-metal feeder       |
+---------------------------------------------------------------------------------------------------+

Independent build-time toolchain (not part of target runtime):
+---------------------------------------------------------------------------------------------------+
| Compiler / Packer (compiler/)                                                                     |
|   ONNX frontend -> IR -> lowering/passes -> v6 package [planned Phase 4; current v5]             |
|   Phase 2 contract modules: geometry.py, capabilities.py, diagnostics.py                         |
|   ExecutionPlan/layout_normalize/plan builder/reloc emitter [planned Phase 4]                    |
|   Adapter partitioners query compiler capability rules at build time; runtime never calls compiler|
+---------------------------------------------------------------------------------------------------+
```

**Entry points [current at Phase 2 checkpoint]**:
- Linux production runtime: `driver/backends/backend_npu_dev.c` (`npu://`, `npu://<index>` / `npu://<BDF>`; the `npu_dev://` alias is still accepted in the current tree and is **deleted in Phase 3B** per ADR-0012), the **sole Linux production backend** (ADR-0004), linked with `driver/common`, `linux_platform.c`, `linux_backends_init.c`, `linux_file_io.c`. `litenpu_linux_init()` is no longer declared in the public header; it is internal (`driver/include/internal/litenpu_linux.h`) and registered automatically by library startup and lazily on first `litenpu_open()` / `litenpu_open_uri()`. Removed legacy UIO/PCIe backends (`backend_linux_uio.c`, `backend_pcie.c`) are deleted per ADR-0004.
- Bare-metal runtime: `driver/common` + `driver/backends/backend_baremetal.c`, entered from `demo/baremetal/main.c`; canonical URI `baremetal://`; aliases `soc://`/`litex://` still accepted in current tree and **deleted in Phase 3B** per ADR-0012. No kernel driver or LXSL dependency.
- Linux kernel driver: `driver/kernel/core/*` plus `driver/kernel/bus/{npu_platform.c,npu_pci.c}`; shares only minimal freestanding `driver/common` modules (`litenpu_bo.c`, `litenpu_scheduler.c`, plus shared header via `driver/sources.mk`) — it does not compile runner/session/compiler/adapters (ADR-0009).
- Host test backend only: `driver/backends/backend_mock.c` + `driver/backends/mock_tile_exec.c` (`mock://`), opt-in at build time (`LITENPU_ENABLE_MOCK_BACKEND=1`); excluded from the default production library and registrations (ADR-0004).
- Legacy LXSL stack [current, still present until Phase 3B]: `firmware/legacy_lxsl/`, `deploy/legacy_lxsl.py`, `software/src/`, `software/include/litenpu_runtime.h` / `litenpu_scheduler.h`, `software/__init__.py` deprecated helpers, LXSL client/parser/transport in `deploy/transport.py`/`bench/`/`test/harness/`; hard-deleted in Phase 3B (ADR-0012, Section 9).
- Production boot ROM [current, preserved]: `software/pcie_boot_rom/` with required `software/include/litenpu_abi.h` and `software/include/litenpu_hal.h`; **not legacy**, retained through all phases.
- Public/internal header split [current, Phase 2]: `driver/include/litenpu.h` is the only public installed header; `driver/include/internal/` now includes dedicated `litenpu_package.h`, `litenpu_bo.h`, `litenpu_profile.h`, `litenpu_context.h` alongside existing `litenpu_types.h`, `litenpu_backend.h`, `litenpu_hw_regs.h`, `litenpu_session.h`, `litenpu_runner.h`, `litenpu_cmd_builder.h`, `litenpu_scheduler.h`, `litenpu_linux.h`, `litenpu_baremetal.h`, `litenpu_driver.h` (umbrella). See ADR-0005.

---

## 2. Dependency Rules

Allowed dependency direction (enforced by review plus `tools/check_layers.py` / boundary tests [current]):

```text
adapters runtime  --> public litenpu.h --> driver/common --> backend_ops (platform transport only)
adapters partitioner --> compiler public API (build time only)
compiler          --> package ABI / shared spec (never runtime backend/adapters/targets)
driver/backends   --> internal headers + backend_ops + platform/kernel UAPI
driver/kernel     --> kernel core/bus/UAPI + minimal shared common modules
targets           --> LiteX/board/IP; outputs csr.csv / hw_manifest.json only
deploy/bench/test --> public API, compiler CLI/API, built artifacts (never imported by production)
```

| Module | May depend on | Must not depend on |
|---|---|---|
| `adapters/onnxruntime` runtime | `driver/include/litenpu.h` (public API only) | `driver/include/internal/*`, CSR headers, kernel UAPI, `driver/common` sources, ioctl |
| `adapters/executorch` runtime | `driver/include/litenpu.h`, ExecuTorch API | same as above; never direct ioctl |
| Adapter partitioners (`ep_partitioner.py`, `aot_partitioner.py`) | `litenpu.compiler` public API/shared spec | runtime C/kernel headers |
| `driver/common` | public/internal headers, `litenpu_backend.h`, injected hooks | POSIX/Linux headers, `malloc`/`free`, `getenv`, weak symbols, kernel UAPI, compiler, adapters, targets [bare-metal profile rules, ADR-0002; existing leaks tracked below] |
| `driver/backends/linux_*` | public/internal headers, `litenpu_backend.h`, explicit Linux headers | compiler, adapters, kernel private internals |
| `driver/backends/backend_npu_dev.c` | public/internal headers, `litenpu_backend.h`, Linux platform helpers, kernel UAPI | compiler, adapters, kernel private internals, removed legacy UIO/PCIe backends |
| `driver/backends/backend_baremetal.c` | public/internal headers, `litenpu_backend.h`, generated CSR constants | POSIX/Linux headers, kernel UAPI, compiler, adapters |
| `driver/backends/backend_mock.c`, `mock_tile_exec.c` | public/internal headers, `litenpu_backend.h`, host C library (test/bench opt-in builds only) | default production builds; POSIX/MMIO production assumptions |
| `driver/kernel/core` | kernel internal APIs, UAPI, minimal shared common contract, bus ops | userspace backend sources, runners/session, compiler, adapters, libc `malloc`/`stdio` |
| `driver/kernel/bus/*` | kernel core interfaces, platform/PCIe APIs | `driver/common` runner/session, compiler, adapters |
| `compiler/` | Python stdlib/numpy/onnx, shared spec/constants, IR | runtime C sources, driver backends, adapter runtime |
| `core/` RTL | descriptor/CSR/stream contract, generated constants | model names, ONNX semantics, adapter logic (frozen, ADR-0001) |
| `targets/` | LiteX/board/IP | compiler, deploy, bench, test, driver imports |
| `deploy/`, `bench/`, `test/` | public CLI/API, built artifacts | imports of `targets/`; production code must never import them |

Additional rules:
- Architecture lint [current]: `tools/check_layers.py` and `test/test_architecture_boundaries.py` enforce Python import boundaries (including `targets/` import rules), C include boundaries for adapters (`litenpu.h` + adapter-local/framework headers only), `driver/common` (freestanding POSIX/API checks plus adapter/kernel-UAPI/backend/compiler includes, weak attributes, and `LITENPU_LINK_LINUX_BACKENDS`/`LITENPU_PROFILE_*`/`__linux__` guards), `driver/kernel/core` and `driver/kernel/bus`, production legacy `firmware/legacy_lxsl`/`software/src`/LXSL reference detection, source-list duplication reporting, and slash-prefixed absolute-path guard. Known exceptions are recorded narrowly by rule + repo-relative path + symbol in `tools/architecture_baseline.json`; Phase 3B removes legacy baseline exceptions, Phase 5/7 prune remaining platform/backend exceptions. At the Phase 2 checkpoint `python3 tools/check_layers.py` passes with `non_baselined=0`.
- Structural performance baseline [current]: `tools/capture_baseline.py` and `tools/capture_structural_baseline.py` emit deterministic ABI/package/LOC/architecture and per-model/per-family structural metrics into `build/refactor/baseline/{baseline,structural_baseline}.json`; compile-only, no `migen.sim`, no timestamps/absolute paths. `test/test_perf_structures.py` checks guardrail liveness and ABI/structural invariants.
- Single build source manifest [current]: `driver/sources.mk` is the shared manifest consumed by `driver/Makefile`, `demo/baremetal/Makefile`, and `driver/kernel/Makefile` for common/backend/kernel shared source lists and included in `setup.py` `litenpu.driver` package data; default production Linux selection is `backend_npu_dev.c` + Linux platform glue, mock backend is opt-in test/bench only, and removed legacy backends are excluded. `driver/Makefile` uses per-mode object directories (`obj`/`obj_mock`) and a mode stamp so toggling `LITENPU_ENABLE_MOCK_BACKEND` in the same `OUT_DIR` without `clean` relinks matching static/shared libraries.
- Backend URI policy [current vs planned]: Linux production supports `npu://`, `npu://<index/BDF>` and (current tree only until Phase 3B) `npu_dev://`; bare-metal supports canonical `baremetal://` and `soc://`/`litex://` aliases (aliases until Phase 3B); `mock://` is host test/bench-only and opt-in at build time; legacy Linux `uio://`/`linux_uio://`/`devmem://` and `pcie://`/`pcie_linux://` backends are deleted (ADR-0004 revised by ADR-0012).
- Public headers are self-contained and only `driver/include/litenpu.h` is installed; internal headers are not installed [current Phase 2 split; final offline install check Phase 8]. Public `litenpu_context_t` opaque **typedef** declaration is present in `litenpu.h` (Phase 2) and its full API shape/thread-safety matrix is frozen in ADR-0007; public **function** declarations and behavior land in Phase 5 (no public context functions are declared in Phase 2). Phase 2 exit requires the typedef + contract test coverage, both now present and passing.
- No dynamic hook/callback for layout/stride/tail/quant/operator dispatch; closed enums/static const tables only (ADR-0011 [planned: Phase 3A lint/tests]).
- One PR does one kind of change; relocation/header-split PRs do not change behavior; ABI changes are separate PRs.

---

## 3. Module Ownership

| Module / surface | Owner role | Responsibility and primary paths |
|---|---|---|
| Architecture, ADRs, public/internal header contracts, ABI/package/capability/UAPI specs | `IMP-ARCH` | `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/0000`–`0012`, `driver/include/litenpu.h`, `driver/include/internal/`, `spec/` + `tools/gen_contracts.py` [current Phase 2; `--check` passing] |
| Build manifests, packaging, directory/legacy/docs hygiene, path discipline | `IMP-BUILD` | `driver/sources.mk`, Makefiles, `setup.py`, `.gitignore`, legacy deletion in Phase 3B, offline install checks Phase 8 |
| Compiler frontend, pass pipeline, layout_normalize/plan builder/reloc emitter, geometry/capabilities, diagnostics, packer | `IMP-COMP` | `compiler/` |
| Runtime core, ExecutionPlan validator/executor, pure layout primitives, context/workspace | `IMP-RT` | `driver/common/`, `driver/include/internal/` runtime headers (with `IMP-ARCH` for contracts) |
| ONNX Runtime / ExecuTorch runtime adapters and partitioners | `IMP-ADP` | `adapters/onnxruntime/`, `adapters/executorch/` |
| Linux backend, kernel core/bus, UAPI, bare-metal backend/main, Boot ROM compatibility | `IMP-PLAT` | `driver/backends/`, `driver/kernel/`, `demo/baremetal/main.c`, `software/pcie_boot_rom/` integration |
| Guardrails, harness, tests, profiling/CI, baselines, contract/negative tests | `IMP-TEST` | `test/`, `tools/` guardrail scripts, `bench/` tooling, `test/profiling/` |
| Phase orchestration and independent verification routing | `ORCH`, `V-STATIC-Pn`, `V-SIM-Pn`, `V-HW-FINAL` | Read-only verification; defects routed back to implementers; `V-HW-FINAL` is Phase 8 only |

---

## 4. State Ownership Model

Target/current context model is frozen by ADR-0007 (contract Phase 2; behavior Phase 5). The public API currently exposes opaque `litenpu_device_t`, `litenpu_bo_t`, `litenpu_model_t`, `litenpu_session_t`, `litenpu_delegate_t` handles plus the public opaque `litenpu_context_t` typedef [current]; ADR-0007 freezes the full `litenpu_context_t` API shape/thread-safety matrix while public context function declarations/behavior land in Phase 5; internal `litenpu_runner_t` and scheduler job `slot` remain internal names. `litenpu_session_*` remains public stable sugar (1 model + 1 implicit context), not legacy.

| Context / object | Owns | Lifecycle / rules |
|---|---|---|
| `litenpu_device_ctx` (`litenpu_device_t`) | device, backend instance, capabilities, allocator/pool, platform hooks/mutex. | Open/close; must outlive models/contexts/sessions/BOs/in-flight work; concurrent-safe under device lock (ADR-0007). |
| `litenpu_model_ctx` (`litenpu_model_t`) | immutable package/plan/tensor descriptors, weight/constant BOs, IO metadata. | Immutable after load; shareable by N contexts/sessions; `copy_pkg_blob` true owns copied blob (needs host allocator), false borrows caller blob for model lifetime; load admission per ADR-0008. |
| `litenpu_session_ctx` (`litenpu_session_t`) | stable sugar: implicit context/runner, view bindings, shape cache, async slots, staging/BO subviews. | Owns one implicit context; destroy waits/retires in-flight work; `thread_safe` lock compatibility; new code uses `litenpu_context_t`. |
| `litenpu_context_t` (execution context) | per-execution workspace/arena, IO bindings/BO refs, in-flight/fence/error state. | N contexts concurrent-safe; same context in-order; concurrent submit returns `LITENPU_ERR_BUSY`; no explicit stream; not thread-safe (one per thread) [ADR-0007; behavior Phase 5]. |
| `litenpu_runner_ctx` (`litenpu_runner_t`, internal) | execution plan execution state, separate baked `desc_buf` and transient stream `stream_desc_buf`/storage, workspace policy. | Internal plan executor owned by context/session; baked vs stream descriptors never share ownership; caller static descriptor buffer borrowed for runner lifetime [ADR-0007]. |
| internal scheduler job slot (`litenpu_sched_job_slot_t`) | device-owned job/fence tracking slot, pinned while in flight. | Never public; orphan cleanup on timeout/cancel/reset/destroy. |
| `litenpu_backend_ops_t` | transport/mapping/submission/synchronization only. | No model/op/layout semantics; versioned vtable + explicit registry (ADR-0006). |

Rules:
- `model` immutable after load; does not mutate after contexts created.
- Session/context own execution state; `session_io` (binding boundary) is the only user tensor ↔ canonical descriptor conversion surface [planned Phase 5 with ADR-0011].
- Baked descriptors and stream descriptors have permanently separate storage/lifetime; in-flight pin/refcount and orphan policy are frozen in ADR-0007 (behavior Phase 5).
- Static memory pools are explicit allocator/pool strategies, never ad-hoc `g_static_*` access from business flow (`g_static_*`, `preferred_core`, scattered `#ifdef LITENPU_PROFILE_*`, `getenv` in `litenpu_session.c`, weak hooks in `litenpu_bo.c` remain current baseline exceptions to remove in Phase 5 per ADR-0002/0008).
- Same-context concurrency failure returns `LITENPU_ERR_BUSY`; no silent queue or global serialization lock; thread-safety matrix and target tests (`test_context_concurrency.py`) are in ADR-0007.

**Baseline note [current]**: MF-01 introduced separate `desc_buf` and `stream_desc_buf` in `driver/common/litenpu_runner.c`; Phase 0 verified static/heap/mock/kernel-relevant paths. Full context/execution plan/workspace implementation lands in Phase 5 (Phase 2 freezes contract/typedef/API shape; Phase 3A freezes plan/layout/reloc schema).

---

## 5. Compiler / Runtime Responsibility Split

**Compiler (`compiler/`) — build-time**:
- Owns ONNX parsing (`frontend_onnx.py` + `onnx_frontend/`), IR (`ir.py`), lowering/passes (`lowering.py`, `lowering_passes.py`; explicit pass pipeline + `layout_normalize` + plan builder planned: Phase 4), weight packing (`packer.py`), emulator (`emulator.py`), CLI (`cli.py`), and since Phase 2 contract modules `geometry.py`, `capabilities.py`, `diagnostics.py`.
- **Current Phase 2 contract modules [current]**: `geometry.py` exposes `GeometryRules`/`geometry_for_hw`/`validate_geometry`/W4 group rules derived from generated/common constants (including geometry edge-case fixes); `capabilities.py` exposes `FeatureBit`/`OperatorCapability`/`FUSION_REQUIREMENTS`/`required_feature_for_op`/`operator_supported` (including fused-LUT rule fixes), verified together with `test/test_capability_matrix.py` (10/10 passing); `diagnostics.py` exposes schema v1 `ExecutionClass`/`LayerDiagnostic`/`CompileDiagnostics`/`validate_diagnostics`/summaries and is aligned to ADR-0010 (derived ratios are omitted from serialized `to_dict()`/JSON and rejected by `from_dict()`; tests guard regression). These currently only expose contract APIs; lowering call sites are not yet migrated (Phase 4).
- **Phase 3A/4 targets**: freeze and implement canonical tensor/layout/quant contract, immutable tile-level `ExecutionPlan`, address-free `HWTileDesc` templates + `lp_reloc_t`, closed `lp_step_kind_t`, `engine_id`/`waits_on[]`/`access[]` conflict-derived dependencies, declarative `tile_loop{tile_count, pipe_depth, stages[]}`, `source_op_index`/`NAMES`, `hw_geometry` fingerprint, single-plan v6 package emission (`LITENPU_ERR_PLAN_COUNT` for 0/>1), v6-only package output with versioned section directory/TLV; compiler rejects unsupported geometry/capability combinations at compile time (diagnostics/`--strict-hw`); partitioners query compiler capability rules (unified rules in Phase 6); compiler never depends on runtime backends; numpy emulator + frozen golden corpus stay independent of runtime layout primitives/emitter (A-05).
- Compiler capability/geometry single-source spec (A-03): `spec/capability_geometry.json`, `tools/gen_contracts.py`, and generated artifacts (`compiler/_contract_gen.py`, `driver/include/internal/litenpu_capability_gen.h`, `driver/kernel/include/uapi/litenpu_contract_gen.h`) are present [current Phase 2] and `python3 tools/gen_contracts.py --check` exits 0; the tamper reverse test is implemented in `test/test_abi_compat.py` (`test_09`) and passes (10/10); `test/test_capability_matrix.py` passes (10/10; combined 20/20). Generator produces `common.py`/C/UAPI/boot-ROM constants with `DO NOT EDIT`, read-only RTL constant assertions, regenerate-diff `--check`, and tamper reverse test.

**Runtime (`driver/common`, backends, kernel) — execution-time**:
- Loads and validates package (current v5 baseline accepts v4–v5 until **Phase 4** switches to v6-only compiler/loader; v4/v5 then cleanly rejected with `LITENPU_ERR_BAD_ABI`, no fallback/accept fixtures; Phase 3A adds v6 schema/validator + v4/v5 clean-reject negative tests). Validates magic/ABI/section bounds/overlap/CRC/hash, `required_features` **and** `hw_geometry` fingerprint (ADR-0011), plan cardinality/dependency conflict closure/tile loop, and load-time memory admission (ADR-0008).
- **Phase 4/5 target**: pure layout primitives module (`driver/common/layout/` or equivalent) with typed deterministic side-effect-free APIs (copy_strided, pad_tail, transpose, compact_rows, quantize/dequantize, im2col/pad) shared by CPU fallback, host/mock runtime, compiler/emulator parity tests (oracle independence excludes emulator import); runtime ExecutionPlan validator/executor only patches relocs, validates/executes frozen plan mechanically, never computes tile counts/tail/stride/geometry or semantic lowering; no dynamic hook/callback; backend ops only platform transport (ADR-0006/0011).
- Current package ABI is **v5** (`LITENPU_PKG_ABI_VERSION = 5`, min supported v4 in `common.py`, `driver/include/internal/litenpu_package.h`, `software/include/litenpu_abi.h`; v4 leaves input prepack as `IO_PREPACK_NONE`). **Package ABI v6-only** is the frozen target (ADR-0010/0011/0012); implementation staging: Phase 2 keeps current v5 baseline tests/ABI/corruption tests; Phase 3A v6 schema/validator + v4/v5 clean-reject negative tests; Phase 3B deletes legacy stack (does not remove v4/v5 fetch/load acceptance yet); Phase 4 full v6 compiler+loader switch removes v4/v5 acceptance paths with end-to-end clean-reject negative tests. No v4/v5 acceptance fixtures retained in final.
- Compiler and runtime must agree on capability/geometry single source and (Phase 4 onward) plan semantics/step-kind coverage; partitioner consistency judgment is Phase 6 exit (A-09).

---

## 6. Contracts

| Contract | Producer | Consumer | Versioning | Planned / required validation (current status) |
|---|---|---|---|---|
| Public C API `driver/include/litenpu.h` | library | adapters, apps, demos | `LITENPU_DRV_VERSION 0x00040000`; reserved-field/ABI snapshot policy (ADR-0005) | **[current Phase 2]** `litenpu_linux_init()` removed from public header (internal `litenpu_linux.h`, auto-registration), reserved compat slots documented, internal headers split (`package/bo/profile/context` added), `test/c_fixtures/phase2_abi_check.c` present, public opaque `litenpu_context_t` typedef present (full API shape/thread-safety matrix frozen in ADR-0007; function declarations/behavior Phase 5). **[current Phase 2]** `test/test_abi_compat.py` (10/10) covers public header self-contained C/C++/ABI, context typedef, removed `litenpu_linux_init`/auto-registration, symbol export, internal-header composition, backend ops/profile, current v5/v4 package/corruption, and A-03 `--check`/tamper gate; `test/test_capability_matrix.py` (10/10) covers geometry/capabilities/diagnostics/spec/boundaries; combined 20/20 passing. Full context function declarations/behavior Phase 5; adapters Phase 6; final offline install/import check Phase 8. |
| Package ABI `litenpu_pkg.bin` | compiler/packer | `driver/common`, kernel/bare-metal, emulator, tools | current **v5**, v4–v5 accepted until Phase 4; target **v6-only** section directory/TLV | **[current Phase 2]** v5 baseline tests/ABI/corruption tests kept; `litenpu_package.h` split holds 64B header/layer/IO/epilogue schema + layout rule. **Phase 3A** freezes v6 schema/validator + clean-reject negative tests (no v4/v5 accept fixtures). **Phase 4** removes v4/v5 accept paths; v6-only compiler+loader with single `ExecutionPlan`, reloc, `hw_geometry` fingerprint, clean reject v4/v5/unknown with `LITENPU_ERR_BAD_ABI`. No legacy reader/fallback. |
| `CompileDiagnostics` JSON | compiler | users, tests, partitioners | schema **v1** (`SCHEMA_VERSION = 1`) | **[current Phase 2]** contract module in `compiler/diagnostics.py`; integration into lowering/packer/CLI/`--strict-hw` Phase 4. Serialized fields are counts/fields only; computed ratios (`effective_ratio`/`padded_ratio`/`padding_ratio`/`padded_to_effective_ratio`) are **derived and not serialized**; `from_dict` rejects them as unknown/computed fields (current implementation aligned; Phase 2/3A tests must guard against regression, ADR-0010). |
| `litenpu_backend_ops_t` | runtime core defines | Linux/bare-metal/mock backends | vtable ABI **v1** currently 12 pointer slots + `LITENPU_BACKEND_OPS_ABI_VERSION=1`, `LITENPU_BACKEND_OPS_PTR_FIELDS=12`, `LITENPU_BACKEND_OPS_STRUCT_SIZE`, static assert [current] | **[current Phase 2]** fixed v1 layout/kernel delegation table (`litenpu_kernel_backend_ops_t`)/centralized Linux registration; weak hooks still in `litenpu_bo.c` (baseline exception). **Frozen ADR-0006**: complete ops semantics (init/open/close, caps, alloc/free/import/export/map/unmap, range sync, submit/wait/fence/poll, cancel/reset, stats/error), explicit link-time registry, backend error namespace `-1000..-1999`, transport-only boundary; extended ops/registry/leak removal Phase 2/5; Phase 3B removes `npu_dev`/`soc`/`litex` aliases; kernel hardening Phase 7. |
| Kernel UAPI `driver/kernel/include/uapi/litenpu.h` | kernel | Linux backend | **v1** (`NPU_UAPI_ABI_VERSION=1`), fixed-width/8B-aligned structures, limits 8 cores/8 bindings/65536 descs/4096 relocs/1024 batch/4096 repeat [current] | **[current Phase 2]** header + `npu_graph.c` descriptor/BO/range validation exist. **ADR-0009 frozen**: version/query, per-struct version/size/reserved policy, 32/64-bit layout assertions, user/kernel header consistency snapshot, trust-boundary negative tests (Phase 2/7), narrow bus ops only probe/map/irq/dma/h2c-c2h/reset/cache/MSI; kernel core/bus/backend hardening + MF-22..25 Phase 7. |
| `HWFeature` / `hw_manifest.json` / `csr.csv` / capability-geometry | `common.py`, `soc/`, `targets/` | compiler, runtime, RTL read-only | feature mask + manifest (`LITENPU_FEATURE_MASK`); bits `CORE_BASE=0x00`, `POINTWISE=0x01`, `SPATIAL2D=0x02`, `TRANSFORMER=0x04`, `LOWBIT=0x08`; presets `CNN=0x03`, `SEQ_TF=0x05`, `VIT=0x07`, `FULL=0x0F` | **[current Phase 2]** `compiler/geometry.py`/`capabilities.py`/`diagnostics.py` exist; `spec/capability_geometry.json` + `tools/gen_contracts.py` + generated `compiler/_contract_gen.py`/`driver/include/internal/litenpu_capability_gen.h`/`driver/kernel/include/uapi/litenpu_contract_gen.h` exist and `--check` passes; package `required_features` check + `hw_geometry` comparison (Phase 4). **[current Phase 2]** tamper reverse test (`test/test_abi_compat.py::test_09`) and capability/spec/contract tests (`test/test_capability_matrix.py`) are present and green (20/20 combined); geometry/capabilities query/validate only; RTL constants read-only assertions (no RTL edits). Deferred Phase 3A/4 work: v6 schema/validator + clean-reject negatives, v6-only compiler/loader switch. |
| Descriptor / CSR / stream | RTL + software | RTL, compiler, runtime | HW ABI **v3** (`LITENPU_HW_ABI_VERSION = 3`, legacy alias `LITENPU_ABI_VERSION` for CSR/caps only), `CAPS0[31:24]` | Frozen RTL contract (ADR-0001); package `hw_geometry` fingerprint (TILE_M/N/K, SIMD_K, LANES_N, DMA_BUS_WIDTH, ONCHIP_ARENA_BYTES + hash) compared field-by-field at load -> `LITENPU_ERR_HW_CAPS_MISMATCH` alongside `required_features` (Phase 4/5); emulator/C/mock/single-sample xsim 0-ULP; board verification only Phase 8 `V-HW-FINAL`. |
| Job scheduler ABI | legacy software | legacy LXSL runtime/tools | `LITENPU_JOB_ABI_VERSION = 2` (legacy until removal) | **[current tree still contains until Phase 3B]** deleted with legacy LXSL/scheduler/old headers/v2 job ABI per ADR-0012; no production target contract after Phase 3B; clean-reject tests for v4/v5 package negatives remain Phase 3A/4. |
| Legacy LXSL protocol/headers | legacy software | legacy firmware/deploy/bench | LXSL wire protocol/`software/include/litenpu_runtime.h`/`litenpu_scheduler.h` | **[planned: Phase 3B deletion]** Legacy LXSL/`software/src`/helpers/old headers/URI aliases/harness paths hard-deleted; `software/pcie_boot_rom/` + `software/include/litenpu_abi.h`/`litenpu_hal.h` retained. |

Current tree at Phase 2 checkpoint: public `litenpu_linux_init()` declaration is removed from `litenpu.h` (internal symbol retained for binary compatibility/auto-registration); `litenpu_context.h` is contract-only documentation header; public opaque `litenpu_context_t` typedef is present in `litenpu.h` (full API shape/thread-safety matrix frozen in ADR-0007; no public context functions yet; declarations/behavior Phase 5); A-03 `spec/capability_geometry.json` + `tools/gen_contracts.py` + generated headers are present and `--check` passes; `compiler/diagnostics.py` omits derived ratios from serialized output and rejects them in `from_dict()` (tests guard regression); compiler capability/geometry contract modules include fused-LUT + geometry edge fixes. Phase 2 contract suites are present and green: `test/test_abi_compat.py` (10/10: public header C/C++/ABI, context typedef, removed `litenpu_linux_init`/auto-registration, symbol export, internal-header composition, backend/profile, current v5/v4 package/corruption, A-03 `--check`/tamper gate) and `test/test_capability_matrix.py` (10/10: geometry/capabilities/diagnostics/spec/boundaries), combined 20/20 passing. Remaining work is Phase 3A v6 schema/validator + clean-reject negatives, Phase 4 v6-only switch, Phase 5 context behavior/runtime, Phase 6 adapters, Phase 7 kernel/back-end hardening, and Phase 8 final offline install/hardware gates.

---

## 7. RTL Freeze Boundary

Frozen for the entire software refactor (see `doc/adr/0001-rtl-freeze-boundary.md`):
- `core/` gateware, including TileEngine engines (`engine.py`, `pe.py`, `accum.py`, `epilogue.py`, `buffers.py`, `zp_comp.py`, `unpack.py`, `pointwise.py`, `dma_ops.py`, `spatial2d.py`, `transpose.py`, `norm_reduce.py`, `subengine.py`) and `cmd_ring.py`;
- `soc/integration.py` and LiteNPUCore integration;
- CommandRing descriptor layout and dispatch semantics;
- CSR address/field layout (`core/csr_defs.py`, generated `csr.csv`, register contract consumed by `driver/include/internal/litenpu_hw_regs.h`).

Any change requires explicit user approval and single-sample directed xsim plus Phase 8 hardware verification record. Software-side work for RTL+software MFs (`MF-04/05/06/08/09/10/12/13`) is limited to diagnostics, metadata, capability expression, and handoff documentation; no RTL enabler is implemented in this refactor.

---

## 8. Runtime Build Profiles

The runtime core is OS-free C99 source compiled under two profiles (ADR-0002); host test/mock is an explicit opt-in build:

| Profile | Properties | Consumers / timing |
|---|---|---|
| **Bare-metal / static** | Freestanding; no POSIX/Linux headers, no `malloc`/`free`/`getenv`, no dynamic locks, single-thread; explicit static pool/allocator configuration (`litenpu_pool_cfg_t`); direct CSR/MMIO/DMA and cache/IRQ/wait; canonical URI `baremetal://` (aliases `soc://`/`litex://` accepted in current tree until Phase 3B deletion) on single `backend_baremetal.c` ops table | `driver/common` freestanding config (`driver/sources.mk` shared manifest) + `driver/backends/backend_baremetal.c` + `demo/baremetal/main.c`; kernel shares only minimal freestanding subset (`litenpu_bo.c`, `litenpu_scheduler.c`) |
| **Hosted / Linux** | Same OS-free runtime core source; allocator, mutex, clock, wait, IRQ services injected through explicit hooks (e.g. `litenpu_platform_hooks_t` shape: `user_ctx`, host alloc/free, mutex init/lock/unlock/destroy); backend/platform layer supplies real implementations; default production build includes only `backend_npu_dev.c` + Linux platform glue (no legacy UIO/PCIe, no mock) | `driver/common` + `driver/backends/backend_npu_dev.c` + Linux platform helpers (`linux_platform.c`, `linux_backends_init.c`, `linux_file_io.c`) on PCIe and RISC-V Linux; canonical `npu://` (plus current-tree `npu_dev://` alias until Phase 3B deletion)/`npu://<index/BDF>`; `litenpu_linux_init()` internal + auto-registration |
| **Host test / mock (opt-in)** | Same runtime core built explicitly for host tests/profiling with `backend_mock.c` + `mock_tile_exec.c`; not part of default production library; `mock://` registered only in opt-in builds (`LITENPU_ENABLE_MOCK_BACKEND=1`, ADR-0004) | Host C tests, profiling probes, adapter host tests; `LITENPU_ALLOW_MOCK_FALLBACK` test-only |

Build source manifest [current]: `driver/sources.mk` is consumed by `driver/Makefile`, `demo/baremetal/Makefile`, and `driver/kernel/Makefile`; it selects Linux production backend (`backend_npu_dev.c` + Linux platform glue), keeps `backend_baremetal.c`, exposes mock only under explicit opt-in, and excludes removed legacy backends. Packaging: `setup.py` includes `litenpu.driver` `sources.mk`, does not package `test/baremetal_lxsl`/legacy firmware sources; currently still packages `litenpu.deploy` including `deploy/legacy_lxsl.py` until Phase 3B hard-deletion removes it (ADR-0012).

Current leakage to remove in Phase 5 (details ADR-0002/0008; no new leaks):
- `getenv()` under `#if defined(__linux__)` in `driver/common/litenpu_session.c` (`LITENPU_DEVICE_URI`, `LITENPU_ALLOW_MOCK_FALLBACK`);
- weak-symbol backend/platform hook declarations and `LITENPU_LINK_LINUX_BACKENDS` gating in `driver/common/litenpu_bo.c` (migration to explicit link-time registry/backend ops, ADR-0006);
- `g_static_*`/`preferred_core` hidden globals and scattered `LITENPU_PROFILE_*` business logic;
- `litenpu_linux_init()` public exposure was already removed in Phase 2 (internal declaration `driver/include/internal/litenpu_linux.h`, symbol retained + auto-registration); public `litenpu_device_cfg_t` still carries reserved ABI-compat slots for pools/hooks, initialized by default helper, not to be used directly.

---

## 9. Legacy LXSL Hard-Removal Policy

Governed by ADR-0012 (revises ADR-0003/0004); details in `doc/COMPATIBILITY.md` Section 4.

- **Current tree (Phase 2 checkpoint) [current]**: legacy LXSL assets still exist until Phase 3B — `firmware/legacy_lxsl/` (`main.c`, `linker.ld`, `Makefile`), `deploy/legacy_lxsl.py`, `software/src/` (old `litenpu_scheduler.c`, `litenpu_hw_dispatch.c`, `litenpu_ops_cpu.c`, `litenpu_runtime.c`, `litenpu_loader.c`, `litenpu_hal_sw.c`, `litenpu_hal_litex.c`), `software/include/litenpu_runtime.h` / `litenpu_scheduler.h`, `software/__init__.py` deprecated helpers, and LXSL client/parser/firmware paths in `deploy/`, `bench/`, `test/harness/` (`c_sw`/`migen_sim`/`xsim`/`fpga` legacy tiers). Legacy URI aliases `npu_dev://`, `soc://`, `litex://` are still accepted in current tree until Phase 3B. Production packaging is already decoupled from `firmware/legacy_lxsl/firmware/` sources; `software/pcie_boot_rom/` and required headers are production assets retained.
- **Planned Phase 3B (hard cutover, no backward compatibility)**: delete all legacy LXSL scheduler/firmware/helper/`LXSLClient`/framed serial scheduler parser/transport, old job scheduler ABI v2, `software/src/`, deprecated `software/__init__.py` helpers, `software/include/litenpu_runtime.h` + `litenpu_scheduler.h`, legacy URI aliases `npu_dev://`/`soc://`/`litex://`, and migrate or remove legacy `c_sw`/`migen_sim`/`xsim`/`fpga` harness paths to new plan/runtime/mock/emulator (`mockplan` or registered equivalent) or documented removal. No `--legacy-lxsl`, no transitional shim/alias. Preserve `software/pcie_boot_rom/` + `software/include/litenpu_abi.h`/`litenpu_hal.h`; relocation of boot ROM requires separate ADR (Phase 8 latest).
- **Phase 3B pre-gates (per accepted decision E-01, no board testing before Phase 8)**: Phase 3A exit green; R1 minimal vertical slice (`--tiers ir,emulator,mockplan` 0-ULP vs numpy oracle, no `software/src` link/runtime layout reuse) green; R2-SIM simulation-based production-path smoke green (host/simulation 0-ULP, no board dependency, replaces original R2 board smoke gate); deletion PR includes post-deletion R1/R2-SIM rerun logs (A-07). Board-level smoke/verification occurs **only in Phase 8 `V-HW-FINAL`**.
- **Rollback**: Phase 3A is additive/revertible; Phase 3B is not independently revertible — rollback requires reverting the deletion commit and re-running R1 + R2-SIM.
- **Phase 4 package ABI note**: v4/v5 package acceptance paths are not removed in Phase 3B; they are removed in Phase 4 with full v6-only compiler+loader and clean-reject negative tests (ADR-0010/0012, E-02). Current package v5 accepts v4/v5 only as baseline until that switch; target remains v6-only by end before final Phase 8 verification.
- Legacy debug Linux backends `backend_linux_uio.c` / `backend_pcie.c` (`uio://`/`linux_uio://`/`devmem://`/`pcie://`/`pcie_linux://`) remain **deleted** from Phase 1 per ADR-0004 (not optional, no legacy switch).

---

## 10. Documentation Tracking Policy

See `doc/adr/0003-docs-and-legacy-tracking.md` (revised by ADR-0012).

- Authoritative documentation lives under `doc/`: `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/0000-template.md` and accepted ADRs `0001`–`0012`, and `doc/20261216_litenpu_software_refactor_execution_plan.md`.
- `.gitignore` uses scoped rules: `doc/*` is ignored with explicit negations for `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/`, `doc/adr/**`, and `doc/20261216_litenpu_software_refactor_execution_plan.md` [current]. Phase 2 restored the tracked docs from Git (no unintended deletions), landed ADR 0005–0012, and updated `.gitignore` with local harness config `opencode.json` (ignored, not tracked). Older date-stamped `doc/*` notes remain ignored locally (historical, non-normative). Git cannot re-include files beneath a fully ignored parent directory, so ignore rules stay scoped.
- **Phase 2 docs exit gate**: `doc/adr/0005-*.md` … `0012-*.md` all exist on disk and `git status --porcelain doc/` shows no unintended deleted/modified tracked authoritative docs (tracked doc changes committed/staged by ORCH as appropriate; plan itself preserved). Legacy/old-phase contradictions are superseded by explicit ADR/E-clarification notes.
- Date-stamped reports (`doc/2026*_*.md`) are historical reference/archive material, not normative; new durable decisions require a short ADR. Old reports are archived/indexed [planned: Phase 8].
- Docs and scripts use repository-relative paths and environment variables only; no absolute filesystem paths.

---

## 11. Verification Discipline

- **Simulation tiers**: harness tiers are currently `ir`, `emulator`, `c_sw`, `migen_sim`, `xsim`, `fpga` (`test/harness/pipeline.py`); mock backend (`mock://`, opt-in test/bench build only, ADR-0004) is exercised by host C tests/profiling probes, not as a harness tier yet [current]. There are no mandatory tiers beyond explicit selection. `c_sw`/`migen_sim`/`xsim` and `fpga` currently depend on legacy `software/src`/isolated LXSL firmware; Phase 3B migrates them to new plan/runtime/mock/emulator (`mockplan` suggested name) or removes them, leaving `fpga` tier only for production `npu://`/`baremetal://` paths in Phase 8.
- **Board-level testing policy [accepted decision E-01]**: **no board tests before Phase 8 final verification**; Phase 0–7 use simulation/host tests only (canonical unittest, emulator/C/mock/plan runtime, single-sample directed xsim if toolchain available). `V-HW-FINAL` in Phase 8 is the sole board-level validation stage (`--load` volatile SRAM only; no `--flash` unless explicitly requested).
- **Forbidden**: large/multi-sample Python `migen.sim` sweeps and `--tiers all` (which expands to include `migen_sim`). RTL evidence uses single-sample directed `xsim` (Vivado toolchain required); missing Vivado/RISC-V GCC/ORT libraries/platform modules cause skip/`INCOMPLETE`/`BLOCKED`, never PASS; every skip must be reviewed. `test/model_matrix/run_matrix.py` excludes `migen_sim` and caps `xsim` to one sample per row [current].
- **Required future gates**: Phase 2 exit A-03 `tools/gen_contracts.py --check` + tamper test (green; `test_abi_compat.py` 10/10 + `test_capability_matrix.py` 10/10), public header/ABI tests (green), docs gate; Phase 3A R1 vertical slice (`--tiers ir,emulator,mockplan`), oracle independence/golden corpus, plan/layout/reloc/cardinality/schedule/tile-loop/geometry-fingerprint/step-kind tests, plan budget; Phase 3B legacy cleanup + R1/R2-SIM reruns; Phase 4 v6-only compiler/loader + v4/v5 clean-reject; Phase 5 context concurrency/plan executor/MF tests; Phase 6 adapter tests; Phase 7 kernel/backend tests; Phase 8 final static/sim/hardware gates.
- **Artifacts & paths**: all outputs go under relative `build/` (e.g., `build/refactor/baseline/`, `build/refactor/verify/Pn/...`), never in source trees; never commit generated `.onnx`, `.bin`, logs, or Vivado artifacts. `python3 tools/capture_baseline.py` deterministically writes `build/refactor/baseline/baseline.json` and `build/refactor/baseline/structural_baseline.json` (old `test/profiling/reports/` files are historical, not the Phase 0 baseline) [current]. Use existing env vars (`LITENPU_BUILD_DIR`, `LITEX_ENV_VIVADO`, `XILINX_VIVADO`, `CC`, `CXX`, `PYTHON_BIN`, `UART_PORT`, `UART_BAUD`, etc.), `env.sh`, and `shutil.which`; no new hardcoded device/system/workspace paths. Phase 1 removed absolute-path device-node literals from docs/comments/help; remaining fixed runtime defaults are addressed in Phase 7/8 under narrow baseline exceptions.
- **Correctness gates**: Phase 2 keeps current v5 baseline/ABI/corruption tests; 0-ULP against independent numpy emulator/frozen golden corpus and `GoldenTileEmulator`; package/ABI/capability/plan contract tests; architecture boundary lint (`non_baselined=0`); structural performance metrics before timing metrics; repeated-run/batch/context isolation tests. Independent `V-STATIC-Pn` and `V-SIM-Pn` verification; `V-HW-FINAL` only Phase 8.
- **Hardware safety**: volatile SRAM loading (`--load`) only unless flash writing is explicitly requested; hardware access strictly serial; record commit, bitstream, hw_manifest, model/shape, env vars, and results for Phase 8.

---

## 12. Production vs Test vs Legacy Paths

| Category | Paths | Status / notes |
|---|---|---|
| **Production runtime & toolchain** | `driver/include/litenpu.h`, `driver/include/internal/*` (`package.h`, `bo.h`, `profile.h`, `context.h`, `backend.h`, etc.), `driver/common/*`, `driver/backends/backend_npu_dev.c`, `linux_platform.c`, `linux_backends_init.c`, `linux_file_io.c`, `driver/backends/backend_baremetal.c`, `driver/kernel/{core,bus,include}/*`, `driver/tools/litenpu_diag.c`, `driver/sources.mk`, `compiler/*` (incl. Phase 2 `geometry.py`, `capabilities.py`, `diagnostics.py`), `adapters/onnxruntime/*`, `adapters/executorch/*`, `demo/baremetal/main.c` + build/linker support, `demo/pcie_linux/*`, `demo/riscv_linux/*`, `demo/zynq_linux/*`, `demo/app_common/*`, `software/pcie_boot_rom/*` + required `software/include/litenpu_abi.h`/`litenpu_hal.h` | Default Linux production library includes only `backend_npu_dev.c` + Linux platform glue; legacy UIO/PCIe backends and mock excluded from default builds (Phase 1 `driver/sources.mk`). Compiler is build-time only. Kernel compiles minimal shared common subset only. `software/pcie_boot_rom/` is production, not legacy; directory relocation requires separate ADR (Phase 8 latest). |
| **Frozen hardware / SoC** | `core/*`, `soc/integration.py`, `soc/*`, `frontend/dma.py` (TensorDMA), `targets/*` | RTL freeze per ADR-0001; targets consume/produce via `--output-dir` (`csr.csv`, `hw_manifest.json`) only; no imports from compiler/deploy/bench/test/driver. |
| **Deployment & benchmark tooling** | `deploy/build_hw.py`, `deploy/bundle.py`, `deploy/transport.py`, `deploy/pcie_reload.sh`, `bench/*`, and (current legacy until Phase 3B) `deploy/legacy_lxsl.py` | Not production runtime dependencies; must not be imported by production. Current transitional LXSL firmware/client paths still exist until Phase 3B hard deletion; Phase 3B migrates or removes LXSL deploy/bench paths; final Phase 8 documentation/cleanup. |
| **Tests & verification** | `test/test_*.py`, `test/harness/*`, `test/model_matrix/*`, `test/profiling/*` (reusable profiler; old family reports stale), `test/c_fixtures/*` (incl. `phase2_abi_check.c`), `test/pkg_compiler/*`, `test/onnx_models/*` (including tracked baseline metadata `manifest.json`), `test/stage/*` (ignored scratch) | Canonical `python3 -m unittest discover -s test -v` plus explicit harness/model-matrix invocations; never imported by production. Phase 0 baselines generated under `build/refactor/baseline/` by `tools/capture_baseline.py`/`tools/capture_structural_baseline.py` [current]; generated artifacts ignored. Harness `c_sw`/`migen_sim`/`xsim`/`fpga` legacy `software/src`/LXSL dependencies remain transitional until Phase 3B migration/removal; final `fpga` tier is Phase 8 production path only. |
| **Optional / test-only backends** | `driver/backends/backend_mock.c`, `driver/backends/mock_tile_exec.c` | Host test/bench backend only, opt-in at build time (`LITENPU_ENABLE_MOCK_BACKEND=1`); excluded from default production library and `mock://` registration unless opted in [current per ADR-0004]. |
| **Legacy / to be deleted [current present]** | `firmware/legacy_lxsl/firmware/*`, `deploy/legacy_lxsl.py`, `software/src/*`, `software/include/litenpu_runtime.h`, `software/include/litenpu_scheduler.h`, deprecated `software/__init__.py` helpers, LXSL client/firmware references in deploy/bench/harness, legacy URI aliases `npu_dev://`/`soc://`/`litex://`, legacy `c_sw`/`migen_sim`/`xsim`/`fpga` LXSL/`software/src` paths | **Scheduled for hard deletion in Phase 3B** (ADR-0012; no backward-compat shim/`--legacy-lxsl`; pre-gates R1 + R2-SIM simulation production-path smoke, no board tests before Phase 8). `software/pcie_boot_rom/` and required `litenpu_abi.h`/`litenpu_hal.h` are **not** legacy and are retained. Setup currently still packages `deploy/legacy_lxsl.py` via `litenpu.deploy`; Phase 3B stops packaging legacy. |
| **Removed in Phase 1 (not in tree)** | `driver/backends/backend_linux_uio.c` (`uio://`, `linux_uio://`, `devmem://`), `driver/backends/backend_pcie.c` (`pcie://`, `pcie_linux://`), their registrations, build entries, weak hooks, and source-level help/probe entries | Deleted per ADR-0004; references in tests, profiling, docs, and help cleaned in Phase 1. Migrate to kernel driver + `npu://`; rollback only by reverting that change set. |
| **Planned deliverables (Phase 3A/4/5; not current)** | `driver/include/internal/litenpu_plan.h`/layout/reloc headers, `driver/common/layout/`, plan builder/loader/validator/executor, v6 section parser/emitter, `test_reloc_contract.py`, `test_plan_cardinality.py`, `test_plan_schedule.py`, `test_tile_pipeline.py`, `test_hw_geometry_fingerprint.py`, `test_step_kind_coverage.py`, `test_oracle_independence.py`, `test_golden_corpus.py`, `test_context_concurrency.py`, `tools/plan_budget.py` | Target deliverables per execution plan Phases 3A/4/5; do not treat as present until landed and verified by phase gates. Current Phase 2 deliverables already present and green: `spec/` + `tools/gen_contracts.py` + generated headers + `litenpu_context_t` typedef + `test/test_abi_compat.py` (10/10) + `test/test_capability_matrix.py` (10/10). |
