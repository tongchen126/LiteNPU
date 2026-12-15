# LiteNPU Architecture

- **Date**: 2026-12-16
- **Status**: Authoritative architecture entry point for layer boundaries, ownership, and contracts (Phase 0 baseline; Phase 1 structural/backend/cleanup update).
- **Source plans**:
  - `doc/20261215_litenpu_software_refactor_plan.md`
  - `doc/20261215_litenpu_software_stack_topology.md`
  - `doc/20261216_litenpu_software_refactor_execution_plan.md`
  - `doc/adr/0004-backend-uri-policy.md`, `doc/COMPATIBILITY.md`
- **Legend**: **[current]** exists in the repository at this baseline; **[planned: Phase N]** is a target contract from the refactor plan, not yet implemented. Phase numbers refer to `doc/20261216_litenpu_software_refactor_execution_plan.md`.

---

## 1. System Scope & Layer Model

LiteNPU compiles quantized ONNX models into a dynamic model package (`litenpu_pkg.bin`) executed by a fixed FPGA tile engine. The same runtime source serves Linux (PCIe and RISC-V Linux via the `npu://` kernel backend) and bare-metal (`demo/baremetal/main.c` via `backend_baremetal.c`).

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
| L2  Runtime Core (driver/common)          [current monolithic; split planned: Phase 4]            |
|     session | runner | BO | scheduler | cmd_builder | weight_pack | CPU fallback | diag           |
|     OS-free core; platform services via injected hooks (see Section 8 / ADR 0002)                  |
+---------------------------+---------------------------------------------------+-------------------+
                            | Linux (PCIe + RISC-V)                             | Bare-metal
                            v                                                   v
+-------------------------------------------------------+   +---------------------------------------+
| L3a Linux Backend / Platform                          |   | L3b Bare-metal Backend               |
|     backend_npu_dev.c (`npu://`, `npu_dev://`,        |   |     backend_baremetal.c               |
|       `npu://<index/BDF>`) — sole Linux production    |   |     (`baremetal://`; aliases         |
|     linux_platform.c / linux_backends_init.c /        |   |       `soc://`, `litex://`)           |
|     linux_file_io.c                                   |   |     direct CSR/MMIO/DMA, cache sync,  |
|     (legacy uio/pcie backends removed, ADR 0004)      |   |     IRQ/wait, static pool             |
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
| L4  RTL / FPGA Hardware (FROZEN during software refactor, see ADR 0001)                           |
|     core/ engines + TileEngine + CommandRing + CSR map + IRQ + DMA + soc/integration.py           |
|     SoC shells: PCIe DMA/MSI + VRAM + Boot ROM | VexRiscv + PLIC + DDR | bare-metal feeder       |
+---------------------------------------------------------------------------------------------------+

Independent build-time toolchain (not part of target runtime):
+---------------------------------------------------------------------------------------------------+
| Compiler / Packer (compiler/)                                                                     |
|   ONNX frontend -> IR -> lowering/passes -> litenpu_pkg.bin + [planned] CompileDiagnostics JSON   |
|   Adapter partitioners query compiler capability rules at build time; runtime never calls compiler|
+---------------------------------------------------------------------------------------------------+
```

**Current entry points [current]**:
- Linux production runtime: `driver/backends/backend_npu_dev.c` (`npu://`/`npu_dev://`, plus `npu://<index>` / `npu://<BDF>`), the **sole Linux production backend** (ADR 0004), linked with `driver/common` and Linux platform helpers. The legacy `backend_linux_uio.c` (`uio://`/`linux_uio://`/`devmem://`) and `backend_pcie.c` (`pcie://`/`pcie_linux://`) source files, registrations, build entries, source-level help/probe entries, tests, profiling references, and documentation references are removed/cleaned in Phase 1.
- Bare-metal runtime: `driver/common` + `driver/backends/backend_baremetal.c`, entered from `demo/baremetal/main.c`; canonical URI `baremetal://` with aliases `soc://`/`litex://` converging on the same backend; it does not use the Linux kernel driver or LXSL.
- Linux kernel driver: `driver/kernel/core/*` plus `driver/kernel/bus/{npu_platform.c,npu_pci.c}`; it shares only `driver/common/litenpu_bo.c` and `driver/common/litenpu_scheduler.c` (it does not compile runner/session).
- Host test backend only: `driver/backends/backend_mock.c` + `driver/backends/mock_tile_exec.c` (`mock://`), opt-in at build time; excluded from the default production library and registrations.

---

## 2. Dependency Rules

Allowed dependency direction (enforced by review plus `tools/check_layers.py` / boundary tests [current]):

```text
adapters runtime  --> public litenpu.h --> driver/common --> backend_ops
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
| `driver/common` | public/internal headers, `litenpu_backend.h`, injected hooks | POSIX/Linux headers, `malloc`/`free`, `getenv`, weak symbols, kernel UAPI, compiler, adapters, targets [bare-metal profile rules, ADR 0002] |
| `driver/backends/linux_*` | public/internal headers, `litenpu_backend.h`, explicit Linux headers | compiler, adapters, kernel private internals |
| `driver/backends/backend_npu_dev.c` | public/internal headers, `litenpu_backend.h`, Linux platform helpers, kernel UAPI | compiler, adapters, kernel private internals, removed legacy UIO/PCIe backends |
| `driver/backends/backend_baremetal.c` | public/internal headers, `litenpu_backend.h`, generated CSR constants | POSIX/Linux headers, kernel UAPI, compiler, adapters |
| `driver/backends/backend_mock.c`, `mock_tile_exec.c` | public/internal headers, `litenpu_backend.h`, host C library (test/bench opt-in builds only) | default production builds; POSIX/MMIO production assumptions |
| `driver/kernel/core` | kernel internal APIs, UAPI, minimal shared common contract, bus ops | userspace backend sources, runners/session, compiler, adapters, libc `malloc`/`stdio` |
| `driver/kernel/bus/*` | kernel core interfaces, platform/PCIe APIs | `driver/common` runner/session, compiler, adapters |
| `compiler/` | Python stdlib/numpy/onnx, shared spec/constants, IR | runtime C sources, driver backends, adapter runtime |
| `core/` RTL | descriptor/CSR/stream contract, generated constants | model names, ONNX semantics, adapter logic (frozen, ADR 0001) |
| `targets/` | LiteX/board/IP | compiler, deploy, bench, test, driver imports |
| `deploy/`, `bench/`, `test/` | public CLI/API, built artifacts | imports of `targets/`; production code must never import them |

Additional rules:
- Architecture lint [current]: `tools/check_layers.py` and `test/test_architecture_boundaries.py` enforce Python import boundaries (including `targets/` import rules for `compiler/`, `deploy/`, `bench/`, `test/`, `driver/`, `adapters/`), C include boundaries for adapters (`litenpu.h` + adapter-local/framework headers only), `driver/common` (freestanding POSIX/API checks plus adapter/kernel-UAPI/backend/compiler includes, weak attributes, and `LITENPU_LINK_LINUX_BACKENDS`/`LITENPU_PROFILE_*`/`__linux__` guards), `driver/kernel/core` and `driver/kernel/bus` (no user-space backend/common runner/session/compiler/adapter includes), production legacy `firmware/legacy_lxsl`/`software/src`/LXSL reference detection, source-list duplication reporting, and a generalized slash-prefixed absolute-path guard. Known existing exceptions are recorded narrowly by rule + repo-relative path + symbol in `tools/architecture_baseline.json`; Phase 1 pruned stale entries for deleted backends/legacy source lists and retains only live narrow exceptions for later phases. `test/test_perf_structures.py` checks guardrail liveness and ABI/structural invariants.
- Structural performance baseline [current]: `tools/capture_baseline.py` (with `tools/capture_structural_baseline.py`) emits deterministic ABI/package/LOC/architecture and per-model/per-family structural metrics (`pure_hw_single_seg`, steps, HW submissions, CPU/hybrid fallback, copy passes/bytes, static BO bytes/calls, footprint/padding) into `build/refactor/baseline/{baseline,structural_baseline}.json`; compile-only, no `migen.sim`, no timestamps/absolute paths. Generated artifacts are ignored and reproducible.
- Single build source manifest [Phase 1]: `driver/sources.mk` is the shared manifest consumed by `driver/Makefile`, `demo/baremetal/Makefile`, and `driver/kernel/Makefile` for common/backend/kernel shared source lists and included in `setup.py` `litenpu.driver` package data; default production Linux selection is `backend_npu_dev.c` + Linux platform glue, mock backend is opt-in test/bench only, and removed legacy backends are excluded from the manifest. `driver/Makefile` uses per-mode object directories (`obj`/`obj_mock`) and a mode stamp so toggling `LITENPU_ENABLE_MOCK_BACKEND` in the same `OUT_DIR` without `clean` relinks matching static/shared libraries. Tests/profiling helpers keep explicit test-only lists where needed.
- Backend URI policy [current, ADR 0004]: Linux production supports only `npu://`, `npu_dev://`, `npu://<index/BDF>` (`backend_npu_dev.c`); bare-metal supports `baremetal://` with aliases `soc://`/`litex://` (`backend_baremetal.c`); `mock://` is host test/bench-only and opt-in at build time; legacy Linux `uio://`/`linux_uio://`/`devmem://` and `pcie://`/`pcie_linux://` backends are deleted.
- Public headers are self-contained and only `driver/include/litenpu.h` is installed; internal headers are not installed [planned: Phase 2].
- One PR does one kind of change; relocation PRs do not change behavior; ABI changes are separate PRs.

---

## 3. Module Ownership

Ownership means responsibility for keeping the boundary and contract intact (roles from the execution plan).

| Module / surface | Owner role | Responsibility and primary paths |
|---|---|---|
| Architecture, ADRs, public/internal header contracts, ABI/package/capability/UAPI specs | `IMP-ARCH` | `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/adr/`, `driver/include/litenpu.h`, `driver/include/internal/` |
| Build manifests, packaging, directory/legacy/docs hygiene, path discipline | `IMP-BUILD` | `driver/sources.mk`, Makefiles, `setup.py`, `.gitignore`, `firmware/legacy_lxsl/` + `deploy/legacy_lxsl.py` isolation, offline install checks |
| Compiler frontend, pass pipeline, geometry/capabilities, diagnostics, packer | `IMP-COMP` | `compiler/` |
| Runtime core | `IMP-RT` | `driver/common/` and internal runtime headers (with `IMP-ARCH` for contracts) |
| ONNX Runtime / ExecuTorch runtime adapters and partitioners | `IMP-ADP` | `adapters/onnxruntime/`, `adapters/executorch/` |
| Linux backend, kernel core/bus, UAPI, bare-metal backend/main, Boot ROM compatibility | `IMP-PLAT` | `driver/backends/`, `driver/kernel/`, `demo/baremetal/main.c`, `software/pcie_boot_rom/` integration |
| Guardrails, harness, tests, profiling/CI, baselines | `IMP-TEST` | `test/`, `tools/` guardrail scripts, `bench/` tooling, `test/profiling/` |
| Phase orchestration and independent verification routing | `ORCH`, `V-STATIC-Pn`, `V-SIM-Pn`, `V-HW-FINAL` | Read-only verification; defects routed back to implementers |

---

## 4. State Ownership Model

Target context model [planned: contract Phase 2, implementation Phase 4]. The public API currently exposes opaque `litenpu_device_t`, `litenpu_bo_t`, `litenpu_model_t`, `litenpu_session_t`, and `litenpu_delegate_t` handles [current]; explicit `runner`/`slot` contexts are internal targets.

| Context | Owns | Lifecycle / notes |
|---|---|---|
| `litenpu_device_ctx` | device, backend instance, capabilities, allocator/pool, clock/wait/IRQ hooks, diagnostics | Open/close; explicit platform hooks (ADR 0002) |
| `litenpu_model_ctx` | immutable package, layer plan, weight/constant BOs, IO metadata | Immutable after load; shared across sessions |
| `litenpu_session_ctx` | view bindings, layout/IO/quant policy, fallback policy, async state | Does not directly mutate runner temporary buffers |
| `litenpu_runner_ctx` | execution plan, **separate** baked descriptor storage and stream descriptor storage, workspace policy | Baked vs stream descriptors never share ownership |
| `litenpu_slot_ctx` | per-call/batch workspace arena/BO, step cursor, fence, stats | Per-slot state provides concurrency isolation without one global lock [planned] |
| `litenpu_backend_ops_t` | transport/mapping/submission/synchronization only | Holds no upper-layer plan logic |

Rules:
- `model` is immutable after load.
- `session` does not directly modify `runner` temporary execution buffers.
- Baked descriptors and stream descriptors have permanently separate storage and lifetime; in-flight pin/refcount, timeout/cancel/reset orphan policy are frozen in Phase 2.
- Static memory pools are an explicit allocator/pool strategy, never ad-hoc `g_static_*` access from business flow (`g_static_*`, `preferred_core`, scattered `#ifdef LITENPU_PROFILE_*` to be removed in Phase 4).
- Same-session concurrency semantics, slot limits, and lock scope are documented and tested; concurrency safety relies on per-slot state rather than one big lock.

**Baseline note [current]**: MF-01 introduced separate `desc_buf` and `stream_desc_buf` in `driver/common/litenpu_runner.c`; Phase 0 verifies all static/heap/mock/kernel-relevant paths. Full context ownership and per-slot state land in Phase 4 (MF-14/15/16/17).

---

## 5. Compiler / Runtime Responsibility Split

**Compiler (`compiler/`) — build-time**:
- Owns ONNX parsing (`frontend_onnx.py` + `onnx_frontend/`), IR (`ir.py`), lowering/passes (`lowering.py`, `lowering_passes.py`; explicit pass pipeline planned: Phase 3), weight packing (`packer.py`), emulator (`emulator.py`), CLI (`cli.py`).
- Freezes model semantics, quantization, layout/padding, weight/arena plans, and IO prepack metadata into the package and `CompileDiagnostics` JSON [planned: Phase 2/3].
- Emits clear compile-time errors/diagnostics for unsupported geometry/capabilities instead of leaving failures to runtime [planned: Phase 3].
- Partitioner adapters query compiler capability rules; compiler never depends on runtime backends.

**Runtime (`driver/common`, backends, kernel) — execution-time**:
- Loads and validates the package (magic, ABI range, CRC, required features/hardware caps), binds IO/BOs, builds execution steps/tiles from frozen metadata, manages descriptors, submits/synchronizes, and executes CPU fallbacks when allowed.
- Does not re-derive geometry/layout rules or call compiler code. Runtime behavior is driven by package metadata and device capabilities.
- Compiler and partitioner must agree with runtime on `pure_hw_single_seg`, steps, and fallback decisions via shared capability rules and contract tests [planned: Phase 2/3].

Current package ABI is **v5** (`LITENPU_PKG_ABI_VERSION = 5`, minimum supported v4 in `common.py` and `driver/include/internal/litenpu_hw_regs.h`; v4 leaves input prepack as `IO_PREPACK_NONE`). **Package ABI v6** (constant footer / MF-03) is [planned: Phase 3] and not implemented; an untracked experimental MF-03 test is outside canonical discover pending that work.

---

## 6. Contracts

| Contract | Producer | Consumer | Versioning | Planned / required validation |
|---|---|---|---|---|
| Public C API `driver/include/litenpu.h` | library | adapters, apps, demos | ABI snapshot + version policy | Public header self-contained compile tests, ABI layout tests; remove `litenpu_linux_init()` and reserved hooks/pools from public surface [planned: Phase 2] |
| Package ABI `litenpu_pkg.bin` | compiler/packer | `driver/common`, kernel/bare-metal, emulator | magic / ABI version / CRC / feature manifest; current v5, v4–v5 accepted | v4/v5/v6 compatibility, corrupt-package rejection, 0-ULP; v6 section directory/constant footer [planned: Phase 3] |
| `CompileDiagnostics` JSON | compiler | users, tests, partitioners | schema version | Field consistency, fallback/pure-HW assertions [planned: Phase 2/3] |
| `litenpu_backend_ops_t` | runtime core defines | Linux/bare-metal/mock backends | internal vtable version comment/snapshot | Mock/Linux/bare-metal compile + behavior tests; complete ops (init/open/close, caps, alloc/free/import/export/map/unmap, range sync, submit/wait/fence/poll, cancel/reset, stats, error) + explicit link-time registry [planned: Phase 2] |
| Kernel UAPI `driver/kernel/include/uapi/litenpu.h` | kernel | Linux backend | UAPI version / structure layout snapshot | User/kernel header consistency, 32/64-bit layout assertions, RV32/PCIe builds; kernel validates user descriptors/BO handles/address ranges in `driver/kernel/core/npu_graph.c` (trust boundary) [snapshots/contract tests planned: Phase 2/6] |
| `HWFeature` / `hw_manifest.json` / `csr.csv` | `common.py`, `soc/`, `targets/` | compiler, runtime, RTL read-only | feature mask + manifest (`LITENPU_FEATURE_MASK`) | Capability mismatch rejection, old-bitstream fallback; single capability/geometry spec or regeneration-diff tests across `common.py`, C headers, UAPI, boot ROM headers, and RTL constants (read-only) [planned: Phase 2] |
| Descriptor / CSR / stream | RTL + software | RTL, compiler, runtime | HW ABI v3 (`LITENPU_HW_ABI_VERSION = 3`); descriptor/CSR field docs | Frozen RTL contract (ADR 0001); emulator/C software/single-sample xsim 0-ULP |
| Job scheduler ABI | software | scheduler/runtime/kernel | `LITENPU_JOB_ABI_VERSION = 2` | Scheduler/queue contract tests |

The public API [current] still contains `litenpu_linux_init()` and reserved device pool/hook fields; removing platform leaks is governed by `doc/adr/0002-runtime-build-profiles.md` [planned: Phase 2/4]. ABI constants are currently repeated across `common.py`, C headers, boot ROM headers, and UAPI; consolidation into a single spec/generated header or regeneration-diff tests is [planned: Phase 2].

---

## 7. RTL Freeze Boundary

Frozen for the entire software refactor (see `doc/adr/0001-rtl-freeze-boundary.md`):
- `core/` gateware, including TileEngine engines (`engine.py`, `pe.py`, `accum.py`, `epilogue.py`, `buffers.py`, `zp_comp.py`, `unpack.py`, `pointwise.py`, `dma_ops.py`, `spatial2d.py`, `transpose.py`, `norm_reduce.py`, `subengine.py`) and `cmd_ring.py`;
- `soc/integration.py` and LiteNPUCore integration;
- CommandRing descriptor layout and dispatch semantics;
- CSR address/field layout (`core/csr_defs.py`, generated `csr.csv`, register contract consumed by `driver/include/internal/litenpu_hw_regs.h`).

Any change to these requires explicit user approval and single-sample directed xsim plus hardware verification record. Software-side work for RTL+software MFs (`MF-04/05/06/08/09/10/12/13`) is limited to diagnostics, metadata, capability expression, and handoff documentation; no RTL enabler is implemented in this refactor.

---

## 8. Runtime Build Profiles

The runtime core is OS-free C99 source compiled under two profiles (ADR 0002):

| Profile | Properties | Consumers / timing |
|---|---|---|
| **Bare-metal / static** | Freestanding; no POSIX/Linux headers, no `malloc`/`free`/`getenv`, no dynamic locks, single-thread; explicit static pool/allocator configuration; direct CSR/MMIO/DMA and cache/IRQ/wait; URIs `baremetal://` + aliases `soc://`/`litex://` on the single `backend_baremetal.c` ops table | `driver/common` freestanding config (`driver/sources.mk` shared manifest) + `driver/backends/backend_baremetal.c` + `demo/baremetal/main.c`; kernel shares only the minimal freestanding subset (`litenpu_bo.c`, `litenpu_scheduler.c`) |
| **Hosted / Linux** | Same OS-free runtime core source; allocator, mutex, clock, wait, and other platform services injected through explicit hooks (e.g., `litenpu_platform_hooks_t` shape: `user_ctx`, host alloc/free, mutex init/lock/unlock/destroy); backend/platform layer supplies real implementations; default production build includes only `backend_npu_dev.c` + Linux platform glue (no legacy UIO/PCIe, no mock) | `driver/common` + `driver/backends/backend_npu_dev.c` + Linux platform helpers (`linux_platform.c`, `linux_backends_init.c`, `linux_file_io.c`) on PCIe and RISC-V Linux; `npu://`/`npu_dev://`/`npu://<index/BDF>` |
| **Host test / mock (opt-in)** | Same runtime core built explicitly for host tests/profiling with `backend_mock.c` + `mock_tile_exec.c`; not part of default production library; `mock://` registered only in opt-in builds (ADR 0004) | Host C tests, profiling probes, adapter host tests; `LITENPU_ALLOW_MOCK_FALLBACK` test-only |

Build source manifest [Phase 1]: `driver/sources.mk` is consumed by `driver/Makefile`, `demo/baremetal/Makefile`, and `driver/kernel/Makefile` so shared common/backend/kernel source lists are centralized; the manifest selects the default production Linux backend (`backend_npu_dev.c` + Linux platform glue), keeps `backend_baremetal.c` for bare-metal, exposes mock only under an explicit opt-in, and excludes removed legacy backends.

Current leakage to remove in Phase 2/4 (details and verification in ADR 0002):
- `litenpu_linux_init()` in public `driver/include/litenpu.h` and the reserved hooks/pools fields in `litenpu_device_cfg_t`;
- `getenv()` under `#if defined(__linux__)` in `driver/common/litenpu_session.c` (`LITENPU_DEVICE_URI`, `LITENPU_ALLOW_MOCK_FALLBACK`);
- weak-symbol backend/platform hook declarations in `driver/common/litenpu_bo.c` and implicit constructor registration in `driver/backends/linux_backends_init.c`;
- `LITENPU_LINK_LINUX_BACKENDS`/profile macros and hidden static globals in business flow.

---

## 9. Legacy LXSL Isolation Policy

Governed by `doc/adr/0003-docs-and-legacy-tracking.md`; details and deploy/bench paths in `doc/COMPATIBILITY.md` Section 4. Summary:
- LXSL legacy code is **frozen, isolated, and not deleted until replacement parity is verified**.
- Current legacy assets [current]: `firmware/legacy_lxsl/firmware/` (`main.c`, `linker.ld`, `Makefile` moved from `test/baremetal_lxsl/firmware/`), `software/src/` (old `litenpu_scheduler.c`, `litenpu_hw_dispatch.c`, `litenpu_ops_cpu.c`, `litenpu_runtime.c`, `litenpu_loader.c`, `litenpu_hal_sw.c`, `litenpu_hal_litex.c`), LXSL protocol/header surface in `software/include/`, and LXSL client/firmware dependencies in `deploy/`, `bench/`, and `test/harness/`.
- Phase 1 outcome [current]: production packaging (`software/__init__.py`, `setup.py`) is decoupled from the legacy firmware; firmware isolation moved to `firmware/legacy_lxsl/` and the build helper moved from `software/__init__.py` to `deploy/legacy_lxsl.py`; `setup.py` packages the `litenpu.deploy` Python module (including the `legacy_lxsl.py` helper file) but does **not** package `firmware/legacy_lxsl/firmware/`; `test/baremetal_lxsl/` is no longer packaged and its firmware moved; `software/src/` is marked deprecated and retained for transitional test/harness use; deploy/bench/harness transitional legacy paths are documented in `doc/COMPATIBILITY.md`; transitional hardware verification remains usable.
- Phase 4/7: migrate `c_sw`, `migen_sim`/`xsim` harness, and `bench/runners/` to mock/driver-common or a minimal `test/reference_runtime/`; remove `software/src` only after parity and explicit verification; remove/reduce legacy LXSL firmware/helper/deploy paths after the production board path is verified.
- **Keep `software/pcie_boot_rom/`** (and headers it needs from `software/include/`): it is the production PCIe boot path, not legacy. Any future relocation to `firmware/` requires an ADR and reference updates.
- Legacy debug Linux backends `driver/backends/backend_linux_uio.c` (`uio://`/`linux_uio://`/`devmem://`) and `driver/backends/backend_pcie.c` (`pcie://`/`pcie_linux://`) are **deleted** in Phase 1 per ADR 0004 (not made optional), including registrations/build entries; test/profiling/documentation/help references to removed backends and legacy URIs are cleaned up.

---

## 10. Documentation Tracking Policy

See `doc/adr/0003-docs-and-legacy-tracking.md`.
- Authoritative documentation lives under `doc/`: this `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/0000-template.md` and accepted ADRs (including `doc/adr/0004-backend-uri-policy.md`), and `doc/20261216_litenpu_software_refactor_execution_plan.md`.
- `.gitignore` uses scoped rules: `doc/*` is ignored with explicit negations for `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/PRODUCTION_INVENTORY.md`, `doc/adr/`, `doc/adr/**`, and `doc/20261216_litenpu_software_refactor_execution_plan.md` [current]. The Phase 0 authoritative docs are Git-tracked; Phase 1 additions (`doc/COMPATIBILITY.md`, `doc/adr/0004-backend-uri-policy.md`) are unignored and ready to track, while older date-stamped `doc/*` notes remain ignored locally. Git cannot re-include files beneath a fully ignored parent directory, so the ignore rules are scoped accordingly.
- Date-stamped reports (`doc/2026*_*.md`) are historical reference/archive material, not normative; new durable decisions require a short ADR. Old reports will be archived/indexed [planned: Phase 7].
- Docs and scripts use repository-relative paths and environment variables only; no absolute filesystem paths.

---

## 11. Verification Discipline

- **Simulation tiers**: harness tiers are currently `ir`, `emulator`, `c_sw`, `migen_sim`, `xsim`, `fpga` (`test/harness/pipeline.py`); mock backend (`mock://`, opt-in test/bench build only, ADR 0004) is exercised by host C tests/profiling probes, not as a harness tier [current]. There are no mandatory tiers beyond explicit selection. `c_sw`/`migen_sim`/`xsim` and the `fpga` tier still depend on deprecated `software/src` / isolated legacy LXSL firmware until Phase 4 migration (see `doc/COMPATIBILITY.md`).
- **Forbidden**: large/multi-sample Python `migen.sim` sweeps and `--tiers all` (which expands to include `migen_sim`). RTL evidence uses single-sample directed `xsim` (Vivado toolchain required) and board-level FPGA runs for silicon. `test/model_matrix/run_matrix.py` excludes `migen_sim` and caps xsim to one sample per row [current].
- **Tier usage** [planned/required Phase 0 onward]: large/medium/multi-distribution/multi-sample sweeps use `ir,emulator,c_sw` or C mock backend; xsim only for selected single-sample directed checks; final hardware acceptance requires real board runs. Missing Vivado/RISC-V GCC/ORT libraries/platform modules cause skip/`INCOMPLETE`/`BLOCKED`, never PASS; every skip must be reviewed.
- **Artifacts & paths**: all outputs go under relative `build/` (e.g., `build/refactor/baseline/`, `build/refactor/verify/Pn/...`), never in source trees; never commit generated `.onnx`, `.bin`, logs, or Vivado artifacts. `python3 tools/capture_baseline.py` deterministically writes `build/refactor/baseline/baseline.json` and `build/refactor/baseline/structural_baseline.json` (old `test/profiling/reports/` files are historical, not the Phase 0 baseline) [current]. Use existing env vars (`LITENPU_BUILD_DIR`, `LITEX_ENV_VIVADO`, `XILINX_VIVADO`, `CC`, `CXX`, `PYTHON_BIN`, `UART_PORT`, `UART_BAUD`, etc.), `env.sh`, and `shutil.which`; no new hardcoded device/system/workspace paths. Phase 1 removed absolute-path device-node literals from docs/comments/help and pruned stale baseline entries; remaining fixed runtime defaults are addressed in Phase 6/7 under narrow baseline exceptions.
- **Correctness gates**: 0-ULP against emulator/reference, package/ABI/capability contract tests, architecture boundary lint, structural performance metrics before timing metrics, and repeated-run/batch/slot isolation tests. Independent `V-STATIC-Pn` and `V-SIM-Pn` verification; final `V-HW-FINAL`.
- **Hardware safety**: volatile SRAM loading (`--load`) only unless flash writing is explicitly requested; hardware access strictly serial; record commit, bitstream, hw_manifest, model/shape, env vars, and results.

---

## 12. Production vs Test vs Legacy Paths

| Category | Paths | Status / notes |
|---|---|---|
| **Production runtime & toolchain** | `driver/include/litenpu.h`, `driver/include/internal/*`, `driver/common/*`, `driver/backends/backend_npu_dev.c`, `linux_platform.c`, `linux_backends_init.c`, `linux_file_io.c`, `driver/backends/backend_baremetal.c`, `driver/kernel/{core,bus,include}/*`, `driver/tools/litenpu_diag.c`, `driver/sources.mk`, `compiler/*`, `adapters/onnxruntime/*`, `adapters/executorch/*`, `demo/baremetal/main.c` + build/linker support, `demo/pcie_linux/*`, `demo/riscv_linux/*`, `demo/zynq_linux/*`, `demo/app_common/*`, `software/pcie_boot_rom/*` + required `software/include/*` headers | Default Linux production library now includes only `backend_npu_dev.c` + Linux platform glue; legacy UIO/PCIe backends and mock are excluded from default builds (Phase 1 source manifest `driver/sources.mk`). Compiler is build-time only. Kernel module compiles minimal shared common subset only. |
| **Frozen hardware / SoC** | `core/*`, `soc/integration.py`, `soc/*`, `frontend/dma.py` (TensorDMA), `targets/*` | RTL freeze per ADR 0001; targets consume/produce via `--output-dir` (`csr.csv`, `hw_manifest.json`) only; no imports from compiler/deploy/bench/test/driver. |
| **Deployment & benchmark tooling** | `deploy/build_hw.py`, `deploy/bundle.py`, `deploy/transport.py`, `deploy/legacy_lxsl.py`, `deploy/pcie_reload.sh`, `bench/*` | Not production runtime dependencies; must not be imported by production. Transitional LXSL firmware/client paths remain through `deploy/legacy_lxsl.py` + isolated `firmware/legacy_lxsl/`, documented in `doc/COMPATIBILITY.md` Section 4; replacement path and cleanup [Phase 4/6/7]. |
| **Tests & verification** | `test/test_*.py`, `test/harness/*`, `test/model_matrix/*`, `test/profiling/*` (reusable profiler; old family reports stale), `test/c_fixtures/*`, `test/pkg_compiler/*`, `test/onnx_models/*` (including tracked baseline metadata `manifest.json`), `test/stage/*` (ignored scratch) | Canonical `python3 -m unittest discover -s test -v` plus explicit harness/model-matrix invocations; never imported by production. Phase 0 baselines are generated under `build/refactor/baseline/` by `tools/capture_baseline.py` / `tools/capture_structural_baseline.py` [current]; generated artifacts remain ignored. Harness `c_sw`/`migen_sim`/`xsim`/`fpga` legacy `software/src`/LXSL dependencies remain transitional until Phase 4. |
| **Optional / test-only backends** | `driver/backends/backend_mock.c`, `driver/backends/mock_tile_exec.c` | Host test/bench backend only, opt-in at build time; excluded from default production library and `mock://` registrations [current per ADR 0004]. |
| **Legacy / deprecated (frozen, isolated)** | `firmware/legacy_lxsl/firmware/*` (moved from `test/baremetal_lxsl/`), `software/src/*` (old LXSL scheduler/dispatch/CPU ops/runtime/loader/SW+HW HAL; deprecated pending Phase 4), LXSL-only headers in `software/include/`, `deploy/legacy_lxsl.py` legacy firmware helper, LXSL client/firmware references in deploy/bench/harness, weak-symbol backend registration | Not deleted until replacement parity (ADR 0003); `software/pcie_boot_rom/` is **not** legacy and is retained. `setup.py` packages `litenpu.deploy` including the `legacy_lxsl.py` helper module, but does **not** package the `firmware/legacy_lxsl/firmware/` sources; `software/__init__.py` no longer exports the firmware builder/dir. |
| **Removed in Phase 1 (not in tree)** | `driver/backends/backend_linux_uio.c` (`uio://`, `linux_uio://`, `devmem://`), `driver/backends/backend_pcie.c` (`pcie://`, `pcie_linux://`), their registrations, build entries, weak hooks, and source-level help/probe entries | Deleted per ADR 0004; removed-backend/legacy-URI references in tests, profiling, docs, and help text were cleaned up in Phase 1. Migrate to kernel driver + `npu://`; rollback only by reverting the change set. |
