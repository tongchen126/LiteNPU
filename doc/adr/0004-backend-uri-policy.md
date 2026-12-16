# ADR-0004: Backend URI Policy and Build-Time Visibility

- **Date**: 2026-12-16
- **Status**: Accepted; **revised by ADR-0012** (2026-12-16): legacy URI aliases `npu_dev://`, `soc://`, `litex://` are deleted in Phase 3B, leaving canonical `npu://` (index/BDF), `baremetal://`, and test-only opt-in `mock://` only.
- **Deciders**: Phase 1 software refactor (IMP-ARCH, IMP-PLAT, IMP-BUILD, ORCH); alias revision by Phase 2/3 IMP-ARCH/ORCH
- **Related**: `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/adr/0002-runtime-build-profiles.md`, `doc/adr/0003-docs-and-legacy-tracking.md`, `doc/adr/0012-hard-legacy-removal-and-single-package-abi.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md`

## Context

At the Phase 0 baseline, LiteNPU registered several Linux backends through `driver/backends/linux_backends_init.c`: `npu://`/`npu_dev://` (`driver/backends/backend_npu_dev.c`, the production kernel-driver path), `uio://`/`linux_uio://`/`devmem://` (`driver/backends/backend_linux_uio.c`), `pcie://`/`pcie_linux://` (`driver/backends/backend_pcie.c`), and `mock://` (`driver/backends/backend_mock.c`). The bare-metal backend (`driver/backends/backend_baremetal.c`) was linked separately for RV32 and reached through weak-symbol lookup, while the mock backend was compiled into the default `liblitenpu.a`/`liblitenpu.so` and reachable through `LITENPU_ALLOW_MOCK_FALLBACK` and test hooks.

This leaves the default production library carrying bring-up/debug and host-emulation code, exposes overlapping URI schemes with different ownership/coherency models, and makes backend availability dependent on link/source-list accidents. Phase 1 of the software refactor narrows the default production surface before contract freezing in Phase 2.

## Decision

### 1. Linux production backend (sole supported Linux runtime path)

- `driver/backends/backend_npu_dev.c` is the **only** Linux production backend. It communicates with the resident kernel driver (`driver/kernel`) through the versioned UAPI and owns BO mapping/sync, descriptor submission, and IRQ/fence waiting.
- Supported production URIs (all handled by `backend_npu_dev.c`):
  - `npu://` — default device selection (kernel-created NPU device; default device node with existing first-available fallback).
  - `npu://<index>` — explicit device index (e.g. `npu://0`, `npu://1`); an explicitly named unavailable index returns `LITENPU_ERR_NOT_FOUND` and must not silently fall back to another device.
  - `npu://<BDF>` — PCI bus/device/function selector (e.g. `npu://0000:1f:00.0`), normalized by the existing BDF helper and resolved through the kernel NPU class/sysfs mapping.
  - ~~`npu_dev://` — alias for `npu://` with identical parsing and semantics.~~ **[SUPERSEDED by ADR-0012: accepted in current Phase 2 tree until Phase 3B, then deleted; canonical `npu://` only. No alias remains after Phase 3B.]**
- Automatic probing in the runtime, adapters, demos, and `driver/tools/litenpu_diag.c` must prefer `npu://` (and the bare-metal backend on bare-metal builds) and must not probe removed schemes or legacy aliases.

### 2. Bare-metal backend

- Retain `driver/backends/backend_baremetal.c` as the freestanding RV32 LiteX backend used by `demo/baremetal/main.c` and the bare-metal profile.
- Canonical URI scheme: `baremetal://`.
- ~~Aliases: `soc://` and `litex://` are accepted and **converge on the same backend implementation** (same ops table, behavior, and error handling). Aliasing is handled at scheme registration/dispatch only; there must not be parallel bare-metal backend implementations or alias-specific behavior.~~ **[SUPERSEDED by ADR-0012: aliases accepted in current Phase 2 tree until Phase 3B, then deleted; canonical `baremetal://` only. There is never a parallel backend implementation.]**

### 3. Mock backend (test/host-only, opt-in at build time)

- `driver/backends/backend_mock.c` + `driver/backends/mock_tile_exec.c` remain the host software-emulation backend (`mock://`) for tests, profiling probes, and host development only.
- The mock backend is **not** part of the default production library build (`liblitenpu.a`, `liblitenpu.so`, `litenpu_diag`, adapters). It is compiled only through the explicit `LITENPU_ENABLE_MOCK_BACKEND=1` build opt-in (adding `-DLITENPU_ENABLE_MOCK_BACKEND=1` and `backend_mock.c` + `mock_tile_exec.c` sources via `driver/sources.mk`), and the `mock` scheme is registered only in such builds.
- `LITENPU_ALLOW_MOCK_FALLBACK` remains a test/development convenience and has no effect in a production library built without mock support.

### 4. Removal of legacy Linux backends

- Delete `driver/backends/backend_linux_uio.c` (`uio://`, `linux_uio://`, `devmem://`) and `driver/backends/backend_pcie.c` (`pcie://`, `pcie_linux://`) from the tree.
- Remove their registrations, factory declarations, Makefile/source-list entries, build options, auto-probe entries, diagnostic help/probe text, tests/fixtures that directly exercise the deleted backends, and all documentation that presents them as supported paths.
- No compatibility shim or fallback to these files is retained. Users of the removed URIs must migrate to the kernel driver + `npu://` production path (or remain on the previous release if they require bring-up-only behavior).

## Consequences

- The default Linux production library contains one Linux backend (`backend_npu_dev.c`) plus Linux platform glue; source size and link surface shrink, and production builds cannot accidentally expose host emulation or debug MMIO paths.
- URI semantics become unambiguous: Linux uses canonical `npu://` with index or BDF selection (the `npu_dev://` alias is historical/current-tree only until Phase 3B per ADR-0012); bare-metal uses canonical `baremetal://` (`soc://`/`litex://` aliases are historical/current-tree only until Phase 3B per ADR-0012); `mock://` exists only in opt-in test/bench builds.
- Documentation, demos, diagnostics, adapters, tests, and help text that referenced `uio://`, `devmem://`, or `pcie://` are updated in the same Phase 1 change set; `docs/api_software.md` and demo READMEs no longer advertise them as selectable backends, and the cleanup is complete.
- Removing direct BAR/UIO access reduces the feature surface for RISC-V Linux bring-up without `litenpu_npu.ko`; such platforms must use the kernel driver and device-tree/PCI bus binding.
- Mock-dependent tests and profiling probes must explicitly opt in at build time; a default production build cannot execute `mock://` tests.
- No package ABI, HW ABI, CSR, CommandRing, or RTL change is involved.

## Migration and Rollback

### Migration

1. Centralize backend registration (behavior-preserving registry update) to register only `npu` (plus the `npu_dev` alias until Phase 3B deletes it per ADR-0012) for Linux production builds, `baremetal` (plus `soc`/`litex` aliases until Phase 3B) for bare-metal builds, and `mock` only when `LITENPU_ENABLE_MOCK_BACKEND=1` is enabled. Phase 3B's target matrix is canonical `npu`/`baremetal`/opt-in `mock` only.
2. Update auto-probe lists and help text (`driver/common/litenpu_session.c`, `driver/tools/litenpu_diag.c`, `demo/riscv_linux/`, `demo/pcie_linux/`, `adapters/` docs) to drop `uio://`/`pcie://`, legacy aliases after Phase 3B, and `mock://` from production defaults.
3. Remove `backend_linux_uio.c` and `backend_pcie.c` from the source manifest/Makefiles/headers and delete the files and their tests/docs references.
4. Update tests so default Linux builds assert removed schemes/aliases fail with unsupported/invalid URI errors after Phase 3B, while an explicit mock-enabled test build exercises `mock://` and bare-metal builds exercise canonical `baremetal://` (aliases exercised only while current tree still accepts them before Phase 3B).
5. Keep `deploy/`, `bench/`, and harness hardware paths on the kernel-driver hardware flow; no LXSL coupling is added by this decision (LXSL paths are hard-deleted in Phase 3B per ADR-0012; no board tests before Phase 8 per E-01).

### Rollback

- Revert the Phase 1 backend-policy change set (restores `backend_linux_uio.c`, `backend_pcie.c`, registrations, and documentation). Because this decision changes no package ABI, HW ABI, UAPI layout, or RTL, rollback is source/build-only and does not require bitstream or model recompilation.
- Rollback re-exposes legacy UIO/PCIe debug paths and the mock backend in the default library; it must be treated as a temporary regression recovery, not a return to the long-term support matrix.

## Alternatives Considered

- **Keep `uio://`/`pcie://` as optional compile-time legacy backends (`LITENPU_ENABLE_LEGACY_BACKENDS`)**: rejected for this refactor because it preserves multiple Linux runtime implementations and test/documentation surface without a production consumer; removal is reversible via Git if bring-up needs resurface.
- **Keep `mock://` in the default library behind an environment variable only**: rejected; environment-gated host emulation still ships code and registration in production artifacts and blurs the test/production boundary.
- **Give bare-metal separate `soc://`/`litex://` implementations**: rejected; duplicate implementations drift. One backend with canonical `baremetal://` is sufficient; ADR-0012 deletes the aliases in Phase 3B.
- **Replace `npu://` with a new `npu_dev://`-only scheme**: rejected; `npu://` is the deployed production URI and already used by demos, adapters, and scripts; `npu_dev://` was only a temporary alias and is deleted in Phase 3B per ADR-0012.

## Verification

- Build matrix:
  - default host/Linux production library builds with `backend_npu_dev.c` + Linux platform glue only; source/object list and exported symbols contain no `backend_linux_uio`, `backend_pcie`, `backend_mock`, or `mock_tile_exec`;
  - explicit opt-in mock test build compiles `backend_mock.c` + `mock_tile_exec.c` and passes mock-backed tests/probes;
  - bare-metal RV32 build links `backend_baremetal.c` and accepts `baremetal://`, `soc://`, `litex://` through the same ops table;
  - kernel module build remains unchanged and builds only its minimal shared common subset.
- URI behavior tests: `npu://`, `npu://<index>`, `npu://<BDF>` parse/resolve through `backend_npu_dev.c` (including explicit missing-index not-found); removed schemes are unregistered and rejected; `npu_dev://`/`soc://`/`litex://` are accepted in the current Phase 2 tree only until Phase 3B deletes them (then assert they are rejected cleanly).
- Static checks:
  - `grep`/architecture lint confirms `driver/backends/backend_linux_uio.c` and `driver/backends/backend_pcie.c` are gone and no production source/build file references `uio://`, `linux_uio://`, `devmem://`, `pcie://`, `pcie_linux://`, `backend_linux_uio`, or `backend_pcie` (historical changelog/docs exceptions, if any, must not present them as supported);
  - no RTL/CSR/descriptor changes;
  - no absolute filesystem paths introduced.
- Existing compiler/emulator/c_sw 0-ULP regressions and deploy/bundle tests remain green; board-level PCIe/RISC-V checks use `npu://` with the kernel driver and are performed only in Phase 8 `V-HW-FINAL` per E-01.

## References

- `driver/backends/backend_npu_dev.c`, `driver/backends/backend_baremetal.c`, `driver/backends/backend_mock.c`, `driver/backends/linux_backends_init.c`
- `driver/include/internal/litenpu_linux.h`, `driver/include/internal/litenpu_backend.h`
- `driver/tools/litenpu_diag.c`, `driver/common/litenpu_session.c`, `driver/common/litenpu_bo.c`
- `driver/Makefile`, `demo/baremetal/Makefile`
- `doc/COMPATIBILITY.md`, `doc/ARCHITECTURE.md`, `doc/PRODUCTION_INVENTORY.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md`
