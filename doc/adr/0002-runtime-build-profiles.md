# ADR-0002: Runtime Build Profiles and Removal of Platform Leaks

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 0 software refactor (IMP-ARCH, ORCH)
- **Related**: `doc/ARCHITECTURE.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md`

## Context

`driver/common` is shared by Linux user-space runtimes (PCIe Linux and RISC-V Linux) and bare-metal (`demo/baremetal/main.c` + `backend_baremetal.c`), with the Linux kernel sharing a minimal freestanding subset (`litenpu_bo.c`, `litenpu_scheduler.c`). The current source is mostly OS-free but still contains platform leaks: `litenpu_linux_init()` in public `driver/include/litenpu.h` (plus reserved hook/pool fields in `litenpu_device_cfg_t`), `#if defined(__linux__)` `getenv()` calls in `driver/common/litenpu_session.c` (`LITENPU_DEVICE_URI`, `LITENPU_ALLOW_MOCK_FALLBACK`), weak-symbol backend/platform hook declarations in `driver/common/litenpu_bo.c`, and implicit backend registration/constructor logic in `driver/backends/linux_backends_init.c`. Mandating a single no-malloc/no-lock profile for all targets is also inaccurate: hosted/Linux needs allocators, mutexes, and blocking waits.

## Decision

Define and enforce two runtime build profiles over the same OS-free runtime core source:

1. **Bare-metal / static profile**
   - Freestanding C99; no POSIX/Linux headers, no `malloc`/`free`, no `getenv`, no dynamic threads/locks, single-thread.
   - Static pool/allocator is an explicit configuration/policy; no hidden `g_static_*` business access.
   - Direct CSR/MMIO/DMA, cache maintenance, IRQ/WFI wait via `backend_baremetal.c`.
   - Consumers: `driver/common` freestanding configuration + `driver/backends/backend_baremetal.c` + `demo/baremetal/main.c`; kernel builds share only the minimal freestanding common subset.

2. **Hosted / Linux profile**
   - Same OS-free runtime core source, but platform services are injected through explicit hooks: allocator (`host_alloc`/`host_free`), mutex (`mutex_init`/`lock`/`unlock`/`destroy`), clock (`now_us`), wait/IRQ, and related context (`user_ctx`). Hook shapes may extend the existing `litenpu_platform_hooks_t` idea; the Linux backend/platform layer provides the actual implementations.
   - Hosted/Linux is allowed to allocate and lock, but only through injected hooks/backend ops; `driver/common` must not directly include Linux/POSIX headers or call libc allocation/environment APIs.

### Platform leak removal (Phase 2/4)

- Remove `litenpu_linux_init()` from public `driver/include/litenpu.h`; move initialization/registration to an internal Linux/platform interface or explicit link-time registration path. Public header cleanup also removes/migrates `_reserved_hooks`/`_reserved_pools` in `litenpu_device_cfg_t` to explicit profile/hook configuration under the ABI/version policy [planned: Phase 2].
- Remove `getenv()` from `driver/common/litenpu_session.c`; URI and mock-fallback environment policy moves to the Linux/backend/configuration boundary (e.g., config fields or platform-side parsing), never the OS-free core [planned: Phase 2/4].
- Replace weak-symbol backend/platform hook declarations (`__attribute__((weak))` in `driver/common/litenpu_bo.c`, `LITENPU_LINK_LINUX_BACKENDS` gating) and implicit backend auto-registration with an explicit versioned link-time backend registry/vtable (`litenpu_backend_ops_t`) [planned: Phase 2; behavior-preserving centralization first in Phase 1].
- Remove scattered `LITENPU_PROFILE_*`/`LITENPU_LINK_LINUX_BACKENDS` business logic, `g_static_*` globals, and `preferred_core`-style hidden state in favor of contexts and allocator/pool interfaces [planned: Phase 4].
- Until removal lands, Phase 0 boundary checks record these as known baseline exceptions; adding new leaks is forbidden.

Compatibility: interfaces are introduced/centralized before behavior changes; ABI-affecting public changes follow the versioning/compatibility matrix and keep existing build targets green.

## Consequences

- `driver/common` remains portable across bare-metal, Linux userspace, and the minimal kernel shared subset.
- Hosted/Linux gets correct locking/allocation/blocking without contaminating the core with POSIX/Linux dependencies.
- Public API becomes platform-neutral; backend discovery becomes deterministic and link-explicit.
- Phase 2/4 must touch header/registration/build source lists in coordinated PRs and verify both profiles.

## Alternatives Considered

- **One universal malloc/lock runtime for all targets**: rejected; breaks bare-metal static/no-malloc/single-thread constraints and inflates `.bss`/code without allocator guarantees.
- **Keep `#ifdef __linux__` platform code inside `driver/common`**: rejected; preserves hidden platform coupling and untestable build variants.
- **Keep weak-symbol auto-registration**: rejected; relies on linker symbol resolution/constructor order and obscures explicit backend contracts.

## Verification

- Architecture boundary lint (planned: `test/test_architecture_boundaries.py`): `driver/common` contains no POSIX/Linux includes, `malloc`/`free`, `getenv`, weak-symbol declarations, or platform macro business logic; `litenpu.h` exposes no `litenpu_linux_init()` after Phase 2.
- Public header self-contained C/C++ compile tests and ABI layout tests.
- Hosted/Linux build with injected hooks (mock/Linux backend behavior tests), bare-metal RV32 freestanding compile and symbol check, minimal kernel shared-subset build check.
- Existing 0-ULP and build matrix remain green after each migration step.
