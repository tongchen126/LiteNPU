# ADR-0002: Runtime Build Profiles and Removal of Platform Leaks

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 0 software refactor (IMP-ARCH, ORCH)
- **Related**: `doc/ARCHITECTURE.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md`

## Context

`driver/common` is shared by Linux user-space runtimes (PCIe Linux and RISC-V Linux) and bare-metal (`demo/baremetal/main.c` + `backend_baremetal.c`), with the Linux kernel sharing a minimal freestanding subset (`litenpu_bo.c`, `litenpu_scheduler.c`). **Historical Phase 0 baseline context**: the baseline source was mostly OS-free but still contained platform leaks — `litenpu_linux_init()` in public `driver/include/litenpu.h` (plus reserved hook/pool fields in `litenpu_device_cfg_t`), `#if defined(__linux__)` `getenv()` calls in `driver/common/litenpu_session.c` (`LITENPU_DEVICE_URI`, `LITENPU_ALLOW_MOCK_FALLBACK`), weak-symbol backend/platform hook declarations in `driver/common/litenpu_bo.c`, and implicit backend registration/constructor logic in `driver/backends/linux_backends_init.c`. **Current tree update (Phase 2)**: the `litenpu_linux_init()` public declaration has been removed from `driver/include/litenpu.h`; it is declared only internally in `driver/include/internal/litenpu_linux.h`, with an exported symbol retained for binary compatibility and automatic registration via library startup/constructor and lazily on `litenpu_open*`; reserved hook/pool fields in public structs remain as ABI-compat reserved slots initialized by default helpers (not for public direct use). The `getenv()`, weak-hook, and hidden-global leaks remain current baseline exceptions tracked for Phase 5 removal. Mandating a single no-malloc/no-lock profile for all targets is also inaccurate: hosted/Linux needs allocators, mutexes, and blocking waits.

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

### Platform leak removal (Phase 2/5; revised from historical Phase 2/4)

- `litenpu_linux_init()` removal from public `driver/include/litenpu.h` is **completed in Phase 2**: public header no longer declares it; internal declaration lives in `driver/include/internal/litenpu_linux.h`, exported symbol is retained for binary compatibility, and registration is automatic via startup/constructor plus lazy registration on `litenpu_open*` [current]. `_reserved_hooks`/`_reserved_pools` remain public ABI-compatible reserved slots (no-touch by callers; internal `litenpu_bo.h` names the concrete fields) [current; see ADR-0005].
- Remove `getenv()` from `driver/common/litenpu_session.c`; URI and mock-fallback environment policy moves to the Linux/backend/configuration boundary (e.g., config fields or platform-side parsing), never the OS-free core [planned: Phase 5].
- Replace weak-symbol backend/platform hook declarations (`__attribute__((weak))` in `driver/common/litenpu_bo.c`, `LITENPU_LINK_LINUX_BACKENDS` gating) and implicit backend auto-registration with an explicit versioned link-time backend registry/vtable (`litenpu_backend_ops_t`) [Phase 2 froze the complete contract in ADR-0006; Phase 1 centralized Linux registration; remaining weak-hook/registry behavior migration and removal are Phase 5].
- Remove scattered `LITENPU_PROFILE_*`/`LITENPU_LINK_LINUX_BACKENDS` business logic, `g_static_*` globals, and `preferred_core`-style hidden state in favor of contexts and allocator/pool interfaces [planned: Phase 5].
- Until removal lands, boundary checks record these as known baseline exceptions; adding new leaks is forbidden.

Compatibility: interfaces are introduced/centralized before behavior changes; ABI-affecting public changes follow the versioning/compatibility matrix and keep existing build targets green.

## Consequences

- `driver/common` remains portable across bare-metal, Linux userspace, and the minimal kernel shared subset.
- Hosted/Linux gets correct locking/allocation/blocking without contaminating the core with POSIX/Linux dependencies.
- Public API becomes platform-neutral; backend discovery becomes deterministic and link-explicit.
- Phase 2/5 must touch header/registration/build source lists in coordinated PRs and verify both profiles.

## Alternatives Considered

- **One universal malloc/lock runtime for all targets**: rejected; breaks bare-metal static/no-malloc/single-thread constraints and inflates `.bss`/code without allocator guarantees.
- **Keep `#ifdef __linux__` platform code inside `driver/common`**: rejected; preserves hidden platform coupling and untestable build variants.
- **Keep weak-symbol auto-registration**: rejected; relies on linker symbol resolution/constructor order and obscures explicit backend contracts.

## Verification

- Architecture boundary lint [current: `test/test_architecture_boundaries.py` / `tools/check_layers.py`]: `driver/common` contains no POSIX/Linux includes, `malloc`/`free`, `getenv`, weak-symbol declarations, or platform macro business logic outside narrow recorded baseline exceptions to be removed in Phase 5; `litenpu.h` exposes no `litenpu_linux_init()` [current Phase 2; verified by `test/test_abi_compat.py` 10/10].
- Public header self-contained C/C++ compile tests and ABI layout tests [current: `test/test_abi_compat.py`, `test/test_capability_matrix.py`; 20/20 passing].
- Hosted/Linux build with injected hooks (mock/Linux backend behavior tests), bare-metal RV32 freestanding compile and symbol check, minimal kernel shared-subset build check.
- Existing 0-ULP and build matrix remain green after each migration step.
