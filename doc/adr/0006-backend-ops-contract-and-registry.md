# ADR-0006: Versioned Backend Ops Contract, Explicit Registry, and Error Translation

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 2 software refactor (IMP-ARCH, IMP-PLAT, IMP-RT, IMP-BUILD, ORCH)
- **Related**: `driver/include/internal/litenpu_backend.h`, `driver/include/internal/litenpu_bo.h`, `driver/backends/`, `doc/adr/0002-runtime-build-profiles.md`, `doc/adr/0004-backend-uri-policy.md`, `doc/adr/0012-hard-legacy-removal-and-single-package-abi.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md` (§1.3.2, Phase 2/5/7)

## Context

The backend abstraction (`litenpu_backend_ops_t`) is the versioned transport boundary between the OS-free runtime core (`driver/common`) and platform transports (Linux kernel driver, bare-metal MMIO/CSR, host mock). Phase 2 must freeze the contract before splitting `driver/common`; implementation will land incrementally.

Current tree facts (verified in Phase 2):

- `driver/include/internal/litenpu_backend.h` defines `LITENPU_BACKEND_OPS_ABI_VERSION = 1u`, `LITENPU_BACKEND_OPS_PTR_FIELDS = 12u`, `LITENPU_BACKEND_OPS_STRUCT_SIZE`, and a static assertion that the vtable is exactly 12 pointer slots.
- The v1 table currently contains: `name`, `open`, `close`, `get_num_cores`, `get_core_topology`, `reg_read32`, `reg_write32`, `mem_alloc64`, `mem_free64`, `mem_sync64`, `wait_irq`, `now_us`.
- Kernel-managed delegation is represented by a separate `litenpu_kernel_backend_ops_t` (`query_device_info`, `query_device_stats`, `graph_create`, `graph_destroy`, `submit_graph_ext`, `submit_batch_ext`, `poll_fence_ext`, `wait_fence_ext`) resolved via `litenpu_get_kernel_backend_ops()`.
- Backend registration is centralized in `driver/backends/linux_backends_init.c` for Linux (`npu`, and the legacy `npu_dev` alias until Phase 3B deletes it) plus opt-in `mock`; bare-metal uses `backend_baremetal.c` (and legacy `soc`/`litex` aliases until Phase 3B). `driver/common/litenpu_bo.c` still contains weak-symbol backend/platform hook discovery and `LITENPU_LINK_LINUX_BACKENDS` gating; removing those is a runtime/backend cleanup item (ADR-0002, Phase 5).
- Mock (`backend_mock.c` + `mock_tile_exec.c`) is compiled only with `LITENPU_ENABLE_MOCK_BACKEND=1` and is absent from the default production library.

## Decision

### 1. Scope: platform transport boundary only

`litenpu_backend_ops_t` is strictly a **platform transport boundary**. It performs device lifecycle, capability/topology discovery, memory allocation/sync, submission/wait/IRQ/fence, cancellation/reset, and telemetry/error translation. It must **not** carry:

- model/operator/layout/stride/tail/padding/quantization semantics;
- compiler plan lowering or descriptor semantic construction;
- dynamic hook/callback extension points for layout/operator dispatch.

Any semantic logic stays in compiler/runtime core (ADR-0011). `reg_read32`/`reg_write32` are retained for direct CSR backends (bare-metal/mock test instrumentation) and may be `NULL` for kernel-managed backends that supply the matching `litenpu_kernel_backend_ops_t` submission path.

### 2. Complete ops contract (frozen semantics; staged implementation)

The complete frozen `litenpu_backend_ops_t` semantic surface covers these operation classes. Current v1 fields map to the first group; the remaining operations are added under the versioning rule below during Phase 2/5 (behavior migration and leak removal) and Phase 7 (kernel/backend hardening):

| Operation class | Required semantics |
|---|---|
| `init` / lifecycle | Validate backend configuration; open/initialize a backend instance from URI + optional `backend_cfg`; close/release all owned resources idempotently. `open`/`close` must not leave dangling mappings or IRQs. |
| Capability / topology | Query core count (`1..LITENPU_MAX_CORES`), per-core `litenpu_core_caps_t` (ABI/geometry/features/dtypes/oncurrent, topology, DMA offset), and device-level info (`abi_version`, `drv_version`, geometry, feature intersection/union, dtype mask, memory totals/free, name). Capability queries are read-only and safe concurrently under the device contract. |
| BO allocation/free | 64-bit `litenpu_dev_addr_t` allocation with requested size/alignment (`align == 0` -> 64B) and host mapping; free must accept the same identity/size; static-pool and heap paths must be explicit strategies. On-chip/scratchpad allocation follows its own capacity/owner rules. |
| Import/export/map/unmap | Import external BOs (e.g. dmabuf/zero-copy external memory) creates metadata while backing memory remains caller-owned; export returns a handle suitable for sharing; map returns host-visible mapping and unmap releases it. Ownership and refcount rules are in ADR-0008; kernel validates user-provided handles/ranges (ADR-0009). |
| Range sync | `sync_range` (`TO_DEV`, `FROM_DEV`, or both) synchronizes exactly `[offset, offset + size)` relative to the BO base; zero-size is a no-op; out-of-range returns `LITENPU_ERR_BOUNDS`; on-chip/unsupported BO returns `LITENPU_ERR_INVALID_ARG`. Device-local VRAM performs H2C/C2H DMA; shared DRAM performs CPU D-cache/L2 clean/invalidate. |
| Submit / wait / fence / poll | Submit a validated immutable descriptor graph/job with BO bindings and options; return a fence/handle; poll returns pending/done/error; wait blocks up to timeout and returns completion stats/errors; fence wait must distinguish timeout from hard fault. Batch/group submission follows the same fence/ordering rules. |
| Cancel / reset | Cancel pending work where supported; reset a stalled core/device clears scheduler/ring state and surfaces `LITENPU_ERR_CORE_RESET`/timeout semantics; no silent corruption or stale fences may survive reset. |
| IRQ / wait | Optional `wait_irq(core_mask, timeout_ms)` returns ready core mask or `LITENPU_ERR_HAL_TIMEOUT`; backend may fall back to polling/clock hooks but must honor timeout and be safe with spurious interrupts. |
| Stats / clock | `now_us` is monotonic microseconds for timeouts/telemetry; device/job counters (`litenpu_device_stats_t`) are cumulative/consistent and require no heap allocation. |
| Error translation | Backend errors map deterministically into the public negative error namespace; driver-internal backend errors use the dedicated backend error namespace `-1000..-1999` and must not collide with public `LITENPU_ERR_*` codes (`0..-25`) or future OOM/plan codes. Translation is explicit, never lossy string matching. |

### 3. Versioned vtable and compile-time contract

- Adding, removing, or reordering a field, or changing field semantics, requires incrementing `LITENPU_BACKEND_OPS_ABI_VERSION` and updating all backend initializers (including positional initializers), `LITENPU_BACKEND_OPS_PTR_FIELDS`, `LITENPU_BACKEND_OPS_STRUCT_SIZE`, and the static layout assertion.
- For ABI v1, the existing 12-slot layout is frozen and statically asserted. Any new operations introduced in Phase 2/5 use the next version or a separately versioned optional extension table; consumers must check the advertised version and cleanly reject an incompatible one rather than reading past the table.
- The vtable uses fixed-width function signatures and `litenpu_dev_addr_t` (`uint64_t`), never `size_t`/`uintptr_t` for physical addresses. All structures passed across the boundary are fixed-width and layout-asserted.
- Compile-time contract tests build each backend initializer against the versioned header and fail on missing required fields/layout mismatch.

### 4. Explicit link-time registry and discovery

- Backend schemes are registered through an explicit, deterministic registry in `driver/common/litenpu_bo.c` (or a dedicated registry module), not through weak-symbol discovery or constructor-order accidents. Registration must be link-explicit and visible in the build source manifest; duplicate registration of the same scheme returns a deterministic error or replaces only under defined rules (no silent overwrite in production).
- Target registration matrix after Phase 3B (ADR-0012):
  - Linux production: canonical `npu` only (`npu://`, `npu://<index>`, `npu://<BDF>`). The `npu_dev` alias is removed in Phase 3B.
  - Bare-metal: canonical `baremetal` only. The `soc` and `litex` aliases are removed in Phase 3B.
  - Host test/bench opt-in: `mock` only when compiled with `LITENPU_ENABLE_MOCK_BACKEND=1`.
  - Removed legacy Linux bring-up backends (`uio`, `linux_uio`, `devmem`, `pcie`, `pcie_linux`) remain absent and unregistered.
- During the transition to the explicit registry, behavior-preserving centralization in `linux_backends_init.c`/backend registration is complete for Linux; removal of weak hooks (`litenpu_bo.c`), `LITENPU_LINK_LINUX_BACKENDS` business paths, and environment-driven discovery is tracked to Phase 5 per ADR-0002. No new weak-symbol backend/platform hooks may be introduced.
- Backend open resolves only registered schemes case-insensitively; unknown/removed schemes fail cleanly with `LITENPU_ERR_NOT_FOUND`, never falling back to another backend.

### 5. Kernel delegation trust boundary

- For kernel-managed backends (`backend_npu_dev.c`), user-space submits only validated graph/descriptor/BO binding data through the UAPI; all user-provided handles, offsets, descriptor counts, relocations, and address ranges are validated in the kernel (`driver/kernel/core/npu_graph.c`, ADR-0009). User space must not program physical addresses/CSRs or bypass kernel validation.
- The delegation table (`litenpu_kernel_backend_ops_t`) is an internal implementation bridge, not a public ABI. Backend implementations must not expose kernel-internal state to upper runtime layers.
- Mock backend conformance: the opt-in mock backend implements the same vtable contract and is used for host contract tests (ops conformance skeleton in Phase 2/3A; full conformance with context/plan behavior in Phase 5). It must not weaken production builds (ADR-0004).

### 6. Status and staging

- **Frozen now (Phase 2)**: v1 12-field vtable + fixed layout assertions; complete semantic ops contract above; explicit link-time registry requirement; backend error namespace `-1000..-1999`; kernel delegation trust boundary; mock opt-in policy; canonical schemes after Phase 3B (`npu`, `baremetal`, opt-in `mock`).
- **Implemented in current tree**: v1 table/static asserts, `litenpu_kernel_backend_ops_t`, centralized Linux registration (with `npu_dev` alias still present), bare-metal/mock backends, weak-hook/logic leaks still baselined.
- **Phase 2/5**: extend runtime/backends to the full ops surface and explicit registry, remove weak hooks/leaks, add conformance/error-translation tests; **Phase 3B**: remove URI aliases; **Phase 7**: kernel/bus hardening, range-sync/cache/IRQ semantics and MF-22..25. No RTL changes.

## Consequences

- Backend implementations become interchangeable behind a documented transport contract, with deterministic registration and explicit version rejection.
- Runtime core no longer depends on linker weak-symbol accidents or platform environment variables; hosted/bare-metal profiles remain isolated per ADR-0002.
- Adding operations is a versioned, reviewed change; Phase 3A/4 plan contracts can rely on a stable transport boundary without embedding model/layout semantics.
- During Phase 2–5 the old weak-hook paths remain as documented baseline exceptions until removed; tests must ensure no new leaks and no acceptance of removed/legacy schemes.

## Alternatives Considered

- **Dynamic callback/plugin hooks for backend extensions**: rejected; non-deterministic, hard to validate on bare-metal, and conflicts with the closed-contract direction (ADR-0011).
- **Put model/op/layout lowering in backend ops**: rejected; would make each backend reimplement semantics and contradict ADR-0011's compiler-emitted immutable plan.
- **Keep weak-symbol auto-discovery**: rejected; fragile link/constructor ordering, hides dependencies, and prevents deterministic feature/error contracts (ADR-0002).
- **Single global error code for all backend failures**: rejected; loses the kernel/backend error namespace needed for deterministic translation and diagnostics.

## Verification

- Phase 2/3A: compile-time layout/size asserts for `litenpu_backend_ops_t` and all backend initializers; public/internal header self-contained builds; mock backend ops conformance skeleton; architecture lint verifies adapters/kernel/common include boundaries and no new weak hooks.
- Phase 5/7: contract tests for each ops class (open/close, caps/topology, alloc/free/import/export/map/unmap, range sync bounds/directions, submit/wait/fence/poll, cancel/reset, IRQ timeout, stats, error translation); range-sync/cache unit tests; RV32 bare-metal build; default Linux + opt-in mock + minimal kernel subset build matrix; `tools/check_layers.py` zero non-baselined findings.
- Phase 3B: grep/build/package checks confirm `npu_dev://`, `soc://`, `litex://` and removed schemes are unregistered/rejected and no legacy backend source files remain.

## References

- `driver/include/internal/litenpu_backend.h`, `driver/include/internal/litenpu_bo.h`, `driver/include/internal/litenpu_linux.h`
- `driver/backends/backend_npu_dev.c`, `driver/backends/backend_baremetal.c`, `driver/backends/backend_mock.c`, `driver/backends/linux_backends_init.c`
- `driver/common/litenpu_bo.c`, `driver/sources.mk`
- `doc/adr/0002-runtime-build-profiles.md`, `doc/adr/0004-backend-uri-policy.md`, `doc/adr/0008-allocator-bo-and-range-sync.md`, `doc/adr/0009-kernel-uapi-validation-and-bus-ops.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md` §1.3.2, Phase 2/5/7
