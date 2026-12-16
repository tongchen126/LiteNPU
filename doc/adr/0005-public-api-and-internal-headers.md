# ADR-0005: Public API Surface, Internal Headers, and ABI Layout Policy

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 2 software refactor (IMP-ARCH, IMP-PLAT, IMP-RT, IMP-BUILD, ORCH)
- **Related**: `driver/include/litenpu.h`, `driver/include/internal/`, `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/adr/0002-runtime-build-profiles.md`, `doc/adr/0006-backend-ops-contract-and-registry.md`, `doc/adr/0007-context-ownership-and-threading.md`, `doc/adr/0010-package-plan-diagnostics-and-abi-versioning.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md` (§1.3.1, §1.2.3, Phase 2)

## Context

At the start of the refactor, `driver/include/litenpu.h` was already the installed public header, but it still exposed platform-specific entry points and internal ABI compatibility storage:

- `litenpu_linux_init()` was declared in the public header even though backend registration is a Linux platform detail.
- `litenpu_device_cfg_t`, `litenpu_model_cfg_t`, `litenpu_session_cfg_t`, `litenpu_tensor_view_t`, and `litenpu_device_info_t` contained `_reserved_*` or internal fields (hooks/pools/core/physical-address slots) visible to public callers.
- Package schema/helpers lived in `litenpu_hw_regs.h`; BO/device declarations lived in `litenpu_driver.h`; there was no dedicated profile header or context-ownership contract header.
- Only the public header may be installed for external consumers; internal headers describe implementation contracts and must not leak into adapters/applications.

Accepted refactor decisions further require (A-19/ADR-0007) that the public implementation-unit handle is `litenpu_context_t` (execution context), while `litenpu_session_t` remains a stable convenience sugar over one model plus one implicit context. `slot` must not appear in public naming. The public API shape and thread-safety matrix are frozen in ADR-0007 in Phase 2; full runtime behavior lands in Phase 5.

## Decision

### 1. Public header (`driver/include/litenpu.h`)

- `driver/include/litenpu.h` is the **only** installed LiteNPU C API header. It is self-contained C11 and C++-compatible (`extern "C"` guarded), requires only standard `<stdbool.h>`, `<stddef.h>`, `<stdint.h>`, and exposes no hardware CSR, descriptor, physical address, scheduler, or kernel-UAPI internals.
- The stable public surface contains:
  - constants (`LITENPU_DRV_VERSION`, capability bits/presets, error/status codes, sync/batch flags, layout/prepack hints);
  - public enums and value structs used by callers;
  - opaque handles: `litenpu_device_t`, `litenpu_bo_t`, `litenpu_model_t`, `litenpu_session_t`, `litenpu_delegate_t`, plus the frozen public execution-context handle `litenpu_context_t` (typedef and API shape per ADR-0007);
  - high-level device/BO/model/session/delegate/context APIs.
- Public callers must initialize configuration/view structs through the matching `*_init_default()` helper (for example `litenpu_device_cfg_init_default()`, `litenpu_model_cfg_init_default()`, `litenpu_session_cfg_init_default()`, `litenpu_tensor_view_init()`).
- No public API function takes or returns `litenpu_runner_t`, `litenpu_sched_job_slot_t`, or any `void *` context slot.

### 2. Platform entry points are internal

- `litenpu_linux_init()` is **removed from `driver/include/litenpu.h`**. Its declaration lives only in `driver/include/internal/litenpu_linux.h` with an explicit internal-only/auto-registration comment.
- `driver/backends/linux_backends_init.c` keeps defining the symbol (`LITENPU_API`) and participating in library startup:
  - Linux production backends (`npu`, and the legacy `npu_dev` alias until Phase 3B removes it per ADR-0012) are registered automatically by the library constructor on constructor-capable toolchains and lazily on the first `litenpu_open()` / `litenpu_open_uri()` call through the `litenpu_bo.c` integration path;
  - `mock` is registered only in builds compiled with `LITENPU_ENABLE_MOCK_BACKEND=1`;
  - no public caller needs an explicit platform initialization call.
- The exported symbol may remain for binary compatibility/static link ordering; new code must not call it, and public documentation/examples must not present it as an API.
- Bare-metal registration remains explicit/link-time through `backend_baremetal.c` and the backend registry contract (ADR-0006); Phase 3B removes the `soc://` and `litex://` aliases so only `baremetal://` remains.

### 3. Internal header organization (not installed)

Internal headers live under `driver/include/internal/` and are consumed only by driver/backend/kernel/firmware/test code via explicit `-I driver/include/internal` (static-link or source builds). Target organization and current Phase 2 state:

| Header | Responsibility | Phase 2 status |
|---|---|---|
| `litenpu_types.h` | freestanding fixed-width types, feature/dtype/op enums, shared static assertion helpers | existing |
| `litenpu_hw_regs.h` | CSR offsets/field masks and HW descriptor layout; includes package schema for include compatibility | existing + slimmer after package split |
| `litenpu_package.h` | package ABI header/layer/IO-binding/epilogue schema and canonical layout helpers | **added in Phase 2**; `litenpu_hw_regs.h` keeps a compatibility include |
| `litenpu_backend.h` | `litenpu_backend_ops_t` versioned vtable, core caps, platform hooks/pools, kernel delegation table | existing; ABI version/fixed-layout assertions added in Phase 2 |
| `litenpu_bo.h` | BO metadata/partitions/subviews/import/onchip API and device open/info/BO declarations; includes `CMDQ_RING = 8` internal partition | **added in Phase 2**; `litenpu_driver.h` remains a compatibility umbrella |
| `litenpu_session.h`, `litenpu_runner.h`, `litenpu_cmd_builder.h`, `litenpu_scheduler.h` | runtime core implementation interfaces | existing; context/ownership contracts are frozen separately |
| `litenpu_profile.h` | compile-time-gated profiling hooks (`LITENPU_PROFILE_ENABLED` default 0, zero-cost no-op) and schema-v1 caller-owned counters | **added in Phase 2** |
| `litenpu_context.h` | opaque internal context handles (`device`, `model`, `session`, `runner`, scheduler job slot), role/thread-safety/descriptor-ownership enums and documented ownership contract | **added in Phase 2** as contract-only; no runtime/ABI behavior change |
| `litenpu_linux.h` | Linux platform hooks and `litenpu_linux_init()` internal declaration | existing; public declaration removed in Phase 2 |
| `litenpu_baremetal.h` | bare-metal configuration (`litenpu_baremetal_cfg_t`) and IRQ notification | existing |
| `litenpu_driver.h` | umbrella including `litenpu_bo.h`/related driver headers for existing internal users | existing compatibility umbrella |

Rules:

- Internal headers must not be installed or referenced by `adapters/` or external applications. `driver/backends/backend_npu_dev.c` and `driver/kernel/` follow their own allowed include sets in `doc/ARCHITECTURE.md` and `tools/check_layers.py`.
- Splitting headers is behavior-preserving: aliases/umbrella includes remain where required for current callers during Phase 2; no runtime behavior or public ABI layout changes without an ADR/ABI review.

### 4. Public struct layout and reserved-field policy

- Public struct layouts are part of the binary ABI. Existing `_reserved_*` fields are **never** repurposed for a different meaning or removed without a documented ABI break; new fields are only appended/added in a new ABI policy revision. Callers must not read or write `_reserved_*` slots directly and must initialize through the default-init helpers.
- Platform hooks/pools stay injected internally by hosted builds; the public `litenpu_device_cfg_t` keeps its reserved binary-compat slots, while the internal `litenpu_device_cfg_t` in `litenpu_bo.h` names the concrete fields (`cmdq_ring_order`, `override_dma_timeout`, `max_inflight_dma_cores`, `pools`, `platform_hooks`, etc.).
- `litenpu_model_cfg_t.copy_pkg_blob`, `enable_hw_baking`, `fallback_policy`, and `timeout_ms` remain public controls with the semantics in ADR-0007/0008/0011. `copy_pkg_blob` controls whether a loaded package blob is copied into model-owned storage (requires host allocator) or borrowed in place (caller must keep it valid for model lifetime).
- The public opaque `litenpu_context_t` typedef is now present in `driver/include/litenpu.h` (Phase 2 reserved handle), and the full API shape/thread-safety matrix is frozen in ADR-0007; public context function declarations/behavior land in Phase 5. Session APIs remain public stable sugar and must not be removed.
- Public API version policy is tracked in ADR-0010's version matrix. `LITENPU_DRV_VERSION` identifies the library driver version; package/plan/UAPI/backend vtable versions are independent and are not inferred from it.

### 5. ABI/header verification

Phase 2 exit deliverables (and current Phase 2 fixture status):

- Standalone C and C++ compile checks of `driver/include/litenpu.h` with strict warnings and only the public include directory; no internal header dependency.
- Public ABI layout snapshot fixture (`test/c_fixtures/phase2_abi_check.c`), `test/test_abi_compat.py` (10 tests passing: public header self-contained C/C++ compile, ABI snapshot, context typedef, removed `litenpu_linux_init`/auto-registration, symbol export, internal-header composition, backend ops/profile, current v5/v4 package/corruption, A-03 `--check`/tamper gate) and `test/test_capability_matrix.py` (10 tests passing: geometry/capabilities/diagnostics/spec/contract boundaries) are present and green in the current tree. Snapshot changes require explicit ABI review.
- Symbol export check of `driver/liblitenpu.map` / `liblitenpu.so`: only documented public symbols are exported; internal helper APIs (e.g. `litenpu_get_core_caps()`, `litenpu_bo_subview()`, `litenpu_onchip_alloc()`, `litenpu_linux_init()`) are not advertised as public API and are linkable only for internal/static-link users.
- Offline install/import check verifies only the public header is installed in external include output and no legacy/private headers leak (Phase 8 final packaging gate; Phase 2 establishes the header boundary).
- `python3 tools/check_layers.py` must remain at zero non-baselined findings; no absolute filesystem paths in headers/docs.

## Consequences

- Applications and adapters compile against one self-contained header and cannot accidentally depend on platform initialization or internal scheduler structures.
- Public ABI compatibility is explicitly protected by snapshot tests and reserved-field discipline; internal header splits can proceed without changing runtime behavior.
- `litenpu_context_t` becomes the public concurrency/execution unit in Phase 5 while existing session code remains source/behavior compatible as sugar.
- Phase 2 has landed the public `litenpu_context_t` opaque typedef (API shape frozen in ADR-0007), the A-03 single-source `spec/` + `tools/gen_contracts.py` + generated headers (`--check` passing), `test/test_abi_compat.py` (10 tests passing; tamper reverse gate, header/ABI, context typedef, symbol export, backend/profile, current v5/v4 package/corruption) and `test/test_capability_matrix.py` (10 tests passing; geometry/capabilities/diagnostics/spec/contract boundaries). Full context declarations/behavior and extended backend ops land in later phases (ADR-0006/0007); final offline install/import check is Phase 8.

## Alternatives Considered

- **Keep `litenpu_linux_init()` in the public header as a convenience**: rejected; it leaks platform registration and conflicts with auto-registration/backend-neutral public API; retaining the internal symbol preserves binary compatibility for existing linked objects.
- **Install internal headers or expose `litenpu_runner_t`/`slot` publicly**: rejected; locks in implementation details and contradicts A-19 execution-context naming; internal headers already serve static-link firmware/tests.
- **Remove `_reserved_*` fields immediately**: rejected; breaks the current binary layout of public structs before an ABI version transition; keeping them with strict no-touch policy preserves ABI while allowing future additive evolution.
- **Move package/BO/profile declarations without compatibility umbrellas**: rejected; would force unnecessary churn across concurrently developed runtime/backend/test code in Phase 2; umbrellas preserve behavior and include compatibility.

## Verification

- Compile `driver/include/litenpu.h` alone as C11 and C++ with `-Wall -Wextra -Werror` (`test/test_abi_compat.py`, 10/10 passing; fixture `test/c_fixtures/phase2_abi_check.c`).
- Build default Linux library and assert `litenpu_linux_init` is absent from public docs/examples and not declared in `litenpu.h`; assert `liblitenpu.so` export map contains only public symbols.
- Verify package/BO/profile split headers compile independently and `litenpu_driver.h`/`litenpu_hw_regs.h` compatibility umbrella includes still satisfy existing includes.
- Verify no internal header is referenced from `adapters/` or installed public include output; `python3 tools/check_layers.py` has zero non-baselined findings and `git diff --check` is clean.

## References

- `driver/include/litenpu.h`, `driver/include/internal/litenpu_{package,bo,profile,context,backend,linux,hw_regs,driver}.h`
- `driver/backends/linux_backends_init.c`, `driver/common/litenpu_bo.c`
- `test/c_fixtures/phase2_abi_check.c`, `driver/liblitenpu.map`
- `doc/ARCHITECTURE.md`, `doc/COMPATIBILITY.md`, `doc/adr/0007-context-ownership-and-threading.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md` §1.3.1, §1.2.3, Phase 2
