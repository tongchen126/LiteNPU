# ADR-0007: Execution Context (`litenpu_context_t`) Ownership, Lifetime, and Threading

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 2 software refactor (IMP-ARCH, IMP-RT, IMP-ADP, IMP-TEST, ORCH)
- **Related**: `driver/include/litenpu.h`, `driver/include/internal/litenpu_context.h`, `driver/include/internal/litenpu_runner.h`, `doc/adr/0005-public-api-and-internal-headers.md`, `doc/adr/0008-allocator-bo-and-range-sync.md`, `doc/adr/0011-tensor-layout-execution-plan-contract.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md` (§1.3.3, A-19, Phase 2/5/6)

## Context

LiteNPU currently exposes opaque `litenpu_device_t`, `litenpu_bo_t`, `litenpu_model_t`, `litenpu_session_t`, and `litenpu_delegate_t` handles. Sessions own a private `litenpu_runner_t`, shape cache, async slots, and workspace; the scheduler uses internal `litenpu_sched_job_slot_t` job slots. The code has hidden global state (`g_static_*`, `preferred_core`) and a `session_cfg.thread_safe` lock, and async handles are an opaque per-session slot array.

Accepted A-19 architecture decision: align the public execution unit with mainstream execution contexts (`IExecutionContext` / OpenVINO `InferRequest` / VART Runner instance). A model is an immutable executable; the public execution context is `litenpu_context_t`, which owns workspace, BO references, in-flight state, and error state. `runner` and scheduler job `slot` are internal implementation names only. Phase 2 freezes the public handle typedef, API shape, and thread-safety matrix in this ADR; full behavior lands in Phase 5, and adapters switch in Phase 6.

## Decision

### 1. Naming and hierarchy (frozen in Phase 2)

- **`model` (`litenpu_model_t`)** — immutable executable after successful load: owns package/plan metadata, constant/weight BOs, IO descriptors, and execution plan (v6 target per ADR-0010/0011); shareable across contexts and concurrent read-only queries.
- **`litenpu_context_t`** — the public **execution context** handle (semantics equivalent to `IExecutionContext` / `InferRequest`). It owns per-execution workspace/arena, BO references/bindings, pending/submitted request state, cancellation/error state, and completion fences. It is created from a model. **Public API must not use the word `slot`**.
- **`runner` (`litenpu_runner_t`)** — **internal** plan executor, never exposed in public API/header. It carries execution plan execution state, baked descriptor storage, and internal step state under the owning context/session.
- **`session` (`litenpu_session_t`)** — public **stable convenience sugar** (not legacy): conceptually one model + one implicit `litenpu_context_t`. Existing `litenpu_session_*` APIs remain supported and map `run_async`/`poll`/`wait`/`batch` to that implicit context. New adapter/demo code must use `litenpu_context_t`.
- **Internal scheduler job slot (`litenpu_sched_job_slot_t`)** — device-owned scheduler bookkeeping; pinned while in flight; never exposed to callers; may remain named `slot` in internal headers.

### 2. Frozen public API shape (A-19)

All execution entry points take a context as their first argument; `device`/`model` do not appear as arguments to execution calls. The following public names and signatures are frozen for Phase 2 and implemented in Phase 5:

```c
typedef struct litenpu_context litenpu_context_t; /* opaque public typedef */

void litenpu_context_cfg_init_default(litenpu_context_cfg_t *cfg);
int  litenpu_model_create_context(const litenpu_model_t *model,
                                  const litenpu_context_cfg_t *cfg,
                                  litenpu_context_t **ctx_out);
void litenpu_context_destroy(litenpu_context_t *ctx);
int  litenpu_context_bind_io(litenpu_context_t *ctx,
                             /* named input/output binding + static shape validation */);
int  litenpu_context_run(litenpu_context_t *ctx,
                         const litenpu_tensor_view_t *inputs, uint32_t num_in,
                         litenpu_tensor_view_t *outputs, uint32_t num_out,
                         litenpu_run_stats_t *stats_out);
int  litenpu_context_run_async(litenpu_context_t *ctx,
                               const litenpu_tensor_view_t *inputs, uint32_t num_in,
                               litenpu_tensor_view_t *outputs, uint32_t num_out,
                               litenpu_async_handle_t *handle_out);
int  litenpu_context_poll(litenpu_context_t *ctx, litenpu_async_handle_t handle);
int  litenpu_context_wait(litenpu_context_t *ctx, litenpu_async_handle_t handle,
                          uint32_t timeout_ms, litenpu_run_stats_t *stats_out);
int  litenpu_context_cancel(litenpu_context_t *ctx, litenpu_async_handle_t handle);
int  litenpu_context_run_batch(litenpu_context_t *ctx,
                               const litenpu_batch_item_t *items, uint32_t num_items,
                               uint32_t flags, litenpu_run_stats_t *stats_out);
const char *litenpu_context_last_error(const litenpu_context_t *ctx);
```

- `litenpu_context_bind_io()` supports named input/output binding and performs **static shape/type/layout validation** against model IO metadata; it returns deterministic errors (`LITENPU_ERR_INVALID_ARG`, `LITENPU_ERR_UNSUPPORTED_DTYPE`, etc.) before execution.
- `litenpu_context_cfg_t` uses `*_init_default()` and has reserved fields for future additive options (including a possible stream object). Adding an explicit stream later must not break the v1 ABI (reserved field/semantic extension; see alternatives).
- **No explicit `stream` object** is introduced in v1: the concurrency unit is the context, matching OpenVINO/TFLite usage. Concurrency is achieved with multiple contexts on one shared model.

### 3. Concurrency and ordering rules (frozen semantics)

1. **N contexts concurrent safe**: A single immutable `model` may create `N >= 1` contexts that may execute concurrently; each context has isolated workspace/BO references/in-flight state. Concurrent execution across contexts must be race-free and produce 0-ULP-identical results to serial execution.
2. **Same context in-order**: All operations submitted through one context are ordered in submission order. A context does not execute two inference requests concurrently.
3. **Concurrent submit on same context returns `LITENPU_ERR_BUSY`**: If a caller submits a second request on a context that still has an in-flight/cancellable request, the call must return `LITENPU_ERR_BUSY` deterministically. **No silent queueing and no implicit serialization lock**. Callers wait/poll/cancel or use another context.
4. **No explicit stream**: Concurrency/ordering is expressed by contexts. If future hardware/API needs streams, use reserved `litenpu_context_cfg_t` fields incrementally without ABI break; do not overload context ordering.
5. **Async / batch / multi-step / fence**:
   - Async submission returns `litenpu_async_handle_t`; poll returns `LITENPU_POLL_PENDING`/`LITENPU_POLL_DONE`/error; wait returns stats or timeout (`LITENPU_ERR_HAL_TIMEOUT`); wait/cancel on unknown/stale/completed handles returns deterministic `LITENPU_ERR_JOB_NOT_FOUND`/`LITENPU_ERR_BUSY` as specified by runtime contract.
   - `timeout_ms == 0` uses context/model/device default timeout (current default 5000 ms).
   - Cancellation is best-effort at safe points; after cancel/destroy, no completion may mutate caller buffers or refer to freed BOs.
   - `run_batch()` processes `num_items` items in submission order within the context, bounded by workspace/async capacity; `LITENPU_BATCH_FLAG_DMA_COHERENT_IO`, `SPREAD`, `GROUP_WAIT` validity/forwarding rules are documented by runtime (current session layer forwards only coherent-IO; actual forwarding/capability lands with runtime/backend work).
   - Error propagation: the failing call returns its negative `LITENPU_ERR_*`; `litenpu_context_last_error()` retains a context-local message for the last failing operation and is cleared by a subsequent successful operation; errors do not leak across contexts.

### 4. Thread-safety matrix (object/class rules + target tests)

The matrix below is normative. Class labels map to `litenpu_context_thread_safety_t` in `driver/include/internal/litenpu_context.h`: `CALLER_SERIALIZED`, `INTERNAL_LOCKED`, `IMMUTABLE`.

| Object / class | Thread-safety rule | Class | Target tests |
|---|---|---|---|
| `device` (`litenpu_device_t`) | **Concurrent-safe**. Backend/device locks (injected `platform_hooks` mutex on hosted, freestanding spinlock/no-lock single-thread rules on bare-metal) serialize device-wide scheduler/BO metadata and backend calls. `litenpu_close()` only after all child objects/in-flight work complete. | `INTERNAL_LOCKED` | `test_context_concurrency.py::test_device_concurrent_queries_and_bo_sync`, existing Linux/mock device tests |
| `model` (`litenpu_model_t`) | **Concurrent read-only safe** after `load` returns. Immutable; shared by N contexts/sessions; `litenpu_model_create_context()` and IO queries callable concurrently. Destroy only after all contexts/sessions are destroyed. | `IMMUTABLE` | `test_context_concurrency.py::test_model_concurrent_readonly_and_create_context` |
| `litenpu_context_t` | **NOT thread-safe**; intended for one thread or caller-serialized use. Concurrent submit on the same context returns `LITENPU_ERR_BUSY`; multiple contexts are the supported concurrency path. | `CALLER_SERIALIZED` | `test_context_concurrency.py::test_n_contexts_concurrent_0ulp`, `test_same_context_concurrent_submit_returns_busy`, `test_context_workspace_isolation`, `test_context_destroy_inflight_semantics` |
| `bo` (`litenpu_bo_t`) | **Sync API concurrent-safe** (`litenpu_bo_sync`/`sync_range` serialized by device lock/backend); **content access is not synchronized** — callers must call sync and ensure no concurrent CPU access while DMA/in-flight use is active. Free of in-flight/pinned BO fails deterministically (`LITENPU_ERR_BUSY`); subview reference counts root atomically under device lock. | sync `INTERNAL_LOCKED`; content `CALLER_SERIALIZED` | `test_context_concurrency.py::test_bo_concurrent_sync_content_not_guaranteed`, range-sync tests |
| `session` (`litenpu_session_t`) | **1-context stable sugar**. When `session_cfg.thread_safe` is true and mutex hooks exist, session lock serializes calls as before; conceptually maps to one implicit context, so concurrent `run_async`/call handling follows context rules (backpressure returns `LITENPU_ERR_BUSY`). Independent sessions on one model may run concurrently. | `INTERNAL_LOCKED` (hosted) / caller-serialized (no lock hooks) | `test_context_concurrency.py::test_session_single_context_sugar_equivalence`, existing `test_v4_*` session tests |
| internal `runner` / scheduler job slot | Owned by one context/session or device pool; caller-serialized/protected by owner lock; in-flight slots pinned from submit to fence completion/failure; never exposed. | `CALLER_SERIALIZED` (internal) | `test_v4_mf01_runner_baking.py`, scheduler/BO tests, `test_context_concurrency.py` workspace isolation |
| kernel job/BO state | Kernel-arbitrated per-fd state; isolated across processes; bounded by quotas; cleanup on close/exit; user/kernel boundary validates handles/ranges (ADR-0009). | kernel-managed | `test_v4_kernel_graph_and_uapi.py`, kernel host tests |

Additional required Phase 2 exit check: a public header self-contained compile/C++ test covering the new `litenpu_context_t` typedef/handle (`test/test_abi_compat.py::test_public_header_self_contained_context_compile`, present and passing as part of the 10/10 green `test_abi_compat.py` suite).

### 5. Ownership and lifetime

Ownership hierarchy (also documented in `driver/include/internal/litenpu_context.h`):

- **Device** owns backend context, scheduler job-slot pool, BO metadata pool, per-core CommandRing state, platform hooks/mutex. Must outlive models, contexts, sessions, delegates, BOs, and in-flight work.
- **Model** is returned by `litenpu_model_load_buffer/file()` and destroyed by `litenpu_model_destroy()`. Must outlive all contexts/sessions created from it. Immutable after load; owns copied/pinned package metadata, execution plan/tensor descriptors, constants, weights, epilogue descriptors, and per-model BOs.
- **Context** is created via `litenpu_model_create_context()` and destroyed via `litenpu_context_destroy()`. Owns its workspace suballocator, IO bindings/BO views, async state, error message buffer, descriptor references, and in-flight fences. Destroy waits for/retires in-flight work; it releases context-owned workspace/BO references but does not destroy the model/device. Caller-visible in-flight buffers must not be used after destroy without re-binding/allocating.
- **Session** owns one internal runner/context, shape cache, async-slot array, staging/BO subviews; `litenpu_session_destroy()` waits for/retires in-flight async slots and releases owned resources. Must be destroyed before its model/device.
- **BOs**:
  - caller-allocated root BOs are freed by caller via `litenpu_bo_free()`; model/context/session-created BOs are owned by that parent and released on parent destruction;
  - subview BOs share root storage and reference-count the root until freed;
  - imported external BOs own metadata only; backing memory stays caller-owned;
  - in-flight BOs are pinned/reference-counted from submit until completion/failure; free of pinned BO returns `LITENPU_ERR_BUSY` (no use-after-free);
  - range sync/coherency follows ADR-0008.

#### `copy_pkg_blob` lifetime distinction

`litenpu_model_cfg_t.copy_pkg_blob` defines package blob ownership at load:

- **`copy_pkg_blob == true`**: the loader copies the package blob into model-owned memory using the injected host allocator. The caller may release/free the original blob immediately after successful load. If no host allocator exists, load fails deterministically with `LITENPU_ERR_NO_MEM` (current behavior). `litenpu_model_load_file()` forces copy semantics and requires host file/allocator support.
- **`copy_pkg_blob == false`**: the model references the caller-provided blob in place (zero-copy/bare-metal static path). The caller must keep the blob valid, unchanged, and resident for the entire model lifetime (until `litenpu_model_destroy()`). Default is `true` when a host allocator hook exists (hosted/Linux) and `false` when no host allocator exists (bare-metal static profile), matching current behavior.
- In both cases model metadata/plan state after load is immutable; `litenpu_model_load_buffer()` only validates integrity and does not require matching hardware; hardware/feature/geometry validation occurs when creating a context/session (Phase 4/5 plan loader includes `hw_geometry` fingerprint/feature check per ADR-0011).

### 6. Descriptor ownership and in-flight lifetime (baked vs stream)

- **Baked descriptors/graphs** are built during runner/context creation/planning into baked storage (`desc_buf`: caller-supplied `static_desc_buf`, runner heap buffer, or static fallback pool). They remain immutable for repeated/async submissions and are referenced by `litenpu_cmd_graph_t` (`descriptors`, relocation table, kernel graph handle). Ownership class `LITENPU_DESC_OWNER_RUNNER_BAKED` or `LITENPU_DESC_OWNER_CALLER_STATIC`: if caller supplies `static_desc_buf`, caller owns that storage and must keep it valid for runner/context lifetime; runner owns heap/static-pool storage and releases kernel graph handles on destroy. Callers must not retain descriptor pointers past context/session destruction.
- **Stream descriptors** are transient descriptors emitted layer-by-layer into a separate stream scratch buffer (`stream_desc_buf`, or dedicated `static_stream_descs` in static profile) and flushed/submitted immediately. Valid only for the current flush/submission call (`LITENPU_DESC_OWNER_RUNNER_STREAM`); never retained across public API calls or referenced by async/prepared graphs. Baked and stream storage are disjoint in all profiles; code must not alias them or release one via the other's owner.
- **In-flight pin/refcount**: any descriptor graph/BO referenced by submitted async/batch work is pinned until completion/failure/cancel-drain. Destroy/timeout/cancel/reset must drain or retire in-flight entries deterministically; orphaned scheduler slots/BO refs are cleaned without touching caller memory after return. Kernel graph handles are destroyed with the owning runner/context.
- **No aliasing**: transfer of ownership is explicit; `static_desc_buf` borrow never transfers ownership; session/context cleanup never frees caller static memory.

### 7. Current implementation status and staging

- **Current tree (Phase 2 baseline)**: `litenpu_session_t` + opaque `litenpu_async_handle_t` + internal `litenpu_runner_t`/`litenpu_sched_job_slot_t`; `litenpu_session_cfg_t.thread_safe` implements per-session locking; `litenpu_runner.c` has separate `desc_buf`/`stream_desc_buf` (MF-01); `copy_pkg_blob` semantics as above. `litenpu_context.h` is documentation/contract-only (opaque typedef guards/enums, no behavior change). Hidden `g_static_*`/`preferred_core` and weak hooks remain to migrate/remove in Phase 5. The public `litenpu_context_t` opaque typedef is present in `driver/include/litenpu.h` (ADR-0007 API shape/thread-safety matrix frozen; public context function declarations/behavior land in Phase 5; no public context functions/implementation types are declared yet). Full context behavior, concurrency tests (`test_context_concurrency.py`), and workspace isolation land in Phase 5; adapters switch from session to context in Phase 6.
- **Phase 2**: freeze this ADR; public opaque `litenpu_context_t` typedef present in `driver/include/litenpu.h`; internal `litenpu_context.h` contract complete; self-contained header compile/ABI test covering the typedef present and passing (`test/test_abi_compat.py`, 10/10 green). Behavior change remains out of scope except the additive typedef.
- **Phase 5**: implement context/workspace/lifetime/async/batch/cancel semantics, remove hidden globals/`getenv`/weak hooks as applicable, replace session internals with 1-context sugar while preserving behavior, run `test_context_concurrency.py` and session equivalence tests.
- **Phase 6**: adapters use `litenpu_context_t` per infer-request, share model; no new `litenpu_session_*` call sites.
- **No RTL changes** in any phase.

## Consequences

- Callers get a mainstream concurrency model: N independent contexts on one immutable model, no explicit streams, deterministic `LITENPU_ERR_BUSY` on same-context concurrent submission, clear caller-serialized context rule.
- Session remains supported without being legacy; migration can be incremental per adapter/demo.
- Descriptor/BO lifetimes are explicit, preventing use-after-free during async/cancel/destroy and clarifying `copy_pkg_blob` zero-copy vs owned-blob paths.
- Phase 5 must implement and test all context/ownership semantics; Phase 2 only freezes contract + public typedef/API shape, so no behavioral regression is introduced early.

## Alternatives Considered

- **Expose `slot` directly or keep `runner` public**: rejected; leaks implementation and conflicts with A-19 mainstream execution-context naming.
- **Introduce an explicit `stream` object now**: rejected; mainstream LiteNPU targets (ORT/ET request-level concurrency) map naturally to contexts; future stream can be added via reserved context cfg fields without ABI break.
- **Implicitly queue/serialize concurrent submits on one context**: rejected; hides backpressure and makes timeout/cancel semantics ambiguous; deterministic `LITENPU_ERR_BUSY` is testable.
- **Make context internally locked like session**: rejected; contexts are the per-thread execution unit and should not pay lock cost or silently serialize; callers share model and create one context per worker. Session sugar retains its `thread_safe` compatibility lock.
- **Alias stream/baked descriptor storage or let model own session scratch**: rejected; introduces use-after-free/owner confusion across async submissions and static buffers.

## Verification

- Phase 2: `litenpu.h` self-contained C/C++ compile + ABI snapshot covering `litenpu_context_t` typedef; `python3 tools/check_layers.py` zero non-baselined findings; ADR-0007 cross-check against ADR-0006/0010/0011.
- Phase 5: `python3 -m unittest test.test_context_concurrency -v` covering N-context concurrent 0-ULP, same-context concurrent submit `LITENPU_ERR_BUSY`, destroy-with-in-flight semantics, workspace isolation, model concurrent read/create, device concurrent info/BO, BO sync/content rule, session sugar equivalence; plus public header compile test and sanitizer runs where available (ASAN/UBSAN; TSAN optional).
- Phase 6: adapter concurrency/multi-request tests verify per-request context, shared model, no session call sites added.
- Phase 8: final verification includes context ownership/threading checks and board-level 0-ULP only at `V-HW-FINAL`.

## References

- `driver/include/litenpu.h`, `driver/include/internal/litenpu_context.h`, `driver/include/internal/litenpu_runner.h`, `driver/include/internal/litenpu_session.h`
- `driver/common/litenpu_session.c`, `driver/common/litenpu_runner.c`, `driver/common/litenpu_scheduler.c`, `driver/common/litenpu_bo.c`
- `doc/adr/0005-public-api-and-internal-headers.md`, `doc/adr/0008-allocator-bo-and-range-sync.md`, `doc/adr/0011-tensor-layout-execution-plan-contract.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md` §1.3.3, A-19, Phase 2/5/6
