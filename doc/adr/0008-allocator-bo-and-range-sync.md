# ADR-0008: Allocator Classes, Buffer Objects, Model Load Admission, and Range Sync

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 2 software refactor (IMP-ARCH, IMP-RT, IMP-PLAT, IMP-TEST, ORCH)
- **Related**: `driver/include/litenpu.h`, `driver/include/internal/litenpu_bo.h`, `driver/include/internal/litenpu_package.h`, `doc/adr/0002-runtime-build-profiles.md`, `doc/adr/0006-backend-ops-contract-and-registry.md`, `doc/adr/0007-context-ownership-and-threading.md`, `doc/adr/0011-tensor-layout-execution-plan-contract.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md` (§1.3.4, A-22, A-06, Phase 2/5/7)

## Context

LiteNPU spans hosted Linux (POSIX allocator/mmap/mutex hooks, PCIe VRAM or shared DRAM) and bare-metal RV32 (static pools, no `malloc`, direct CSR/MMIO/DMA, cache maintenance) with a kernel-shared minimal subset. The current runtime mixes memory services in large files: BO metadata/allocations live in `driver/common/litenpu_bo.c` (with static pools and weak platform hooks), model/workspace/BO views live in `litenpu_session.c`/`litenpu_runner.c`, package/plan metadata is allocated ad hoc, and `LITENPU_ERR_NO_MEM`/`LITENPU_ERR_POOL_EXHAUSTED` report failure only when a request happens to need a slot.

Refactor requirements:

- Define three explicit allocator classes (metadata pool, device/BO memory, per-context workspace suballocator) instead of a universal malloc/no-malloc assumption (ADR-0002).
- Make BO ownership, alignment, subviews, import/export, map/unmap, in-flight pinning, and precise range synchronization deterministic across profiles.
- Add **model-load device memory admission** (A-22): after parsing plan/constants, compare resident model requirements (weights/constants/metadata, excluding context workspace) against available device capacity reported by `litenpu_get_device_info()`; fail deterministically at load with required/available diagnostics, never defer to first run; support multiple resident models/reclaim/mmap reuse within device limits.
- Keep kernel/bus and bare-metal behavior in scope for Phase 5/7 while freezing the contract in Phase 2.

## Decision

### 1. Three allocator classes (frozen contract)

| Allocator class | Owns / allocates | Hosted profile | Bare-metal/static profile | Failure semantics |
|---|---|---|---|---|
| Runtime metadata pool | `litenpu_device_t`, BO metadata slots, model/session/context handles, layer/IO descriptor arrays, runner graph/descriptor handles if pooled, async/fence bookkeeping | Injected host allocator hooks (`litenpu_platform_hooks_t.host_alloc/host_free`), or explicit caller pools | Caller-supplied static pools (`litenpu_pool_cfg_t`: device storage, BO slots, job slots, command rings, static arrays) with zero `malloc` | `LITENPU_ERR_POOL_EXHAUSTED`/`LITENPU_ERR_NO_MEM` deterministically; no hidden growth outside configured strategy |
| Device / BO memory allocator | 64B-aligned DMA-capable/device BO backing memory; partitioned address spaces: public usage RAW/WEIGHTS/SCRATCH/INPUT/OUTPUT mapped to internal spaces `RAW=0`, `WEIGHTS=1`, `ARENA=2`, `INPUT=3`, `OUTPUT=4`, `AUX_KV=5`, `LUT=6`, `ONCHIP=7`, `CMDQ_RING=8`; import/export/map/unmap | Backend ops (`mem_alloc64/mem_free64/mem_sync64`) plus backend map/import/export; kernel-validated handles on `npu://` | Backend ops for `baremetal://` (static DDR arena + on-chip BRAM bump allocator) | Alignment/size/range/partition validation errors (`LITENPU_ERR_ALIGNMENT`, `LITENPU_ERR_INVALID_ARG`, `LITENPU_ERR_BOUNDS`); exhausted capacity `POOL_EXHAUSTED`/`NO_MEM`/OOM; map/import/export unsupported returns deterministic error |
| Context workspace suballocator | Per-context (and per-session sugar) arena/scratch/staging/on-chip workspace; execution-plan workspace and tile pipeline buffer copies (`pipe_depth` dependent per ADR-0011); staging for strided/quantized IO | Backend/device BO memory or injected host memory; per-context isolation; optional static arena/staging buffers via context/session config | Explicit static pool/arena capacity; no `malloc`; context config reserves workspace slices | `LITENPU_ERR_ARENA_TOO_SMALL`/`LITENPU_ERR_BOUNDS`/`LITENPU_ERR_NO_MEM` before execution; no cross-context workspace sharing |

Rules:

- Hidden `g_static_*` business access, `preferred_core`, and scattered `#ifdef LITENPU_PROFILE_*` allocation logic are removed in Phase 5; allocation strategy is explicit via allocator/pool configuration (ADR-0002). Phase 2 only freezes interfaces/contracts and behavior-preserving skeletons; Phase 5 implements the interface and removes baseline exceptions.
- No POSIX/Linux allocation or environment APIs (`malloc`, `free`, `getenv`, `fopen`) inside OS-free `driver/common` core; hosted services come through injected hooks/backend ops, bare-metal uses static pools. `litenpu_model_load_file()` is a platform file-IO helper with documented host allocator requirement.
- All public/internal physical DMA addresses are 64-bit `litenpu_dev_addr_t` (`uint64_t`), never `size_t`/`uintptr_t`; sizes/alignments use 64-bit arithmetic. Alignment is 64B (`LITENPU_ALIGN_BYTES`) for packages, arenas, BOs, `bo_offset`, and CommandRing descriptors.

### 2. BO ownership, alignment, and lifecycle

- Root BOs are allocated 64B-aligned and padded with `LITENPU_PAD64`; `size_bytes == 0` or invalid partition/usage is rejected (`LITENPU_ERR_INVALID_ARG`). `litenpu_bo_size()` returns requested logical size, not padded backing size.
- Ownership rules follow ADR-0007: caller-allocated BOs freed by caller; device/model/context-created BOs owned by parent; subviews share root storage and reference-count root; imported external BOs own metadata only; backing memory stays caller-owned. All BO metadata/subview refcount updates are serialized under the device lock; content access is caller-synchronized.
- In-flight pinning: any BO referenced by a submitted async/batch/graph job is pinned from submit until fence completion/failure/cancel-drain. `litenpu_bo_free()` on a pinned/root-with-subviews BO returns `LITENPU_ERR_BUSY`; freeing roots with live subviews is rejected rather than dangling. Destroying a parent waits/retires in-flight work and releases its owned BOs.
- `litenpu_bo_subview()` enforces 64B `offset_bytes` alignment and bounds within parent; supports offsets >4 GiB; subview inherits partition/space identity rules.
- `litenpu_bo_import_external()` wraps caller-supplied DMA address/host pointer/size as root metadata; supports subviews/sync; free releases metadata only.
- On-chip scratchpad (`ONCHIP`, address space 7) is per-core BRAM with bump allocation (`litenpu_onchip_alloc/reset/avail_bytes`); no host mapping guaranteed (`host_ptr` may be `NULL` for remote on-chip); sync/import rules reject invalid on-chip cases (e.g. sync returns `LITENPU_ERR_INVALID_ARG`).
- Kernel backend (`npu://`) allocates/maps BOs via UAPI; user handles are opaque per-fd handles validated by kernel; dmabuf import/export map to kernel BO operations. Backend must not expose physical addresses/CSRs to user space.

### 3. Precise range synchronization and coherency

`litenpu_bo_sync(dev, bo, dir)` and `litenpu_bo_sync_range(dev, bo, offset_bytes, size_bytes, dir)` are the public coherency contract:

- `dir` must be a non-zero combination of `LITENPU_SYNC_TO_DEV` (`1<<0`) and `LITENPU_SYNC_FROM_DEV` (`1<<1`); any other bits/zero returns `LITENPU_ERR_INVALID_ARG`.
- `size_bytes == 0` in `sync_range` is a deterministic no-op returning `LITENPU_OK` (after argument validation); `[offset_bytes, offset_bytes + size_bytes)` must lie within the BO's logical size, else `LITENPU_ERR_BOUNDS`; overflow/wrap rejected.
- Sync/range sync of on-chip or freed/invalid BO returns `LITENPU_ERR_INVALID_ARG`; sync must respect subview base+offset.
- Backend coherency contract (`mem_sync64` / kernel `NPU_BO_SYNC`):
  - **Device-local VRAM (`mem_is_device_local == 1`)**: `TO_DEV` performs H2C DMA, `FROM_DEV` performs C2H DMA over the exact range.
  - **Shared DRAM (`mem_is_device_local == 0`)**: `TO_DEV` cleans CPU D-Cache (and range L2 cache when present); `FROM_DEV` invalidates/flushes L2 and CPU D-Cache per platform rules. Native-port DMA bypasses CPU/L2 caches; sync boundaries are graph/fallback boundaries only, never inside a tile loop.
  - Backends preserve exact-range semantics (no whole-BO sync required for correctness, though implementations may coalesce internally) and report failures deterministically.
- Runtime MF-16 requirement (Phase 5): merge dirty/needed ranges, skip unused on-chip BO sync, reduce BO count and total `BO_SYNC` volume; `litenpu_bo_sync_range` is central to this optimization. Public callers remaining responsible for explicit sync are documented; device/library path syncs via backend when using BO views as allowed by session/context rules.

### 4. Model load device memory admission (A-22)

At `litenpu_model_load_buffer()`/`load_file()` (Phase 4/5 implementation; contract frozen now):

1. Parse and validate package/plan integrity (magic/version/CRC/bounds/overlap/sections; v6-only rules per ADR-0010/0012).
2. Compute the model's **resident device-memory requirement** from the plan memory/nodes/constants/weights/BO table: weights/constants/metadata/required on-chip reservation, **excluding** context workspace (workspace is charged when creating a context/run).
3. Query available device capacity via `litenpu_get_device_info()` (`mem_free_bytes`/`mem_total_bytes`/`onchip_total_bytes`) and enforce:
   - if requirement exceeds available capacity, return a deterministic OOM-class error (`LITENPU_ERR_NO_MEM` today; future dedicated `LITENPU_ERR_OOM` subclass/code may be added per ADR-0010 without renaming existing public codes) carrying required and available byte counts in the model last error / diagnostic path;
   - failure occurs at **load**, never deferred to first run/session execution.
4. Multiple resident models share the device budget; allocation/reclaim/mmap reuse is explicitly accounted. Model destruction releases owned BOs/device memory immediately; no hidden leak/cache prevents memory reuse.
5. `--strict-hw`/unsupported geometry or feature mismatch is still rejected before admission using `LITENPU_ERR_HW_CAPS_MISMATCH`; `hw_geometry` fingerprint check (ADR-0011) happens at load alongside capability check.
6. Static-pool/bare-metal profile must provide the capacity formula and worst-case reservation for representative models (A-06 plan budget); runtime workspace (`pipe_depth`/context count) is sized in context creation and reported by plan stats (ADR-0011 §5.7).

### 5. Static vs hosted capacity configuration

- **Hosted/Linux**: `litenpu_device_cfg_t` (public reserved slots/internal named fields) accepts optional static pools and platform hooks; by default Linux platform supplies `posix_memalign`-style host allocator + `pthread_mutex_t` hooks. `backend_cfg` carries backend-specific open parameters. Model/context workspace defaults to heap through hooks; explicit static buffers remain possible via config.
- **Bare-metal/static**: `litenpu_pool_cfg_t` provides device storage, BO slots, job slots, and per-core CommandRing arrays/addresses/order supplied by caller; default built-in static fallback pools exist but capacity limits must be documented and tested; zero `malloc`/`free`/`getenv`/locks. Fallback to dynamic allocation must never happen silently on bare-metal.
- Public `litenpu_device_cfg_t` keeps its reserved ABI-compat slots (`_reserved_pools`, `_reserved_hooks`, etc.) so layout stays stable; internal `litenpu_bo.h` names the concrete fields. Callers must use `litenpu_device_cfg_init_default()` and must not populate reserved fields directly.
- OOM/exhaustion error semantics and diagnostics are deterministic across profiles; no partial parent object is left reachable on failure.

### 6. Current tree facts and staging

- Current tree (Phase 2): `litenpu_bo.h` split from `litenpu_driver.h`; public `litenpu_bo_alloc()` uses public usage enum `RAW/WEIGHTS/SCRATCH/INPUT/OUTPUT`, internal `litenpu_bo_partition_t` adds `AUX_KV/LUT/ONCHIP/CMDQ_RING`; `litenpu_bo.c` implements 64B padding, subview refcount, import external, on-chip bump allocator, weak-hook leak (baselined), and range sync with bounds/no-op/invalid-BO checks; static pools for models/sessions/delegates are in `litenpu_session.c` (4 each) and async slots 4 bare-metal/no-allocator vs 8 hosted. Full metadata/workspace allocator interfaces, admission check, MF-16 range coalescing, and removal of `getenv`/weak hooks/hidden globals land in Phase 5; kernel/bare-metal bus hardening in Phase 7.
- Phase 3A/4 plan loader provides plan memory plan and `hw_geometry`/v6 package parse needed for admission; Phase 5 implements admission/allocator classes/workspace suballocator and MF-16; Phase 7 aligns kernel UAPI BO sync/import/export and bare-metal cache/IRQ semantics.
- No RTL/CSR changes.

## Consequences

- Memory behavior becomes explainable on both hosted and bare-metal: explicit pools/allocators, fixed 64B alignment, deterministic OOM/bounds errors, and range-accurate sync.
- Multi-model residency works predictably within device memory; users get load-time OOM with requirement/available values rather than delayed runtime failures.
- Runtime core remains OS-free; hosted services come only through explicit hooks/backend ops. Kernel validation and bare-metal static capacity remain independent of user-space convenience paths.
- Additional API/internal structs/changes must respect versioning (ADR-0010) and not break public struct layouts reserved slots.

## Alternatives Considered

- **Universal malloc/no-malloc assumption**: rejected; hosted needs allocation/locks and bare-metal cannot allocate; explicit three allocator classes serve both profiles (ADR-0002).
- **Defer OOM checks to first inference**: rejected; model load/overlay workflow needs deterministic failure before deployment; A-22 requires load-time admission with numbers.
- **Whole-BO sync always**: rejected; wastes bandwidth and obscures coherency; exact range sync plus runtime coalescing is required for MF-16 and shared DRAM cache correctness.
- **Drop static pools and require heap everywhere**: rejected; breaks bare-metal zero-malloc guarantees and existing firmware paths.
- **Allocate workspace in model instead of per-context**: rejected; violates model immutability and context concurrency/workspace isolation (ADR-0007).

## Verification

- Phase 2/3A: compile checks for public/internal BO headers and static assertions; range-sync/BO negative tests; `test_common_abi.py`/`test_v4_*` baseline; public header self-contained compile; architecture lint for freestanding rules.
- Phase 5: allocator/pool leak tests; model load OOM admission tests with required/available values (including multiple resident models); range-sync/cache unit tests (bounds, zero-size, direction, on-chip/freed rejection, subview/import); in-flight BO free returns `LITENPU_ERR_BUSY`; bare-metal RV32 build + static pool worst-case capacity formula; MF-16 BO/BO_SYNC/bytes metrics against §5.7 targets; sanitizer build where available.
- Phase 7: kernel/bare-metal range-sync/cache/IRQ/DMA contract tests and board-level verification listed for Phase 8 `V-HW-FINAL` (no board testing before Phase 8 per E-01).
- `python3 tools/check_layers.py` zero non-baselined findings; no absolute paths in added docs/tests.

## References

- `driver/include/litenpu.h`, `driver/include/internal/litenpu_bo.h`, `driver/include/internal/litenpu_backend.h`, `driver/common/litenpu_bo.c`, `driver/common/litenpu_session.c`
- `driver/backends/backend_npu_dev.c`, `driver/backends/backend_baremetal.c`, `driver/backends/backend_mock.c`
- `driver/kernel/core/npu_mem.c`, `driver/kernel/core/npu_graph.c`, `driver/kernel/include/uapi/litenpu.h`
- `doc/adr/0002-runtime-build-profiles.md`, `doc/adr/0006-backend-ops-contract-and-registry.md`, `doc/adr/0007-context-ownership-and-threading.md`, `doc/adr/0011-tensor-layout-execution-plan-contract.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md` §1.3.4, A-22, A-06, Phase 2/5/7
