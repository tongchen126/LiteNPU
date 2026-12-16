# ADR-0009: Kernel UAPI Validation, Trust Boundary, and Narrow Bus Ops

- **Date**: 2026-12-16
- **Status**: Accepted
- **Deciders**: Phase 2 software refactor (IMP-ARCH, IMP-PLAT, IMP-RT, IMP-TEST, ORCH)
- **Related**: `driver/kernel/include/uapi/litenpu.h`, `driver/kernel/core/`, `driver/kernel/bus/`, `driver/backends/backend_npu_dev.c`, `doc/adr/0006-backend-ops-contract-and-registry.md`, `doc/adr/0008-allocator-bo-and-range-sync.md`, `doc/adr/0010-package-plan-diagnostics-and-abi-versioning.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md` (§1.3.5, §1.3.6, Phase 2/7)

## Context

The resident Linux NPU kernel driver (`driver/kernel`) exposes character devices (`litenpu_npu.ko`) over a UAPI header (`driver/kernel/include/uapi/litenpu.h`). `backend_npu_dev.c` is the sole Linux production backend (ADR-0004) and currently communicates via ioctl/mmap/poll. The kernel module builds its own core/bus (`npu_main.c`, `npu_mem.c`, `npu_graph.c`, `npu_queue.c`, `npu_ops.c`, `bus/npu_platform.c`, `bus/npu_pci.c`) plus a minimal shared freestanding subset from `driver/common` (`litenpu_internal.h`, `litenpu_bo.c`, `litenpu_scheduler.c`); it does **not** compile or link user-space `runner`/`session`/`compiler`/adapters.

Refactor constraints:

- Kernel must validate every user-provided descriptor, BO handle, and address range; user space is untrusted for physical addresses, CSRs, core IDs, and descriptor bounds.
- Kernel must not carry model/compiler/plan semantic policy: execution plans are compiled and validated per canonical runtime contracts; kernel only validates the hardware/UAPI descriptor/BO/relocation/ranges it is asked to execute and dispatches to hardware.
- Bus operations must stay narrow (probe/map/irq/dma/transfer/reset/cache/MSI); kernel core/submission/queue logic must not leak into bus files.
- Phase 2 freezes the UAPI/validation/trust-boundary contract and snapshots; kernel/bus/backend behavior hardening and MF-22..25 land in Phase 7.

Current tree facts (Phase 2 baseline):

- `NPU_UAPI_ABI_VERSION = 1u`; fixed limits `NPU_UAPI_MAX_CORES=8`, `NPU_UAPI_MAX_BINDINGS=8`, `NPU_UAPI_MAX_DESCS=65536`, `NPU_UAPI_MAX_RELOCS=4096`, `NPU_UAPI_MAX_BATCH=1024`, `NPU_UAPI_MAX_REPEAT=4096`.
- Logical spaces bindable 1..6 (`WEIGHTS`, `ARENA`, `INPUT`, `OUTPUT`, `AUX_KV`, `LUT`; 0=RAW, 7=ONCHIP); BO flags `HOST_RW`/`DEVICE_ONLY`/`RING_HINT`; BO sync directions `TO_DEVICE`/`FROM_DEVICE`; binding flags `READ`/`WRITE`/`NO_SYNC`; priorities `LOW`/`NORMAL`/`HIGH`; submit flags `SINGLE_TILE`/`KEEP_BASES`; batch flags `SPREAD`/`GROUP_FENCE`.
- ioctl request groups cover device query/stats, BO create/destroy/map/sync/import-export dmabuf, graph create/destroy, and submit/wait/submit_batch; structures are fixed-size/8-byte aligned and avoid exposing physical addresses/CSRs/core IDs.
- `driver/kernel/core/npu_graph.c` performs user descriptor/BO handle/address-range validation on its own UAPI path; kernel builds `litenpu_bo.c`/`litenpu_scheduler.c` from `driver/sources.mk` `LITENPU_DRIVER_KERNEL_SHARED_{SRCS,HDRS}`.
- Current UAPI has an ABI version query in `npu_ioc_device_info.abi_version`, but explicit per-structure version/size fields, full reserved-field validation policy, and 32/64-bit layout snapshots are Phase 2/7 deliverables.

## Decision

### 1. UAPI versioning, structure, and layout rules

- The UAPI is a versioned ABI (`NPU_UAPI_ABI_VERSION`, currently `1`). Every ioctl structure is fixed-size, fixed-width (`uint32_t`/`uint64_t`, explicit arrays), padded/aligned consistently for 32-bit and 64-bit user space and kernel builds; no `size_t`/`long`/pointer fields in UAPI structs.
- Version/query mechanism: users query device info (`npu_ioc_device_info.abi_version`, plus hardware ABI/geometry/features/capacity) before use. A user/kernel ABI mismatch returns a deterministic error (`ENOTTY`/`EINVAL` mapped to `LITENPU_ERR_BAD_ABI`/`LITENPU_ERR_BACKEND` in user space) and never interprets unknown layout.
- Future struct/field evolution follows this policy:
  - new fields append into reserved/zeroed space or use a new ioctl/structure version; structs carry explicit version/size or are governed by a documented per-ioctl ABI version;
  - reserved fields must be zero/ignored on input and zeroed on output by kernel; non-zero reserved bytes are rejected where documented to prevent information leaks/forward-compat ambiguity;
  - removing/reordering fields or changing semantics increments the UAPI ABI version; user/kernel headers remain a single snapshot source of truth (`driver/kernel/include/uapi/litenpu.h` copied/staged for kernel build; user space includes the same content) and are checked by snapshot tests.
- 32/64-bit layout assertions: compile-time/static-assert checks on structure sizes/offsets for native and 32-bit cross builds (RV32IMA user space + kernel/userspace headers); layout snapshots committed under tests; changes fail snapshot review.

### 2. Kernel validation and trust boundary

Kernel (`driver/kernel/core`) must independently validate all user input at syscall/ioctl entry, regardless of user-space runtime checks:

- **Descriptors**: descriptor count within `NPU_UAPI_MAX_DESCS`, each descriptor fixed 64B layout, valid opcode/fields/ranges, alignment/relocation offsets within descriptor/graph bounds, no overlap where prohibited, required features supported by device `feature_mask`, and graph size/relocation count within UAPI limits. Invalid descriptor/range returns deterministic error (`-EINVAL`/`-ERANGE` mapped to public negative error), never partial execution.
- **Relocations**: each relocation references an existing binding/handle in range, width (32/64), kind, target byte offset/range within descriptor/graph bounds; no overflow/wrap; dangling/invalid relocation rejected before hardware dispatch.
- **BO handles**: per-fd/per-device handle validation, ownership/quota checks, map offset/size bounds, dmabuf import/export validity, flags compatibility; invalid/freed/foreign handles rejected deterministically. Kernel owns per-fd BO isolation/quota accounting/cleanup on close/`SIGKILL` (existing behavior validated in tests).
- **Address ranges and bindings**: binding space ids 1..6 (or documented valid spaces), offset+size within BO bounds, access direction flags valid, sync direction valid; no physical addresses/CSR/core IDs accepted from userspace; kernel translates handles/ranges into hardware descriptors/base registers internally.
- **CommandRing/queue**: ring order/capacity boundaries, submission/wait timeout semantics, batch counts/repeats within limits, cancellation/watchdog/reset state safety; no kernel execution path reads user memory after validation/copy (copy-in descriptors/bindings into kernel-owned state before asynchronous execution).
- **No upper-layer semantics in kernel**: kernel must not implement/duplicate model package parsing, `ExecutionPlan` interpretation, layout/quantization/fallback policy, or adapter behavior. It receives immutable validated descriptor graphs/BO bindings from user space and executes them; plan validation remains in user-space runtime/compiler (ADR-0011), with kernel trusting only its UAPI-level structural validation. Shared code from `driver/common` is limited to minimal freestanding BO metadata/scheduler primitives via `driver/sources.mk`; kernel must never compile/link `runner`, `session`, `cpu_fallback`, `compiler`, or adapters.

### 3. Narrow bus ops contract

`driver/kernel/bus/` contains only platform/transport services behind narrow ops:

- `probe`/enumerate device resources (platform/DT/PLIC or PCIe BDF/BAR/MSI/VRAM);
- `map`/`unmap` MMIO/register windows and doorbells;
- `irq` setup/ack/mask and MSI vector handling;
- `dma` address translation/doorbell/ranges and H2C/C2H transfer (PCIe VRAM path) or shared-DRAM coherency helpers;
- `reset` (core/device reset assertions) and `cache` maintenance hooks where applicable;
- no queue scheduling, graph parsing, BO quota accounting, or UAPI request handling inside bus files; those belong to `core/` (`npu_main.c`, `npu_mem.c`, `npu_graph.c`, `npu_queue.c`, `npu_ops.c`).

`npu_platform.c` (RISC-V/DT/PLIC) and `npu_pci.c` (PCIe BAR/MSI/VRAM H2C/C2H) implement these narrow ops and must not include user-space runtime/compiler/adapter headers or `driver/common` runner/session. Backend delegation (`litenpu_kernel_backend_ops_t`, ADR-0006) is the only bridge to user space; user/kernel error translation maps ioctl/errno failures into the public negative error namespace and preserves deterministic timeout/reset semantics.

### 4. User/kernel header consistency and snapshot testing (Phase 2/7)

- User and kernel compile against the same UAPI header source snapshot; architecture lint forbids private CSR/descriptor headers in user-space backends/kernel core beyond the minimal shared contract.
- Phase 2 freezes this UAPI/validation/bus-ops contract and adds/extends snapshots: UAPI structure size/offset/ioctl-number checks for native and 32-bit builds, user/kernel header consistency check, negative trust-boundary tests (invalid counts, out-of-range BO/offsets, invalid/overflow relocations, bad flags/reserved, foreign/freed handles, malformed ioctls) at least host-compiled/testable level.
- Phase 7 implements/hardens kernel core/bus/backend behavior, MF-22..25 (submission/wait/fence/IRQ reductions, BO/ioctl/BO_SYNC reductions, range-aware cache maintenance, demo bare-metal alignment), and adds board-level cache/L2/IRQ/DMA verification to the Phase 8 `V-HW-FINAL` checklist (no board tests before Phase 8 per execution clarification E-01).
- Current tree: contract frozen in this ADR; UAPI structures/ioctl definitions and `npu_graph.c` validation exist; full structure version/size/reserved checks, layout snapshots, narrow-bus refactor cleanup, and trust-boundary tests are required deliverables of Phase 2/7. No RTL/CSR/CommandRing changes.

## Consequences

- Kernel remains a hard security boundary: malformed user descriptors/handles/ranges cannot reach hardware; user-space runtime/compiler bugs are caught structurally.
- UAPI evolution is documented/versioned and layout-stable across 32/64-bit platforms; snapshot failures block accidental ABI changes.
- Kernel stays small and freestanding-shareable; bus drivers stay narrow and testable independently of queue/plan logic.
- Phase 7 must add substantial validation/snapshot/trust tests and MF-22..25 changes; Phase 2 only freezes contract/headers, so no immediate kernel behavior change except header/doc alignment.

## Alternatives Considered

- **Trust user-space validated descriptors/BOs in kernel**: rejected; breaks security boundary and multi-process isolation; kernel must validate handles/ranges/descriptors itself.
- **Put full plan/model/layout validation in kernel**: rejected; bloats kernel, duplicates user-space runtime/compiler semantics, and conflicts with ADR-0011's compiler-emitted immutable plan; kernel validates only UAPI structure/memory safety.
- **Wide bus ops/pass-through raw MMIO to user space**: rejected; exposes physical addresses/CSRs, breaks isolation and platform portability; narrow bus ops keep hardware access in kernel.
- **Embed pointers/size_t in UAPI structs**: rejected; breaks 32/64-bit layout compatibility and user/kernel copy semantics.

## Verification

- Phase 2: header self-contained compile for user/kernel builds; 32/64-bit layout static assertions/snapshots; negative trust-boundary unit tests (host-compiled kernel validation where feasible); user/kernel header consistency check; architecture lint ensures kernel core/bus minimal dependencies and no user-space runtime/compiler/adapters; no absolute paths.
- Phase 7: host kernel/backend contract tests, PCIe mock tests, range-sync/cache unit tests, RV32 cross-compile; MF-22/23/24/25 metrics against §5.7 targets; board-level cache/L2/IRQ/DMA items verified in Phase 8 `V-HW-FINAL`.
- `python3 tools/check_layers.py` zero non-baselined findings; `git diff --check` clean; no RTL/TileEngine/CommandRing/CSR changes.

## References

- `driver/kernel/include/uapi/litenpu.h`, `driver/kernel/core/{npu_main,npu_mem,npu_graph,npu_queue,npu_ops}.c`, `driver/kernel/bus/{npu_platform,npu_pci}.c`
- `driver/backends/backend_npu_dev.c`, `driver/include/internal/litenpu_backend.h`, `driver/sources.mk`
- `doc/adr/0004-backend-uri-policy.md`, `doc/adr/0006-backend-ops-contract-and-registry.md`, `doc/adr/0008-allocator-bo-and-range-sync.md`
- `doc/20261216_litenpu_software_refactor_execution_plan.md` §1.3.5, §1.3.6, Phase 2/7
