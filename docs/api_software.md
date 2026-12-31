# LiteNPU Software & Runtime API Reference

Reference for software APIs a LiteNPU deployment touches: the public C11 library
(`liblitenpu`), the internal/static-link runtime API, the Linux kernel UAPI, the framework
adapters, and the package binary ABI shared with firmware and the production PCIe boot ROM.
The production runtime lives in `driver/`; the former soft-core runtime was removed in the
Phase 3B clean build. Phases P1–P9 are committed (P1 `4dcd0dc`, P2 `141e6cf`, P3 `3671062`,
P4 `45b2a1b`, P5 `6fea21c`, P6 `81be8df`, P7 `2e5d7ab`, P8 `b785924`, P9 `c5d2920`); Phase 10
cleanup (P10.S1 guard/test/dead-code/rule-dedup) and documentation closeout (P10.S2) are
complete and staged for the final Phase 10 commit of this refactor series; final phase-exit
verification (`V-STATIC-P10`/`V-SIM-P10`/`PERF-P10`) and the Phase 10 commit remain integrator-owned
(see git history and phase reports; no P10 commit hash is claimed here). See
[`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) for the commit table,
P10.S1 dead-code/rule-dedup audit, and kept/rejected compatibility surfaces.

The production v6 runtime executes through the mechanical serial `ExecutionPlan` executor
(`litenpu_executor.c`), runner sync/async/batch/baking/static-descriptor execution, the public
`litenpu_context_*` execution context API (`litenpu_session_*` remains thin sugar over the shared
execution core), model-owned shared BOs, admission/isolation with `litenpu_load_diag_t`,
BO pin/destroy lifetime, scheduler priority/aging/cancel/timeout/watchdog/core-reset/ONCHIP
affinity/reservation/binding and reset-generation isolation, exact `DMA_COHERENT_IO` external
sync-skip semantics, explicit pool/config/registry interfaces, range-aware sync, fused staging,
capability/direct-IO paths, and the frozen C CPU fallback. `-9 LITENPU_ERR_UNSUPPORTED_OP` is
reserved for genuine capability/contract gates. Host/software verification is host-only; final phase-exit gate status is integrator-owned and not asserted here. Board
hardware timing/verification is out of scope and not claimed.

Sources of truth used for this document (paths relative to the repository root):

| Area | Authoritative file |
|---|---|
| Public user-space C11 ABI | `driver/include/litenpu.h` |
| Internal (static-link only) API | `driver/include/internal/*.h` (`litenpu_bo.h`, `litenpu_package.h`, `litenpu_plan.h`, `litenpu_reloc.h`, `litenpu_plan_loader.h`, `litenpu_context.h`, `litenpu_profile.h`, `litenpu_backend.h`, ...) |
| Kernel UAPI (ioctl) | `driver/kernel/include/uapi/litenpu.h` |
| Package / I/O binary ABI | `driver/include/internal/litenpu_plan.h` / `litenpu_plan_loader.h` / `litenpu_reloc.h` / `litenpu_package.h` (v6-only schema; `software/include/litenpu_abi.h` mirrors the v6-only ABI/boot-ROM constants) |
| Descriptor wire contract (Phase 6) | `spec/plan_contract.json` -> `tools/gen_contracts.py` generated `compiler/_hw_desc_contract_gen.py` / `driver/include/internal/litenpu_hw_desc_contract_gen.h` (64B `HWTileDesc` 16×u32 fields/bitfields/evaluator/rule tables; `--check` guarded) |
| Retained production `software/` headers | `software/include/litenpu_abi.h`, `software/include/litenpu_hal.h` |
| Production PCIe boot ROM | `software/pcie_boot_rom/` (`litenpu.software.get_boot_rom_dir()`) |

`litenpu.software` exposes only `get_include_dir()` (for `software/include`) and
`get_boot_rom_dir()` (for `software/pcie_boot_rom`). Current-tree artifacts accept only v6
packages and are not compatible with pre-3B bitstreams or `.pkg.bin` packages; rebuild both
from this tree. Device URIs are canonical: `npu://` (Linux), `baremetal://` (bare-metal), and
test-only opt-in `mock://`.

Everything in this file is derived from those headers and the implementations that back them.
Where a demo README and the code disagree, the code wins and the difference is listed in
[§10](#10-documentation-drift-verified-against-source).

---

## 1. Scope and the Three Usage Modes

LiteNPU ships one model artifact (`.pkg.bin`, see [§5](#5-package-binary-abi-guarantees)) that is
executed by one of three software stacks. The artifact, the tensor-binding semantics, the status
codes and the package features are identical in all three; only the transport, the allocator and the
cache-maintenance path differ.

| Mode | Process context | Library / headers | Backends available | Typical URI |
|---|---|---|---|---|
| **Bare-metal** | Freestanding `rv32` firmware in the LiteX SoC (no MMU, no `malloc` in the default configuration) | `liblitenpu.a` built from `driver/` (public API + `backend_baremetal.c`) | `baremetal://` (canonical; `mock://` for opt-in host pre-verification) | `baremetal://0` |
| **RISC-V Linux** | RV32IMA Linux user space (musl), `liblitenpu.so` | `driver/include/litenpu.h` | `npu://` (`litenpu_npu.ko`, the sole Linux production backend), test-only opt-in `mock://` | `npu://` |
| **PCIe host** | x86_64/ARM64 Linux user space, `liblitenpu.so` | `driver/include/litenpu.h` *(identical header)* | `npu://` (kernel driver, the sole Linux production backend), test-only opt-in `mock://` | `npu://0`, `npu://0000:1f:00.0` |

What is shared across the three modes:

* **Package format** — current tree package ABI is **v6-only** (`LITENPU_PKG_ABI_VERSION=6`):
  128-byte `lp_pkg_v6_header_t` (magic `0x4E4E584C`, `abi_version=6`, `hw_geometry` fingerprint,
  required features, section directory) + versioned section directory (`EXEC_PLAN`, `TENSORS`,
  `STEPS`, `BUFFERS`, `TEMPLATES`, `RELOCS`, `NAMES`, `CONSTANTS`) with exactly one
  `ExecutionPlan`. `CONSTANTS` uses the LCP2 header/regions (weights, epilogue, params, aux,
  128-byte `LOP1` `OpRecord` records, 64-byte `V6IoRecord` I/O records) and `TEMPLATES` holds
  real 64-byte `HWTileDesc` descriptors patched by `lp_reloc_t` records. Package ABI is
  single-version: v4/v5/unknown versions are rejected before payload parsing with deterministic
  `LITENPU_ERR_BAD_ABI`; old `PackageHeader`/v5 layer descriptors/IO trailer/prepack readers/
  `serialize_package` are removed (ADR-0010/0011/0012, E-02/E-09).
* **Public API surface** — one `litenpu.h` for bare-metal, RISC-V Linux, and PCIe hosts
  (`driver/include/litenpu.h`); only the public header is installed. The public concurrency
  handle is the opaque `litenpu_context_t` execution context (ADR-0007 API shape implemented in
  Phase 5); `litenpu_session_t` remains stable sugar over one implicit context.
* **Tensor binding / layout / quantisation boundary** — `litenpu_tensor_view_t`
  (`driver/include/litenpu.h:436-469`, including `litenpu_tensor_view_init()`).
* **Status codes and capability bits** — `LITENPU_ERR_*` / `LITENPU_FEAT_*`
  (`driver/include/litenpu.h:44-85`).
* **Scheduling model** — current tree: immutable v6 model with validated runtime
  metadata and immutable shared model-owned BOs (weights/epilogue/constants for the canonical
  buffer slots), plus `litenpu_context_t` execution contexts (or session sugar) owning isolated
  workspace BOs, in-flight state, and error state. Distinct contexts on one model are
  concurrent-safe; operations within one context are in-order; concurrent submission on the same
  context returns `LITENPU_ERR_BUSY` (no silent queue and no implicit lock); there is no explicit
  stream. Execution is a mechanical serial `ExecutionPlan` executor in declared `steps[]` order
  on one selected core/CommandRing: `COMPUTE_HW` steps submit frozen relocated 64-byte
  `HWTileDesc` templates in declared order (contiguous HW segments coalesced into one job),
  non-HW steps run on the host CPU, `engine_id` is classification metadata only, `waits_on` and
  `access[]` are statically validated at load, and exact workspace access ranges are synced at
  HW segment boundaries (ADR-0007/0011/0013). On the kernel backend, per-segment graph handles
  are cached/reused per runner (created once warm; destroyed on teardown/stale invalidation) and
  `run_batch()` uses bounded up-to-W=4 chunks over grown-in-place workspace root slices with one
  `submit_batch_ext` call + one group-fence wait per chunk; direct/non-kernel async/batch and
  kernel async lazily grow bounded per-slot/per-window workspace slice views on eligible pure-HW
  single-segment paths, including kernel graph-cache and ONCHIP-layout models when growth is
  permitted (ONCHIP workspaces may demote to DDR ARENA/mixed shared-root fallback when admitted
  with fallback enabled; width-64 relocation plans, strict ONCHIP workspaces without fallback
  admission, and non-host-visible workspace roots stay depth-1/serial W=1 deterministically;
  memory-tight growth achieves fewer slices and exhaustion returns deterministic
  `LITENPU_ERR_BUSY`/`NO_MEM`).
  `tile_loop.pipe_depth > 0` is deterministically rejected with `LITENPU_ERR_UNSUPPORTED_OP` on
  frozen HW ABI v3 (no cross-tile pipelining claim).

---

## 2. Library Build and Link

### 2.1 Host / RISC-V Linux library

```sh
source env.sh                     # sets LITENPU_BUILD_DIR (default: build)
make -C driver all                # liblitenpu.a, liblitenpu.so, litenpu_diag
```

| Make target | Outputs | Defined at |
|---|---|---|
| `all` (default) | `liblitenpu.a`, `liblitenpu.so`, `litenpu_diag` | `driver/Makefile:95` |
| `tools` | `litenpu_diag` only | `driver/Makefile:97` |
| `ort_plugin` | `liblitenpu_ort.so` | `driver/Makefile:99` |
| `et_backend` | `liblitenpu_et.a` | `driver/Makefile:101` |
| `adapters` | both of the above | `driver/Makefile:103` |
| `clean` | removes objects and all library/tool artefacts | `driver/Makefile:140-141` |

Default output directory is `${LITENPU_BUILD_DIR:-build}/driver` (`driver/Makefile:25-36`); a
relative `OUT_DIR` is always resolved against the repository root, so `make -C driver` stays
repo-relative. Overridable variables: `OUT_DIR`, `CC`, `CXX`, `AR`, `EXTRA_CFLAGS`,
`EXTRA_CXXFLAGS`, `EXTRA_LDFLAGS`, `ORT_INCLUDE_DIR` (`driver/Makefile:15-23,54-76`).

| Artefact | Notes |
|---|---|
| `liblitenpu.so` | Linked with `-Wl,--version-script=driver/liblitenpu.map`, so **only** the documented public symbols are exported: `LITENPU_1.0` retains all 65 baseline symbols untouched (including the Phase 5 `litenpu_context_*`/`litenpu_model_create_context*` APIs, the public `litenpu_load_diag_*`/`litenpu_model_*` diagnostic/shared-weights helpers, `litenpu_get_hw_info`, and `litenpu_monitor_*`), and `LITENPU_1.1` adds the 6 Stage 1 BO API symbols (`litenpu_bo_alloc_ex`, `litenpu_bo_subview`, `litenpu_bo_write`, `litenpu_bo_read`, `litenpu_bo_alloc_caps`, `litenpu_bo_import_userptr`; `driver/liblitenpu.map`); everything else stays hidden (`-fvisibility=hidden`, `driver/Makefile:54`). |
| `liblitenpu.a` | Same objects, no version script: internal entry points (`litenpu_runner_*`, `litenpu_get_core_caps`, `litenpu_onchip_alloc`, `litenpu_bm_model_run_batch`, …) are linkable when the caller also includes `driver/include/internal/`. This is what bare-metal firmware uses. |
| `litenpu_diag` | Links against the shared library with `-Wl,-rpath,'$ORIGIN:$ORIGIN/../lib'` (`driver/Makefile:123-124`). |
| `liblitenpu_ort.so` | Linked with `-Wl,-z,nodelete` and `-Wl,-rpath,'$ORIGIN'` because ONNX Runtime keeps pointers into the plugin (`driver/Makefile:129-132`). |
| `liblitenpu_et.a` | C++17 static archive for ExecuTorch (`driver/Makefile:134-138`). |

Link line for an application:

```sh
${CC} -std=c11 -I driver/include app.c \
      -L "${LITENPU_BUILD_DIR:-build}/driver" -llitenpu -pthread -lm
```

Include paths by API layer:

| Layer | Include flags | Link |
|---|---|---|
| Public API | `-I driver/include` | `-llitenpu` (shared or static) |
| Internal/driver API (static link only) | `-I driver/include -I driver/include/internal` (add `-I driver/common` only when touching `litenpu_internal.h` internals) | `${LITENPU_BUILD_DIR:-build}/driver/liblitenpu.a` |
| Bare-metal firmware (RV32 demo) | `-I driver/include -I driver/include/internal -I driver/common -I <soc>/software/include -I <soc>/software/include/generated` | `driver/common/*.c` + `driver/backends/backend_baremetal.c` (see `deploy/baremetal/Makefile`) |
| ORT plugin | `-I driver/include -I adapters/onnxruntime` (+ `ORT_INCLUDE_DIR` if headers must be found manually) | `-llitenpu_ort -llitenpu` |

### 2.2 Kernel module

```sh
make -C driver/kernel KDIR="<kernel-build-dir>" \
     OUT_DIR="${LITENPU_BUILD_DIR:-build}/kernel_npu"
```

Produces `litenpu_npu.ko` (NPU character-device interface for card 0 plus indexed cards 1..15).
PCI and platform/device-tree attachment are both supported by the same module (`driver/README.md:31-38`).

### 2.3 Framework adapters

```sh
make -C driver ort_plugin et_backend                # in-tree plugins
make -C adapters/onnxruntime all                    # ort_plugin_runner_c / ort_runner
make -C adapters/onnxruntime OUT_DIR=build/rv32_ort DRV_DIR=build/rv32_drv CC=... AR=... runner_c
```

`adapters/onnxruntime/Makefile` targets: `all`, `plugin`, `runner_c`, `runner_cpp`, `clean`
(`OUT_DIR` defaults to `${LITENPU_BUILD_DIR}/ort_adapter`, `DRV_DIR` defaults to `OUT_DIR`).
ExecuTorch's runtime archive plus its runner are produced by `adapters/executorch/build_et_runtime.sh`
(`deploy/pcie_linux/README.md`, Stage F).

---

## 3. Public C11 API (`driver/include/litenpu.h`)

### 3.1 Constants and status codes

| Macro | Value | Meaning |
|---|---|---|
| `LITENPU_DRV_VERSION` | `0x00050000u` | Library driver version (`litenpu.h:35`, bumped for `LITENPU_1.1` BO ABI) |
| `LITENPU_MAX_CORES` | `8` | Max TileEngine cores per device |
| `LITENPU_TENSOR_MAX_DIMS` | `6` | Max tensor view rank |
| `LITENPU_CORE_ANY` | `0xFFFFFFFF` | "any core" for `preferred_core` |
| `LITENPU_POLL_DONE` / `_PENDING` | `1` / `0` | `litenpu_session_poll()` results |

Public BO flags and capability bits (`LITENPU_1.1` / ADR-0016, independent numeric namespace from kernel UAPI `NPU_BO_FLAG_*`):

| Macro | Value | Meaning |
|---|---|---|
| `LITENPU_BO_FLAG_DEVICE_ONLY` | `1u << 8` | Allocate a device-resident BO (`litenpu_bo_alloc_ex()`; `litenpu_bo_host_ptr() == NULL`, no `BO_MAP`/`mmap`) |
| `LITENPU_BO_IMPORT_FLAG_WRITE` | `1u << 16` | Request device-writable pinning in `litenpu_bo_import_userptr()` (`flags == 0` is device read-only) |
| `LITENPU_BO_ALLOC_CAPS_ABI_VERSION` | `1u` | ABI version written to `litenpu_bo_alloc_caps_t.abi_version` |
| `LITENPU_BO_CAP_HOST_VISIBLE` | `1u << 0` | Host-visible BO allocation supported |
| `LITENPU_BO_CAP_DEVICE_ONLY` | `1u << 1` | Device-resident (`LITENPU_BO_FLAG_DEVICE_ONLY`) BO allocation supported |
| `LITENPU_BO_CAP_SUBVIEW` | `1u << 2` | Zero-copy `litenpu_bo_subview()` slicing supported |
| `LITENPU_BO_CAP_BO_RW` | `1u << 3` | Explicit `litenpu_bo_write()` / `litenpu_bo_read()` supported |
| `LITENPU_BO_CAP_IMPORT_USERPTR` | `1u << 4` | Shared-memory `litenpu_bo_import_userptr()` supported |
| `LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO` | `1u << 5` | Native contiguous RAW `DEVICE_ONLY` direct-IO path supported |

`LITENPU_BO_FLAG_HOST_CACHED`, `NO_ZERO`, `bo_zero_range`, `bo_copy`, `retain/release`, and public dmabuf APIs are intentionally not defined in Stage 1.

Capability bits and presets (`litenpu.h:44-53`, mirrored in `software/include/litenpu_abi.h`):

| Macro | Bits |
|---|---|
| `LITENPU_FEAT_CORE_BASE` | `0x0` |
| `LITENPU_FEAT_POINTWISE` | `1<<0` |
| `LITENPU_FEAT_SPATIAL2D` | `1<<1` |
| `LITENPU_FEAT_TRANSFORMER` | `1<<2` |
| `LITENPU_FEAT_LOWBIT` | `1<<3` |
| `LITENPU_FEAT_CNN` | `POINTWISE + SPATIAL2D` |
| `LITENPU_FEAT_SEQ_TF` | `POINTWISE + TRANSFORMER` |
| `LITENPU_FEAT_VIT` | `POINTWISE + SPATIAL2D + TRANSFORMER` |
| `LITENPU_FEAT_FULL` | all four |

Consolidated limits:

| Limit | Value | Source |
|---|---|---|
| Cores per device | 8 | `litenpu.h:36` |
| Tensor view rank | 1..6 | `litenpu.h:37` |
| Package I/O records (`V6IoRecord` in LCP2 `CONSTANTS`) | 127 | `spec/plan_contract.json` (`limits.max_io`; `LP_MAX_IO` in `litenpu_plan_contract_gen.h`) |
| Plan steps (`lp_step_t`) | 4096 | `spec/plan_contract.json` (`limits.max_steps`; `LP_MAX_STEPS`) |
| Per-step templates (`HWTileDesc` bytes) | 65536 | `spec/plan_contract.json` (`limits.max_template_bytes`; `LP_MAX_TEMPLATE_BYTES`) |
| Alignment: packages, arenas, BOs, `bo_offset`, ring entries | 64 bytes | `software/include/litenpu_abi.h:44-45` |
| `CommandRing v2` order / default | 5..16 (`32 … 65536` descriptors), default 10 | `software/include/litenpu_abi.h:80-83` |
| Fence wait timeout default | 5000 ms | `driver/common/litenpu_internal.h:460-462` |
| Hardware DMA timeout default | `0x00100000` cycles | `software/include/litenpu_abi.h:50-51` |
| Async slot bookkeeping capacity per session | 8 with host allocator; 4 without; 2 in bare-metal profile. A context permits one active in-flight request; a session may hold multiple in-flight async requests across lazily grown runner arena slices up to its async-slot/runner-arena capacity (deterministic `LITENPU_ERR_BUSY` when exhausted; kernel graph-cache, ONCHIP, and mixed shared-root slices are supported up to achieved capacity; compatible width-32 windows, including demoted-ONCHIP batch4, share the single baked descriptor copy and one graph handle with per-item bindings, while only shifted/mixed shared-root windows use independent per-slot stream templates and graph handles per distinct window; ONCHIP workspaces demote to DDR ARENA fallback when admitted with fallback enabled; width-64 relocation, strict ONCHIP without fallback admission, and non-host-visible workspace roots stay depth-1/serial) | `driver/common/litenpu_exec_async.c`, `driver/common/litenpu_exec_core.c`, `driver/common/litenpu_runner.c`, `driver/common/litenpu_runner_async.c` |
| Zero-malloc pools: models / sessions / delegates / contexts / runners | 4 / 4 / 4 / 4 / 4 (bare-metal profile defaults 2 models / 4 sessions / 1 delegate / 4 contexts / 4 runners) | `driver/common/litenpu_exec_core.c`, `driver/common/litenpu_exec_async.c`, `driver/common/litenpu_model.c`, `driver/common/litenpu_runner.c`, `driver/common/litenpu_runner_templates.c` |
| Static I/O arrays without a host allocator | 16 per model/session/context | `driver/common/litenpu_exec_io.c`, `driver/common/litenpu_exec_async.c`, `driver/common/litenpu_exec_core.c` |

Status codes (`litenpu.h:55-85`; strings from `litenpu_strerror()`, `driver/common/litenpu_bo.c:1489-1523`):

| Code | Value | `litenpu_strerror()` |
|---|---|---|
| `LITENPU_OK` | `0` | `OK` |
| `LITENPU_ERR_NULL_PTR` | `-1` | Null pointer |
| `LITENPU_ERR_ALIGNMENT` | `-2` | Invalid alignment |
| `LITENPU_ERR_BAD_MAGIC` | `-3` | Bad package magic |
| `LITENPU_ERR_BAD_ABI` | `-4` | Incompatible ABI version |
| `LITENPU_ERR_PKG_TRUNCATED` | `-5` | Truncated package |
| `LITENPU_ERR_CRC_MISMATCH` | `-6` | CRC32 mismatch |
| `LITENPU_ERR_ARENA_TOO_SMALL` | `-7` | Arena too small |
| `LITENPU_ERR_HW_CAPS_MISMATCH` | `-8` | Hardware capabilities mismatch |
| `LITENPU_ERR_UNSUPPORTED_OP` | `-9` | Unsupported operator |
| `LITENPU_ERR_UNSUPPORTED_DTYPE` | `-10` | Unsupported data type |
| `LITENPU_ERR_HAL_DMA` | `-11` | Hardware DMA error |
| `LITENPU_ERR_HAL_CFG` | `-12` | Hardware configuration error |
| `LITENPU_ERR_HAL_TIMEOUT` | `-13` | Hardware timeout |
| `LITENPU_ERR_BOUNDS` | `-14` | Out of bounds |
| `LITENPU_ERR_IO` | `-15` | I/O error |
| `LITENPU_ERR_JOB_TABLE_FULL` | `-16` | Job table full |
| `LITENPU_ERR_JOB_NOT_FOUND` | `-17` | Job not found |
| `LITENPU_ERR_JOB_BUSY` | `-18` | Job busy |
| `LITENPU_ERR_INVALID_ARG` | `-19` | Invalid argument |
| `LITENPU_ERR_NO_MEM` | `-20` | Out of memory |
| `LITENPU_ERR_POOL_EXHAUSTED` | `-21` | Metadata pool exhausted |
| `LITENPU_ERR_NOT_FOUND` | `-22` | Not found (e.g. absent `npu://N` or BDF) |
| `LITENPU_ERR_BUSY` | `-23` | Resource busy |
| `LITENPU_ERR_BACKEND` | `-24` | Backend error |
| `LITENPU_ERR_CORE_RESET` | `-25` | Core reset occurred |
| `LITENPU_ERR_BAD_PACKAGE` | `-26` | Malformed package section/TLV |
| `LITENPU_ERR_BAD_PLAN` | `-27` | Invalid execution plan |
| `LITENPU_ERR_PLAN_COUNT` | `-28` | Package must contain exactly one execution plan |

The same enumeration is mirrored in the retained production headers
`software/include/litenpu_abi.h` / `software/include/litenpu_hal.h`, so a status returned by
firmware or the production PCIe boot ROM is directly comparable with `litenpu_strerror()`.

### 3.2 Enumerations

**Data types** (`litenpu.h:111-124`; mirrored in `software/include/litenpu_abi.h`):

| Name | Value | Bytes in tensor views |
|---|---|---|
| `LITENPU_DTYPE_INT8` | `0x01` | 1 |
| `LITENPU_DTYPE_UINT8` | `0x02` | 1 |
| `LITENPU_DTYPE_INT16` | `0x03` | 2 |
| `LITENPU_DTYPE_INT32` | `0x04` | 4 |
| `LITENPU_DTYPE_INT4` | `0x05` | packed nibbles |
| `LITENPU_DTYPE_UINT4` | `0x06` | packed nibbles |
| `LITENPU_DTYPE_FP16` | `0x07` | 2 |
| `LITENPU_DTYPE_BF16` | `0x08` | 2 |
| `LITENPU_DTYPE_FP32` | `0x09` | 4 (boundary-only; quantised to `INT8`/`UINT8`) |

**I/O direction** (`litenpu.h:126-137`): `LITENPU_IO_DIR_INPUT` (0), `LITENPU_IO_DIR_OUTPUT` (1),
`LITENPU_IO_DIR_STATE_INOUT` (2 — counted as both an input and an output).

**Tensor view layouts** (`litenpu.h:149-163`):

| Macro | Value | Semantics |
|---|---|---|
| `LITENPU_IO_LAYOUT_RAW` | `0` | Native hardware NHWC / NLC / sequence buffer. Default from `litenpu_tensor_view_init()`. With an FP32 view on an `NCHW`/`NCL` model binding **and** `view->shape == info->shape`, the session auto-transposes for legacy FP32 callers. |
| `LITENPU_IO_LAYOUT_NCHW` | `1` | Explicitly `NCHW`; the session converts to hardware NHWC. |
| `LITENPU_IO_LAYOUT_NCL` | `2` | Explicitly `NCL`; converted to NLC. |
| `LITENPU_IO_LAYOUT_NHWC` | `3` | Explicitly NHWC/NLC — **suppresses** auto-transposition. Required for FP32 NHWC buffers whose shape is symmetric (e.g. `[1,4,4,4]`). |
| `LITENPU_IO_LAYOUT_LOGICAL` | `4` | Always the model's ONNX logical layout; used by the ORT/ExecuTorch adapters for logical-shaped/FP32/strided framework tensors. |

**Buffer object usage** (`litenpu.h:171-177`) — values are the logical address-space IDs
(`software/include/litenpu_abi.h`):

| Name | Value | Address space |
|---|---|---|
| `LITENPU_BO_RAW` | 0 | `SPACE_RAW` |
| `LITENPU_BO_WEIGHTS` | 1 | `SPACE_WEIGHTS` |
| `LITENPU_BO_SCRATCH` | 2 | `SPACE_ARENA` (activation scratch) |
| `LITENPU_BO_INPUT` | 3 | `SPACE_INPUT` |
| `LITENPU_BO_OUTPUT` | 4 | `SPACE_OUTPUT` |

The internal enum additionally exposes `AUX_KV=5`, `LUT=6`, `ONCHIP=7` (BRAM scratchpad) and
`CMDQ_RING=8` (`driver/include/internal/litenpu_bo.h:120-130`); those values are not in the public
header.

**Fallback policy** (`litenpu.h:179-183`):

| Name | Value | Behaviour |
|---|---|---|
| `LITENPU_FALLBACK_AUTO_CPU` | 0 | Default. Layers that the bitstream cannot accelerate run on the soft-core/host CPU. |
| `LITENPU_FALLBACK_DISABLED` | 1 | Every genuine operator layer must be hardware-feasible; a plan with `cpu_fallback_layers > 0` (`COMPUTE_CPU` steps) is rejected with `LITENPU_ERR_HW_CAPS_MISMATCH`. Layout-only mechanics (`COPY_STRIDED`, `PAD_TAIL`, `TRANSPOSE`, `QUANTIZE`, `DEQUANTIZE`, `SYNC_RANGE`) are counted as `layout_layers` and allowed (FALLBACK_CLASSIFY fix; `test/test_runtime_capabilities.py`, `test/test_v4_executorch_aot_and_runtime.py`). |
| `LITENPU_FALLBACK_FORCE_CPU` | 2 | Diagnostic: force every layer onto the CPU path. On public runner/context/session paths it also sets `litenpu_rt_workspace_cfg_t.force_ddr_workspace`, mapping plan-declared ONCHIP workspace slots directly to host-visible DDR ARENA up front even when per-core ONCHIP capacity is free (0-ULP). `AUTO_CPU` keeps ONCHIP placement and only demotes to DDR ARENA fallback on capacity exhaustion/slice growth when fallback admission is enabled. |

### 3.3 Structures

**`litenpu_device_cfg_t`** (`litenpu.h:252-263`; reserved pool/hook structs at `litenpu.h:225-250`) — device open configuration.
The public header keeps the layout tuning knobs as `_reserved_*` fields for ABI compatibility; the
internal header names the concrete slots (`driver/include/internal/litenpu_bo.h`), and defaults come
from `litenpu_device_cfg_init_default()` (`driver/common/litenpu_bo.c`). Callers must initialize via
the default helper and must not populate `_reserved_*` slots directly.

| Public field | Internal name | Default | Effect |
|---|---|---|---|
| `_reserved_ring_order` | `cmdq_ring_order` | `10` (`2^10` = 1024 × 64 B = 64 KiB) | `CommandRing v2` ring order. The default is clamped into `[5, max_ring_order]`; an explicitly configured out-of-range value fails device open with `LITENPU_ERR_INVALID_ARG` (`driver/common/litenpu_scheduler.c:1296-1316`). |
| `enable_irqs` | — | `false` | Use interrupt completion where the backend supports it (kernel MSI, bare-metal PLIC). |
| `_reserved_override_tmo` | `override_dma_timeout` | `false` | Push an explicit hardware DMA timeout. |
| `_reserved_tmo_cycles` | `dma_timeout_cycles` | `0x00100000` (`LITENPU_DMA_TIMEOUT_DEFAULT`) | Hardware DMA timeout in `cd_sys` cycles. |
| `default_timeout_ms` | — | `5000` (`LITENPU_DEFAULT_WAIT_TIMEOUT_MS`) | Fence wait timeout used when a call passes `timeout_ms == 0`. |
| `watchdog_stall_ms` | — | `0` (= use the wait timeout) | No-progress threshold before a core is declared hung and reset. |
| `_reserved_max_dma_cores` | `max_inflight_dma_cores` | `0` (unlimited) | Cap on concurrently DMA-ing cores. |
| `backend_cfg` | — | `NULL` | Backend-specific configuration (e.g. `litenpu_baremetal_cfg_t`). |
| `_reserved_pools`, `_reserved_hooks` | — | zeroed | Zero-malloc static pool / platform hook injection. |

**`litenpu_device_info_t`** (`litenpu.h`): `abi_version` (hardware `CAPS0[31:24]`, currently `3`),
`drv_version` (`0x00050000u`), `num_cores`, `tile_m/n/k`, `simd_k`, `lanes_n`, `dma_bytes`,
`feature_mask` (intersection across cores), `feature_mask_any` (union), `dtype_mask`,
`mem_is_device_local` (1 = discrete VRAM), `address_bits`, `mem_total_bytes`, `mem_free_bytes`,
`onchip_total_bytes`, `name[32]`.
For register-level backends, `mem_free_bytes` is the device total minus live BO allocations and
non-static ring buffers (`driver/common/litenpu_bo.c:806-871`).

**`litenpu_device_stats_t`** (`litenpu.h`): `num_cores`, `watchdog_resets`,
`submitted_jobs`, `completed_jobs`, `failed_jobs`, `active_jobs`, `peak_qdepth`,
`total_hw_cycles`, `total_stall_cycles`, `per_core_completed[8]`.

**`litenpu_bo_alloc_caps_t`** (`litenpu.h`; 64 bytes, 8-byte aligned, pointer-free, identical on LP64 and RV32): `abi_version` (`LITENPU_BO_ALLOC_CAPS_ABI_VERSION = 1`), `struct_size` (`64`), `caps` (`LITENPU_BO_CAP_*` bitmask), `supported_alloc_flags` (`LITENPU_BO_FLAG_*` bitmask), `supported_import_flags` (`LITENPU_BO_IMPORT_FLAG_*` bitmask), `min_align_bytes` (minimum BO/subview alignment, e.g. `64`), `userptr_align_bytes` (minimum alignment for `litenpu_bo_import_userptr()`, `0` if unsupported), `mem_is_device_local` (`1` = discrete VRAM, `0` = shared host/SoC DRAM), `max_alloc_bytes` (`0` = bounded only by free memory), and `reserved[3]` (zero-initialized).

**`litenpu_hw_info_t`** (`litenpu_hw_info.h`; included by `litenpu.h` and `litenpu_monitor.h`;
176 bytes, pointer-free, 8-byte aligned, C99/C++17/RV32 fixed layout): `abi_version`
(`LITENPU_HW_INFO_ABI_VERSION = 1`), `struct_size` (`176`), `info_flags`
(`LITENPU_HW_INFO_FLAG_CLOCKS_VALID` bit 0, `_MONOTONIC_TELEMETRY` bit 1,
`_CLOCK_DOMAIN_ASYNC` bit 2, `_CONFIG_ID_VALID` bit 3), `num_cores`, `hw_abi_version`,
`drv_version`, geometry (`tile_m/n/k`, `simd_k`, `lanes_n`, `dma_bytes`), aggregated feature/dtype
masks (`feature_mask`, `feature_mask_any`, `dtype_mask`), `cmdq_fifo_depth`, `max_ring_order`,
`mem_is_device_local`, `phys_addr_bits`, `hw_config_id`, `reserved0[2]`, `sys_clk_hz`,
`npu_clk_hz`, `vram_bytes`, `onchip_per_core_bytes` (minimum across cores),
`onchip_total_bytes`, `mem_total_bytes`, and `reserved[5]`. `litenpu_get_hw_info()` zeroes the
caller struct, sets `abi_version`/`struct_size`, aggregates `litenpu_device_info_t` plus all core
capability records (`litenpu_core_caps_t`), and copies `info_flags`/`sys_clk_hz`/`npu_clk_hz`/
`hw_config_id` only when all cores report valid, mutually consistent `INFO_HW_INFO` ABI version 1
data (partial/inconsistent per-core INFO fails closed with `LITENPU_ERR_HW_CAPS_MISMATCH`).
`CLOCKS_VALID` gates the exported `sys_clk_hz`/`npu_clk_hz` and `CONFIG_ID_VALID` gates the
exported `hw_config_id`; per-core caps keep raw INFO fields for consistency validation, while
`litenpu_get_hw_info()` zeroes the output fields whose flag is clear, so a valid ABI record with
`info_flags = 0` also reports zero clocks and `hw_config_id = 0`. On legacy bitstreams/fake info where all INFO
fields are zero the call still succeeds with `info_flags = 0`, zero clocks and `hw_config_id = 0`
(the library never guesses a 100 MHz clock); check `LITENPU_HW_INFO_FLAG_CLOCKS_VALID` before
converting cycles to time.
`litenpu_monitor_get_hw_info()` returns the `litenpu_hw_info_t` cached at `litenpu_monitor_open()`;
when the kernel lacks `NPU_IOC_QUERY_HW_INFO` (`ENOTTY`/`EOPNOTSUPP`/`ENOSYS`), the handle is still
opened and the cached record reports `info_flags = 0`, zero clocks/config id, with geometry/memory
fields filled from the legacy `NPU_IOC_QUERY_DEVICE` record. Existing
`litenpu_device_info_t` (112 bytes) and `litenpu_monitor_info_t` (168 bytes) layouts are unchanged.
These P0 `litenpu_hw_info_t` APIs (`litenpu_get_hw_info()` and `litenpu_monitor_get_hw_info()`)
are the runtime hardware-confirmed clock source used by the P2 consumer migration; callers check
`LITENPU_HW_INFO_FLAG_CLOCKS_VALID` and `npu_clk_hz > 0`, and treat `LITENPU_NPU_HZ`/`--npu-hz`
as explicit overrides or legacy fallbacks only.

**`litenpu_model_cfg_t`** (`litenpu.h:310-316`) — defaults from
`litenpu_model_cfg_init_default()` (`driver/common/litenpu_model.c`):

| Field | Public name | Internal name | Default |
|---|---|---|---|
| fallback policy | `fallback_policy` | — | `LITENPU_FALLBACK_AUTO_CPU` |
| preferred core | `_reserved_core` | `preferred_core` | `LITENPU_CORE_ANY` |
| timeout | `timeout_ms` | — | `5000` |
| hardware baking | `enable_hw_baking` | — | `true` (cache reusable `CommandRing` graphs) |
| blob copy | `copy_pkg_blob` | — | `true` on Linux, `false` when no host allocator hook exists |

**`litenpu_io_info_t`** (`litenpu.h:318-332`) — one entry per v6 `V6IoRecord`, decoded from the
LCP2 `CONSTANTS` `io_records` region: `direction`, `dtype`, `zp` (int8), `ndim`, `arena_offset`,
`byte_size`, `row_stride_bytes`, `scale` (float), `shape[4]`, `name[25]` (NUL-terminated),
`layout`, `prepack_kind` (`LITENPU_IO_PREPACK_*`; v6 `CH_PAD_NHWC`), `prepack_pad_value` (raw
fill byte). Sizes are in bytes and `shape` holds at most 4 logical dimensions (channels-last
order). No v5 trailer record exists.

**`litenpu_model_info_t`** (`litenpu.h:334-341`): `num_layers` = v6 plan `step_count`,
`required_features` = v6 package header `required_features`, `total_arena_bytes` =
plan `total_arena_bytes`, `onchip_arena_bytes` = plan `total_onchip_bytes` requirement,
`num_inputs`/`num_outputs` = v6 `V6IoRecord` input/output counts (`driver/common/litenpu_runtime.c:927-944,986-987`; `driver/common/litenpu_model.c`).

**`litenpu_session_cfg_t`** (`litenpu.h:395-409`) — defaults
(`driver/common/litenpu_session.c`):

| Field | Default | Meaning |
|---|---|---|
| `override_runner_cfg` | `false` | When false the model config wins for policy/core/timeout/baking. |
| `fallback_policy`, `_reserved_core` (=`preferred_core`), `timeout_ms`, `enable_hw_baking` | see model cfg | Only applied when `override_runner_cfg` is true. |
| `thread_safe` | `true` | Serialise `run*()` calls with a per-session mutex. |
| `enable_shape_cache` | `true` | Cache staging/BO bindings keyed by `(io index, dtype, layout, ndim, shape, strides)`. |
| `_reserved_arena_buf`/`_reserved_arena_bytes` | `NULL`/`0` | Static arena (`static_arena_buf/bytes`). |
| `_reserved_buf1`/`_reserved_u32` | `NULL`/`0` | Static descriptor buffer + capacity. |
| `_reserved_staging_buf`/`_reserved_staging_bytes` | `NULL`/`0` | Static staging buffer for strided/quantised views. |

**`litenpu_context_cfg_t`** (public definition in `litenpu.h`; 128 bytes on LP64; initialize via
`litenpu_context_cfg_init_default()`): fields are `fallback_policy` (default
`LITENPU_FALLBACK_AUTO_CPU`), `preferred_core` (default `LITENPU_CORE_ANY`), `timeout_ms`
(default `5000`), `enable_hw_baking` (default `true`), `enable_shape_cache` (default `true`),
`static_arena_buf`/`static_arena_bytes`, `static_staging_buf`/`static_staging_bytes`,
`static_desc_buf`/`static_desc_cap`, and reserved zeroed ABI-compat slots. Static buffers are
optional caller-owned storage for the context's workspace/staging/descriptor needs; when absent
the runtime uses the device allocator hooks (or bounded static pools without one).

**`litenpu_tensor_view_t`** (`litenpu.h:436-448`; initializer `litenpu_tensor_view_init()` at `litenpu.h:450-469`) — the binding type for every run:

| Field | Meaning |
|---|---|
| `data` | Host-visible pointer (required unless `bo != NULL` and the view is contiguous). |
| `_reserved_hw0` | Internal `phys_addr`; leave as `~(uint64_t)0` from `litenpu_tensor_view_init()` unless linking the internal API. |
| `bo` | Optional `litenpu_bo_t *` for zero-copy DMA buffers. |
| `bo_offset` | Byte offset inside `bo`; **must be 64-byte aligned** (`driver/common/litenpu_exec_io.c`, `driver/common/litenpu_exec_shape_cache.c`). |
| `dtype` | View dtype; equal to the model dtype, or `FP32` to request boundary quantisation. |
| `layout` | `LITENPU_IO_LAYOUT_*`. |
| `ndim` | `1..6`. |
| `shape[6]`, `byte_strides[6]` | All-zero strides mean "dense C-contiguous"; negative strides are rejected. |
| `scale`, `zero_point` | `scale > 0.0f` overrides the package binding scale/zp at the boundary; otherwise inherited (`driver/common/litenpu_exec_io.c`). |

**`litenpu_async_handle_t`** (`litenpu.h:471-474`): `handle_id` plus reserved words; treat as opaque.

**`litenpu_batch_item_t`** (`litenpu.h:476-481`): `inputs`, `num_in`, `outputs`, `num_out`.

**`litenpu_run_stats_t`** (`litenpu.h:494-504`) — Phase 5 execution zeros `stats_out` on entry
and populates it on successful sync/async/batch execution (implementation complete; independently
verified PASS — `build/refactor/verify/P5/static/report.md`, `build/refactor/verify/P5/sim/report.md`):

| Field | Meaning |
|---|---|
| `elapsed_us` | Wall time of the whole call (or whole batch), measured with the backend `now_us()` hook. |
| `hw_cycles` / `stall_cycles` | TileEngine cycles / DMA stall cycles from the command ring (summed over the batch). |
| `logical_ops`, `padded_ops` | Useful vs. tile-padded MAC work (`padded − logical` = wasted lanes). |
| `total_layers`, `hw_layers`, `cpu_fallback_layers` | Layer accounting (a PASS that used fallback is not a full hardware pass). |
| `gops_x100` | GOPS × 100 = `logical_ops / (elapsed_us × 10)` (`driver/common/litenpu_executor.c`). |

### 3.4 Function reference

All declarations below are taken from `driver/include/litenpu.h` (line annotations removed; see the header for exact current line numbers).

#### 3.4.1 Utility

```c
const char *litenpu_strerror(int err_code);            /* litenpu.h */
```

There is no public platform-initialization call. The Linux production backend (`npu`) is
registered automatically by `liblitenpu` startup/constructor logic and lazily on the first
`litenpu_open()` / `litenpu_open_uri()` call (`driver/backends/linux_backends_init.c`,
strong-linked from `driver/common/litenpu_bo.c`); `mock` is also registered only when the library
is built with `LITENPU_ENABLE_MOCK_BACKEND=1`. New callers should open the device directly and must
not call internal compatibility symbols such as `litenpu_linux_init()` (declared only in
`driver/include/internal/litenpu_linux.h`), nor rely on any explicit init sequence.

#### 3.4.2 Device open / close / info / stats

```c
void  litenpu_device_cfg_init_default(litenpu_device_cfg_t *cfg);
int   litenpu_open(const char *uri, const litenpu_device_cfg_t *cfg,
                   litenpu_device_t **dev_out);
int   litenpu_open_uri(const char *uri, const litenpu_device_cfg_t *cfg,
                       litenpu_device_t **dev_out);
void  litenpu_close(litenpu_device_t *dev);
int   litenpu_get_device_info(litenpu_device_t *dev, litenpu_device_info_t *info_out);
int   litenpu_get_hw_info(litenpu_device_t *dev, litenpu_hw_info_t *out);
int   litenpu_get_device_stats(litenpu_device_t *dev, litenpu_device_stats_t *stats);
uint32_t litenpu_get_num_cores(const litenpu_device_t *dev);
```

* `litenpu_open(NULL, …)` / `litenpu_open("", …)` is equivalent to `litenpu_open_uri("npu://", …)`
  (`driver/common/litenpu_bo.c:315-322`).
* `litenpu_open_uri()` resolves the scheme (case-insensitive) and returns
  `LITENPU_ERR_INVALID_ARG` for an empty scheme, `LITENPU_ERR_NOT_FOUND` for an unknown scheme
  (`driver/common/litenpu_bo.c:332-355`).
* Opening probes every core: hardware ABI must be `3`, and the geometry must satisfy
  `tile_k % simd_k == 0` and `tile_n % lanes_n == 0`, otherwise `LITENPU_ERR_HW_CAPS_MISMATCH`
  (`driver/common/litenpu_bo.c:658-688`). A core with a different hardware ABI fails with
  `LITENPU_ERR_BAD_ABI`.
* `litenpu_close()` frees all still-live root BOs and shuts down per-core `CommandRing` state; leaked
  user BOs cannot outlive the device handle (`driver/common/litenpu_bo.c:705-760`).
* `litenpu_get_hw_info()` returns the additive 176-byte `litenpu_hw_info_t` record described in
  §3.3 (NULL output returns `LITENPU_ERR_NULL_PTR`; per-core INFO mismatch fails closed with
  `LITENPU_ERR_HW_CAPS_MISMATCH`; legacy/zero INFO returns `info_flags=0` and zero clocks/config id).
  `litenpu_monitor_get_info()` and `litenpu_monitor_get_hw_info()` return cached monitor records;
  both return `LITENPU_ERR_NULL_PTR` on NULL handle/output (`driver/backends/backend_npu_dev.c`).
* **Telemetry monotonicity & hot-path attribution (P0/P1):** New bitstreams expose read-only
  `INFO_HW_INFO` (`0xDC`, ABI version 1 + flags), `INFO_NPU_CLK_HZ` (`0xE0`),
  `INFO_SYS_CLK_HZ` (`0xE4`), `INFO_HW_CONFIG_ID` (`0xE8`), and 64-bit monotonic lifetime
  `TOTAL_BUSY_CYCLES_{LO,HI}` (`0xEC`/`0xF0`) / `TOTAL_STALL_CYCLES_{LO,HI}` (`0xF4`/`0xF8`)
  CSRs (`LITENPU_REG_BANK_BYTES = 0xFC`; old `0x00..0xD8` offsets unchanged). The kernel driver
  validates INFO per core at probe (all valid + mutually consistent with `MONOTONIC_TELEMETRY`
  set enables monotonic totals; valid INFO without that flag or all-invalid INFO keeps the
  legacy `PERF_CYCLES`/`PERF_STALL_CYCLES` per-activation path; partial/inconsistent INFO fails
  closed), samples raw 64-bit totals with hi-lo-hi retry (max 4 attempts), treats `raw < last`
  as a hardware hard reset (`delta = raw`), accumulates lifetime totals without resetting its
  baseline on doorbell/abort/soft-reset writes, and returns monotonic per-core/device totals
  from `NPU_IOC_QUERY_STATS`/`NPU_IOC_QUERY_TELEMETRY` and wait-fence
  `hw_cycles`/`stall_cycles`. Legacy bitstreams keep the old 32-bit signed-reset heuristic
  unchanged.
  P1 replaces query-time oldest-pending attribution with the kernel hot-path monotonic watermark
  `npu_telemetry_sync_core()` called from fence wait/poll iterations, HW-fence drain (credits only
  when the fence owner is still live; submit failure unwind suppresses credit), and
  closing-file release. The
  cumulative per-core busy sample is taken under `nd->irq_lock`; watermark/cursor updates and
  client credits happen under `nd->obj_lock` after sampling, so the two locks are never nested.
  Each increasing sample advances the core watermark (`nd->telemetry_attr_hw_cycles[core_id]`)
  and credits the delta to the open non-closing file that owns the oldest pending (not-done,
  lowest `job_id`) HW fence item on that core; with no owner or when credit is suppressed the
  cursor still advances so cycles cannot be credited to a later client, while a non-increasing
  (equal or stale/concurrent) sample leaves the watermark unchanged and credits no cycles (never
  rewinds). Repeated submits/group fences share their
  owner/items and each cumulative delta is credited at most once across repeated waits/polls
  (no double-credit); closing-file release discards/advances only touched cores while untouched
  cores keep other clients' attribution. `NPU_IOC_QUERY_TELEMETRY` and
  `NPU_IOC_QUERY_CLIENTS` are pure reads with respect to attribution: they never call
  `npu_telemetry_sync_core()` or mutate the watermark/cursor/client counters
  (`QUERY_TELEMETRY` still folds core cumulative hardware counters under `irq_lock`).
  Per-core client sums remain ≤ the core cumulative busy total. Attribution remains best-effort
  under same-core concurrency: observed deltas go to the oldest pending fence owner, and
  multi-client jobs that complete/drain without a wait/poll observation (or overlap on one core)
  cannot be separated perfectly, so those deltas may be discarded or attributed at the
  observation boundary. `litenpu_monitor_query()` and `litenpu_monitor_query_clients()` preserve
  TGID/open-fd aggregation. P2a consumer migration queries the runtime NPU clock via
  `litenpu_get_hw_info()` in `litenpu_demo` (`software/demo_linux`), `litenpu_post` (`software/post_linux`), `litenpu_demo_suite`, bare-metal
  `main.c`, `run_onnx.py`, and `litenpu_diag`, with `LITENPU_NPU_HZ` only an explicit
  override/legacy fallback; demos/post use the resolved clock for timing telemetry while
  `litenpu_diag` prints it only when `CLOCKS_VALID` is set (bare-metal falls back to its
  build/sync clock and the demo suite to its build-time clock if hardware info is invalid).
  P2b migrates the `litenpu_monitor` CLI to per-device hardware-info clocks via
  `litenpu_monitor_get_hw_info()` (priority `--npu-hz` > valid `LITENPU_NPU_HZ` > `hw-info` >
  assumed 100 MHz fallback, see §3.8).

#### 3.4.3 Buffer objects

```c
/* LITENPU_1.0 */
int      litenpu_bo_alloc(litenpu_device_t *dev, litenpu_bo_usage_t usage,
                          uint64_t size_bytes, litenpu_bo_t **bo_out);
int      litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo);
void    *litenpu_bo_host_ptr(const litenpu_bo_t *bo);
uint64_t litenpu_bo_size(const litenpu_bo_t *bo);
int      litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir);
int      litenpu_bo_sync_range(litenpu_device_t *dev, litenpu_bo_t *bo,
                               uint64_t offset_bytes, uint64_t size_bytes,
                               uint32_t dir);

/* LITENPU_1.1 (ADR-0016 additive BO ABI) */
int      litenpu_bo_alloc_ex(litenpu_device_t *dev, litenpu_bo_usage_t usage,
                             uint64_t size_bytes, uint64_t align_bytes,
                             uint32_t flags, litenpu_bo_t **bo_out);
int      litenpu_bo_subview(litenpu_device_t *dev, litenpu_bo_t *parent,
                            uint64_t offset_bytes, uint64_t size_bytes,
                            litenpu_bo_t **sub_bo_out);
int      litenpu_bo_write(litenpu_device_t *dev, litenpu_bo_t *bo,
                          uint64_t dst_offset, const void *src_host,
                          uint64_t size_bytes);
int      litenpu_bo_read(litenpu_device_t *dev, litenpu_bo_t *bo,
                         uint64_t src_offset, void *dst_host,
                         uint64_t size_bytes);
int      litenpu_bo_alloc_caps(litenpu_device_t *dev,
                               litenpu_bo_alloc_caps_t *caps_out);
int      litenpu_bo_import_userptr(litenpu_device_t *dev, litenpu_bo_usage_t usage,
                                   void *host_ptr, uint64_t size_bytes,
                                   uint32_t flags, litenpu_bo_t **bo_out);
```

* Allocation is 64-byte aligned and padded with `LITENPU_PAD64`; `size_bytes == 0` and an invalid
  usage are rejected with `LITENPU_ERR_INVALID_ARG` (`driver/common/litenpu_bo.c:1262-1302`).
* `litenpu_bo_alloc_ex()` accepts `align_bytes == 0` (default 64B) or a power-of-two alignment and
  `flags == 0` (host-visible) or `LITENPU_BO_FLAG_DEVICE_ONLY` (`1u << 8`); unknown or unsupported
  bits return `LITENPU_ERR_INVALID_ARG`. `DEVICE_ONLY` BOs never map host memory
  (`litenpu_bo_host_ptr() == NULL`) and reject `litenpu_bo_sync()`/`litenpu_bo_sync_range()` with
  `LITENPU_ERR_UNSUPPORTED_OP`.
* `litenpu_bo_subview()` is promoted from the internal BO API to `LITENPU_1.1` with the same
  signature (`offset_bytes` must be 64B-aligned and `[offset_bytes, offset_bytes + size_bytes)`
  within `parent`). It reuses root BO `ref_count`/`pin_count` and `litenpu_bo_free()`
  `LITENPU_ERR_BUSY` semantics (no separate `retain/release` refcount is added).
* `litenpu_bo_write()` / `litenpu_bo_read()` perform explicit host-memory <-> BO data transfers
  with non-NULL pointer, non-zero size, alignment, overflow (`offset + size <= bo_size`), and
  bounds checks. On `DEVICE_ONLY` BOs they transfer via kernel bounce/DMA (explicitly not
  zero-copy) and serialize with in-flight DMA/fences (wait or `LITENPU_ERR_BUSY` per contract).
* `litenpu_bo_alloc_caps()` zeroes `*caps_out`, sets `abi_version`/`struct_size`, and reports
  device/backend BO capability bits (`LITENPU_BO_CAP_*`), supported allocation/import flags,
  alignment requirements, and memory-locality metadata.
* `litenpu_bo_import_userptr()` imports caller-owned host memory on shared-memory platforms
  (`mem_is_device_local == 0`) and rejects discrete VRAM (`LITENPU_ERR_UNSUPPORTED_OP`). Pass
  `flags == 0` for device read-only access or `LITENPU_BO_IMPORT_FLAG_WRITE` for device-writable
  pinning; adapters and applications must use this public API rather than calling kernel UAPI
  directly. (All six `LITENPU_1.1` BO APIs—including `litenpu_bo_import_userptr()`—are
  implemented in `driver/common/litenpu_bo.c` and exported under the `LITENPU_1.1` symbol
  version node in `driver/liblitenpu.map`.)
* `litenpu_bo_host_ptr()` returns the host mapping (`NULL` for on-chip/device-only BOs);
  `litenpu_bo_size()` returns the *requested* size, not the padded size (`litenpu_bo.c:2132-2140`).
* `dir` must be a non-zero combination of `LITENPU_SYNC_TO_DEV` (`1<<0`) and `LITENPU_SYNC_FROM_DEV`
  (`1<<1`); anything else is `LITENPU_ERR_INVALID_ARG`. Range sync with `size_bytes == 0` is a no-op
  returning `LITENPU_OK`, and an out-of-range request yields `LITENPU_ERR_BOUNDS`
  (`litenpu_bo.c:1706-1772`).
* Sync on an on-chip or freed BO returns `LITENPU_ERR_INVALID_ARG`
  (`litenpu_bo.c:1727-1731`).
* **BO pin/free lifecycle (internal runtime/scheduler API, Phase 5):** `litenpu_bo_pin()`,
  `litenpu_bo_unpin()`, and `litenpu_bo_pin_count()` in `driver/include/internal/litenpu_bo.h`
  track in-flight job/context references. `litenpu_bo_free()` returns `LITENPU_ERR_BUSY` while a
  BO or its root BO is pinned (`pin_count > 0`) or while a subview still references the root
  (`ref_count > 1`). Subview pin/unpin increments both the subview and root; on-chip reset
  returns `LITENPU_ERR_BUSY` if any on-chip BO on the core is pinned. Scheduler submit pins bound
  BOs and releases them on completion, submit-failure rollback, deferred cancel, core reset, or
  device close; async timeout retains the pins until the request is waited/cancelled/completed.

#### 3.4.4 Models

```c
void     litenpu_model_cfg_init_default(litenpu_model_cfg_t *cfg);
int      litenpu_model_load_buffer(litenpu_device_t *dev, const void *pkg_blob,
                                   size_t pkg_bytes, const litenpu_model_cfg_t *cfg,
                                   litenpu_model_t **model_out);
void     litenpu_load_diag_init(litenpu_load_diag_t *diag);
const char *litenpu_load_diag_cause_name(litenpu_load_diag_cause_t cause);
int      litenpu_model_load_buffer_ex(litenpu_device_t *dev, const void *pkg_blob,
                                      size_t pkg_bytes, const litenpu_model_cfg_t *cfg,
                                      litenpu_model_t **model_out,
                                      litenpu_load_diag_t *diag_out);
int      litenpu_model_load_file(litenpu_device_t *dev, const char *path,
                                 const litenpu_model_cfg_t *cfg,
                                 litenpu_model_t **model_out);
void     litenpu_model_destroy(litenpu_model_t *model);
int      litenpu_model_get_load_diag(const litenpu_model_t *model,
                                     litenpu_load_diag_t *diag_out);
uint32_t litenpu_model_num_inputs(const litenpu_model_t *model);
uint32_t litenpu_model_num_outputs(const litenpu_model_t *model);
int      litenpu_model_get_input_info(const litenpu_model_t *model, uint32_t idx,
                                      litenpu_io_info_t *info_out);
int      litenpu_model_get_output_info(const litenpu_model_t *model, uint32_t idx,
                                       litenpu_io_info_t *info_out);
int      litenpu_model_get_info(const litenpu_model_t *model,
                                litenpu_model_info_t *info_out);
```

`litenpu_model_load_file()` needs `malloc`/`fopen` **and** a host allocator hook, because it forces
`copy_pkg_blob = true` (`driver/backends/linux_file_io.c:65-86`). On a bare-metal image use
`litenpu_model_load_buffer()` with the package pointer directly: without a host allocator the default
`copy_pkg_blob` is false, so the blob is referenced in place instead of copied.

`litenpu_model_load_buffer()` validates the package against the selected device core (v6-only;
`preferred_core` or first compatible core for `LITENPU_CORE_ANY`) through
`litenpu_drv_v6_load_for_device_impl()` / `lp_pkg_load_and_validate_ctx()` /
`lp_pkg_check_admission()` (`driver/common/litenpu_model.c`, `litenpu_runtime.c`,
`litenpu_plan_loader.c`). Production loader **Option A** builds an explicit
`lp_plan_validation_context_t` (device geometry, available features, dtype mask, on-chip bytes,
`LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`) and evaluates every template with the generated
full-config descriptor rules; deterministic mapping is evaluator `EACCES ->
LITENPU_ERR_ARENA_TOO_SMALL`, missing descriptor-required feature -> `LITENPU_ERR_HW_CAPS_MISMATCH`,
other evaluator `EINVAL -> LITENPU_ERR_BAD_PACKAGE`, unknown context flags ->
`LITENPU_ERR_INVALID_ARG`. The single-pass validator entrypoint `lp_plan_validate_v6_package_ctx_diag()` (implemented across the five `litenpu_plan_validator*.c` owner modules)
also performs all package view-hardening checks (buffers accounting, tensor layout/stride/quant
rules, steps/templates) and emits structured diagnostics in the same scan. Low-level callers can
select structural-only validation by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG` in the
explicit context. Descriptor `operand.align` is **metadata-only** (computed/reported by the generated evaluator,
not enforced as a runtime constraint):

1. `dev`/`pkg_blob`/`model_out` non-NULL → else `LITENPU_ERR_NULL_PTR`; `pkg_bytes > 32-bit` →
   `LITENPU_ERR_BOUNDS`.
2. Effective config defaults (`copy_pkg_blob = (host_alloc != NULL)` when `cfg == NULL`).
3. Core selection/device caps: `num_cores != 0`; explicit `preferred_core` in range; each candidate
   core's 7-field `hw_geometry` (`tile_m/n/k`, `simd_k`, `lanes_n`, `dma_bus_width`,
   `onchip_arena_bytes`) and `required_features` must match package pairing.
4. v6 package header/ABI: bad magic → `LITENPU_ERR_BAD_MAGIC`; **only `abi_version == 6` is
   accepted**; v4/v5/unknown/future versions → `LITENPU_ERR_BAD_ABI` before payload parsing;
   short/truncated → `LITENPU_ERR_PKG_TRUNCATED`.
5. Section directory/CRC/hash/plan validation and full-config template evaluation: bounds/overlap/alignment/duplicate/unknown sections,
   exactly one `EXEC_PLAN` (`LITENPU_ERR_PLAN_COUNT` for 0/>1), payload CRC32
   (`LITENPU_ERR_CRC_MISMATCH`), per-section FNV-1a64 hashes, plan schema/plan-cardinality/
   relocation/geometry-hash/feature gates (`LITENPU_ERR_BAD_PACKAGE`/`BAD_PLAN`/`BOUNDS`/
   `HW_CAPS_MISMATCH` as applicable; active `tile_loop.pipe_depth > 0` → `UNSUPPORTED_OP`).
6. Admission: immutable model residency > device memory → `LITENPU_ERR_NO_MEM`; plan on-chip
   requirement > per-core on-chip capacity → `LITENPU_ERR_ARENA_TOO_SMALL`; context/session
   workspace admission additionally charges cumulative per-core ONCHIP reservations under the
   admission lock (see §8.1.1).
7. LCP2 `CONSTANTS` metadata + `V6IoRecord` decoding: `record_count == step_count`, IO count vs
   plan `num_inputs/num_outputs`, directions/dtypes/names/bounds validated (`BAD_PACKAGE`/`BOUNDS`);
   model/IO metadata populated. `copy_pkg_blob` without a host allocator → `LITENPU_ERR_NO_MEM`.
8. Allocate model handle/IO arrays (host heap or static pools) → `LITENPU_ERR_POOL_EXHAUSTED` on
   pool exhaustion; optional package copy (`copy_pkg_blob`).

`litenpu_rt_model_init()` (backing `litenpu_model_load_buffer()`) allocates the immutable
shared model-owned BOs for the canonical compiler slots (WEIGHTS, LUT/epilogue, AUX_KV/full
CONSTANTS) under the per-device admission lock. Concurrent model loads and workspace admissions
on one device are serialized for the admission check plus BO allocation transaction, with full
rollback of any partial BOs on failure and structured `lp_load_diag_t` diagnostics (required vs.
available memory/on-chip bytes). Admission failures remain deterministic:
`LITENPU_ERR_NO_MEM` (device memory exhaustion), `LITENPU_ERR_ARENA_TOO_SMALL` (on-chip
requirement or static scratch too small), `LITENPU_ERR_POOL_EXHAUSTED` (explicit pool/static
metadata/BO exhaustion), and `LITENPU_ERR_HW_CAPS_MISMATCH` (geometry/features).

The public B-09 diagnostic API exposes this admission information to callers:
`litenpu_load_diag_t` is a 64-byte caller-owned record (`code`, `cause`, section/step/tile/field
context, `expected`/`actual`, `required_bytes`/`available_bytes`, and
`required_onchip_bytes`/`available_onchip_bytes`); `litenpu_load_diag_init()` initializes it,
`litenpu_load_diag_cause_name()` names the cause enum (both defined in
`driver/common/litenpu_exec_error.c` alongside the converter), `litenpu_model_load_buffer_ex()`
and `litenpu_model_create_context_ex()` populate the caller-provided out-parameter through the
single pure converter `litenpu_exec_error_load_diag_convert()` in
`driver/common/litenpu_exec_error.c` (existing
`litenpu_model_load_buffer()`/`litenpu_model_create_context()` remain wrappers with no
diagnostic out-parameter), and `litenpu_model_get_load_diag()` converts the runtime model's
internal admission diagnostic on demand into `diag_out` (it does not return a stored public
snapshot). Runtime admission state remains internal `lp_load_diag_t` in
`driver/include/internal/litenpu_runtime.h` owner fields `rt_model.load_diag` and
`rt_workspace.diag`, read-only through const getters (`litenpu_rt_model_get_diag()`/
`litenpu_rt_workspace_get_diag()`); context/session/runner/delegate/core structs do not store
public `litenpu_load_diag_t` copies. Context admission OOM diagnostics include cumulative
per-core ONCHIP exhaustion (`cause = ONCHIP_OOM`, `ARENA_TOO_SMALL`, required/available ONCHIP
bytes) and are built as internal `lp_load_diag_t` values (from model slot metadata/device
availability) then filled through the same single conversion helper with no stored public
snapshot.

**Runtime caller-allocated types and narrow accessor API (P6.S2 / P6.S3):** the three
caller-allocated runtime structs `litenpu_rt_sync_state_t`, `litenpu_rt_model_t`, and
`litenpu_rt_workspace_t` remain complete type definitions in the shared internal
`driver/include/internal/litenpu_runtime.h` so stack/static allocation, the
`litenpu_rt_workspace_cfg_t::sync_state` pointer API, and the zero-heap/static-pool/RV32 profile
stay unchanged (no opaque creation API). Non-owner code reads runtime state through the narrow
accessors/mutators declared in `litenpu_runtime.h` and implemented in `litenpu_runtime.c`
(31 model accessors/setters, 38 workspace accessors, 19 sync-sidecar read accessors/mutators):
model getters such as `litenpu_rt_model_get_loaded()`/`get_diag()`/`get_header()`/
`get_pkg_blob()`/`get_pkg_bytes()`/`get_constants_meta()`/`get_shared_templates*()`/
`get_plan_cache*()`/`get_caps()`/`get_core_id()`/`get_preferred_core()`/`get_inputs()`/
`get_outputs()`/`get_onchip_required_bytes()`/`get_model_bo_required_bytes()`/
`get_load_available_bytes()`/`is_initialized()` plus `litenpu_rt_model_set_plan_cache()`;
workspace getters such as `litenpu_rt_workspace_state()`/`required_bytes()`/`get_diag()`/
`is_initialized()`/`get_lifecycle_state()`/`get_scratch*()`/`get_onchip_*()`/
`get_sync_state*()`/`get_slot_count()`/`get_caps()`/`get_device()`/`get_model()`; and
sync-sidecar getters plus targeted mutators (`litenpu_rt_sync_state_bind_version()`,
`mutation_generation()`, `cache_bind_version()`, `range_used()`, `bind_valid()`,
`bind_epoch_seen()`, `bind_epoch_valid()`, `cache_entries_const()`, `ranges_const()`,
`cache_prepare()`, `cache_reserve()`, `cache_entry_store()`, `cache_entry_invalidate()`,
`range_store()`, `set_range_used()`, `set_bind_valid()`). The `OWNERSHIP_MANIFEST`
`runtime_caller_allocated` contract lists the complete structs, required accessor
declarations/definitions, and readonly views vs owner-private mutable fields; production
non-owners that directly access runtime fields (direct/value/deref/cast/alias/chained/
accessor-return expressions) fail the ownership guard, while `litenpu_runtime.h` remains a
shared-include header. In P6.S3 all runtime/workspace/model/sync test and profiling probes
are migrated to these accessors/mutators while continuing to compile against the complete
types for stack/static allocation and the `litenpu_rt_workspace_cfg_t::sync_state` pointer
API; the new `runtime_probe_direct_field_access` rule detects direct field access in embedded
C harness strings (including comments/strings exclusion, declaration/parameter/cast/alias/
chain/accessor-return binding, and `*.sync_state->field` dereference) across
`test/test_*.py`/`test/profiling/**/*.py` (only the guard fixture suite is exempt), and no
test field-exposing header or macro is permitted.

`litenpu_session_create()` and `litenpu_model_create_context()` call
`litenpu_runner_create_from_model()`, sharing the model's immutable runtime model and immutable
model-owned BOs without duplicating weights/epilogue/constants. Each session/context allocates
only its own mutable workspace BOs (input/arena/output slots, plus ONCHIP BOs on its affinity
core when applicable) and host scratch/template copy, using the same admission-lock/disjoint-BO
discipline. Model destroy defers finalization while child sessions/contexts remain active
(`destroy_pending`), rejects new children with `LITENPU_ERR_BUSY` after destroy is requested, and
releases the shared model BOs when the last child detaches. Session/context destroy waits/retires
in-flight async work before releasing its workspace while leaving shared model BOs alive.

The package ABI and validation contract are shared with firmware and the production PCIe boot ROM — see [§5](#5-package-binary-abi-guarantees).

### 3.6 Sessions, execution contexts and execution

```c
/* Public execution context API (canonical concurrency unit) */
void litenpu_context_cfg_init_default(litenpu_context_cfg_t *cfg);
int  litenpu_model_create_context(const litenpu_model_t *model,
                                  const litenpu_context_cfg_t *cfg,
                                  litenpu_context_t **ctx_out);
int  litenpu_model_create_context_ex(const litenpu_model_t *model,
                                     const litenpu_context_cfg_t *cfg,
                                     litenpu_context_t **ctx_out,
                                     litenpu_load_diag_t *diag_out);
void litenpu_context_destroy(litenpu_context_t *ctx);
int  litenpu_context_bind_io(litenpu_context_t *ctx, const char *name,
                             const litenpu_tensor_view_t *view);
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

/* Stable single-context sugar API (one implicit context) */
void litenpu_session_cfg_init_default(litenpu_session_cfg_t *cfg);
int  litenpu_session_create(const litenpu_model_t *model,
                            const litenpu_session_cfg_t *cfg,
                            litenpu_session_t **sess_out);
void litenpu_session_destroy(litenpu_session_t *sess);
const char *litenpu_session_last_error(const litenpu_session_t *sess);

int litenpu_session_run(litenpu_session_t *sess, const litenpu_tensor_view_t *inputs,
                        uint32_t num_in, litenpu_tensor_view_t *outputs, uint32_t num_out,
                        litenpu_run_stats_t *stats_out);
int litenpu_session_run_async(litenpu_session_t *sess, const litenpu_tensor_view_t *inputs,
                              uint32_t num_in, litenpu_tensor_view_t *outputs, uint32_t num_out,
                              litenpu_async_handle_t *handle_out);
int litenpu_session_poll(litenpu_session_t *sess, litenpu_async_handle_t handle);
int litenpu_session_wait(litenpu_session_t *sess, litenpu_async_handle_t handle,
                         uint32_t timeout_ms, litenpu_run_stats_t *stats_out);
int litenpu_session_run_batch(litenpu_session_t *sess, const litenpu_batch_item_t *items,
                              uint32_t num_items, uint32_t flags,
                              litenpu_run_stats_t *stats_out);
```

**Context and concurrency rules:**
`litenpu_context_t` is the public execution concurrency unit. Create one context per
worker/thread/infer-request from an immutable `litenpu_model_t` (which must outlive it; model
destroy is deferred until children detach). Distinct contexts on the same model may run
concurrently: each owns a private workspace (isolated mutable BOs, staging, shape cache, bound
I/O views, async state) while sharing the model's immutable BOs. A context itself is **not**
thread-safe: operations within one context are in-order, and concurrent submissions on the same
context (or any submit while an async request is still in flight) are rejected atomically with
`LITENPU_ERR_BUSY` before view resolution/device/queue mutation. There is no silent queueing, no
implicit lock, and no explicit stream. `litenpu_session_t` is a single-context sugar API over
one private session/runner; its `thread_safe` knob serializes session entry points when platform
mutex hooks exist. Unlike a single context, a session tracks multiple async slots
(`LITENPU_SESSION_MAX_ASYNC_SLOTS` / `async_slot_cap`) and can have multiple pure-HW
single-segment requests in flight when the underlying runner has grown enough arena slices (lazy
`litenpu_runner_ensure_arena_slots()`; the first public `litenpu_session_run_async()` with growth
allowed requests up to the session async-slot cap capped at 4, so a workspace may grow and an
admitted ONCHIP workspace may demote to DDR fallback on that first async submit); requests beyond
the achieved slot capacity return `LITENPU_ERR_BUSY` before mutation. `litenpu_context_run_async()`
remains single-flight per context (a second submit returns `LITENPU_ERR_BUSY`) and does not grow
the workspace. Kernel graph-cache and ONCHIP/mixed shared-root models grow up to achieved
capacity; compatible width-32 windows (including demoted-ONCHIP batch4 slices with identical
binding space/window offsets) reuse the single baked descriptor copy and share one graph handle
with per-item bindings, while only shifted/mixed shared-root windows use independent per-slot
stream templates/graph handles per distinct window (width-64 relocation plans, strict
ONCHIP workspaces without fallback admission, and non-host-visible workspace roots stay
depth-1/single-item deterministically; admitted ONCHIP workspaces may demote to DDR fallback when
fallback is enabled; memory-tight growth achieves fewer slices deterministically). Non-pure-HW
plans still run
synchronously inside the session/context async slot and return replayable handles.

`litenpu_context_bind_io()` binds a named input or output from the model metadata. It validates
exact name, dtype compatibility (including FP32 boundary views for INT8/UINT8 models), layout
enum, logical shape (exact shape, or NHWC/NLC permutation for `RAW`/`NHWC` views), ndim, byte
size/element count, and BO/strides via the shared view validator; deterministic errors are
`NULL_PTR`, `INVALID_ARG`, `UNSUPPORTED_DTYPE`, and `BOUNDS`. Bound views are stored per context:
`run`/`run_async`/`run_batch` may pass `NULL`/`0` on a side to use bound views (`run_batch` with
`items == NULL && num_items == 0` runs one bound item; each non-NULL item side resolves the same
way). `litenpu_context_last_error()` and `litenpu_session_last_error()` return a per-core local
error message set by the last failing call and cleared on success; out-of-memory/workspace-
admission errors propagate directly from the underlying session/runner. The only public
`char last_error[]` storage member is the per-core `struct litenpu_exec_error_state` owner
defined in `driver/include/internal/litenpu_exec_error_internal.h` (one owner instance
allocated per execution core via the opaque core pointer, never a global/static buffer); that
same per-core struct also holds the internal context error buffer `ctx_last_error[]` and the
`err_spin` lock used by the formatting/query/clear helpers in
`driver/common/litenpu_exec_error.c` (rc suffix appended into the message, pointer lifetime
stable per core). Context/session handles carry no error buffer state, so distinct
contexts/sessions on one model keep isolated error strings and
`clear`/rc-format/pointer-lifetime semantics are preserved.

**Execution semantics (Phase 5 serial plan executor, extended in Phase 7):** execution walks the frozen v6 plan
`steps[]` strictly in declared array order on one selected core/CommandRing. `COMPUTE_HW` steps
submit their frozen relocated 64-byte `HWTileDesc` templates in declared order via
`litenpu_submit_graph`; mechanically contiguous `COMPUTE_HW` template ranges may coalesce into
one HW segment submission. Non-HW steps (CPU fallback / layout / copy / quantize) execute on the
host CPU through `litenpu_cpu_step_exec()` over decoded `LOP1` `OpRecord`s; `FORCE_CPU` executes
every step through the CPU mapping and, on public runner/context/session paths, sets
`force_ddr_workspace` so plan-declared ONCHIP workspace slots are admitted directly as
host-visible DDR ARENA even when per-core ONCHIP capacity is free (0-ULP); `AUTO_CPU` keeps
ONCHIP placement and only demotes to DDR ARENA fallback on capacity exhaustion/slice growth when
fallback admission is enabled. `engine_id` is resource-classification metadata only and
never reorders steps; `waits_on` and `access[]` are validated statically at load (cleared waits,
out-of-range/self/forward waits, and uncovered WAW/WAR/RAW conflicts are rejected with
`LITENPU_ERR_BAD_PLAN`; unknown step kinds/engine IDs/malformed payloads also reject
`BAD_PLAN`). `tile_loop.pipe_depth > 0` and `COMPACT_ROWS` reject with
`LITENPU_ERR_UNSUPPORTED_OP`; `SYNC_RANGE` is a serial barrier between already-ordered HW
segments. Before each HW segment submission, exact workspace access spans read/written by that
segment are coalesced and synced `TO_DEV` via `litenpu_bo_sync_range()`; after the wait, exact
produced spans are synced `FROM_DEV`. Immutable model-owned slots, plan-declared ONCHIP slots
(skip keys on model slot `space_id == ONCHIP`, so even demoted ONCHIP workspace slots never emit
host BO cache maintenance), unused slots, and zero-length ranges are skipped, so shared
weights/CONSTANTS are never whole-BO synced. Synchronization schedules are cached per workspace in a runtime/workspace-owner-owned
`litenpu_rt_sync_state_t` sidecar (`LITENPU_SYNC_CACHE_ENTRIES = 24`,
`LITENPU_SYNC_CACHE_RANGES = 96`) linked from `litenpu_rt_workspace_t.sync_state` and passed
explicitly to the stateless executor (the executor owns no sync cache state), keyed by
plan/step range/direction/input-pre-sync/skip mask, override signature, and workspace binding
generation; cached ranges are coalesced in place (same slot/direction, overlapping or adjacent)
while replay preserves pre-coalesce `range_count_before` and emits the identical coalesced sync
bytes/calls (warm schedules skip per-access traversal; binding-generation/BO-incarnation changes
invalidate; repeated warm inference does not increment the sidecar version/range counters).
Workspace init/reinit/fini zero-reset the sidecar; recovery invalidates the binding snapshot
and bumps `bind_version`/`mutation_generation` so cached ranges are reset lazily on the next
sync via `cache_bind_version != bind_version`.
Runner scratch regions (per-runner cache, async header, async slot states, slice BO views, and
async input/output descriptor areas) are computed by one internal layout helper
(`litenpu_runner_scratch_layout_calc()` in `litenpu_runner_async.c`, declared in
`litenpu_runner_internal.h`; runner split layout types and alignment/capacity constants live in
`litenpu_runner_private.h`) used for cache lookup, async init, required-scratch sizing,
runner creation, and layout/bounds validation; shared `runner_scratch_align_off()` (helper and
hot-path async lookup) and `runner_desc_strides()` (layout helper and batch-state sizing/init)
own alignment/stride arithmetic once, explicit region-order/non-overlap/capacity invariants and
compile-time `LITENPU_RUNNER_SCRATCH_WORST_CASE_BYTES <= LITENPU_RUNNER_STATIC_SCRATCH_BYTES`
assertions bind the helper to the static profile capacity (an oversized static-profile request
returns `LITENPU_ERR_ARENA_TOO_SMALL` instead of silently reducing async slots), and kernel
batch group-submission state lives in a dedicated explicit `batch_state` substructure with
independent host-allocation/lifecycle (not an implicit `kg_cache` tail; eligible host runners
allocate `kg_cache` and `batch_state` separately, with warm inference allocation behavior
unchanged). Offsets are relative to the supplied scratch
base, and every region start (`base + cache_off`, `base + async_off`, `base + slots_off`,
`base + slice_off`, `base + desc_off`) is 64-byte aligned in absolute memory for arbitrary
bases, including unaligned caller scratch buffers: with base misalignment `m`, `cache_off =
(64 - m) % 64`, `async_off = cache_off + ceil64(cache_bytes)`, and the remaining async
subregion offsets retain that same absolute 64-byte alignment (aligned bases keep
`cache_off == 0` and the original layout/`total_bytes`; `required_bytes = cache_bytes +
async_bytes + 192` is base-independent and covers the worst unaligned leading alignment plus
header alignment). Measured LP64 contract: aligned 1/1/6/4 `async_off=5504`,
`total_bytes=10,880`, `required_bytes=11,064`; aligned worst-case 32/32/16/4 `async_off=5504`
(`async_bytes=14,784`), `total_bytes=20,288`, `required_bytes=20,472`; max unaligned
`total_bytes=10,943` (1/1/6/4) / `20,351` (32/32/16/4), all <= `required_bytes`; RV32
worst-case `required_bytes=15,832`. The P7.S1 `litenpu_cmd_graph_t` canonical-reloc fields
raise the worst-case budget from 20,216 to 20,472 B (`<= 20,480 B` static scratch block,
8 B margin, compile-time static assert holds); static pool sizes/spans remain unchanged. The async header hot-path lookup computes the same absolute
64-byte-aligned cache-end address via the shared `runner_scratch_align_off()` primitive instead
of re-evaluating the full layout helper per async item, so init/get/helper agree for aligned
and unaligned bases.

**Input/output staging and prepack (Phase 5):** FP32 inputs with strided views or `NCHW`/`NCL`
layout transforms are fused-quantized and re-laid-out in one pass into staging by
`lp_layout_quantize_f32_strided()` (ties-to-even rounding and saturation clamped identically to
the CPU quantizer; trailing FP32 input temp removed). Contiguous `NONE` FP32 input quantization
retains the direct single-pass path; the v6 prepack input path already fused layout+quant+channel
padding (`lp_layout_prepack_view_u8()`) and session bindings write the prepack result directly into
runner workspace input storage (no intermediate staging write + workspace copy; arities above 32
keep the legacy staging fallback). An additive native prepacked-storage caller-BO form is also
accepted for v6 prepack inputs: a contiguous `RAW` view whose element count equals the
`V6IoRecord` `storage_bytes` on a 64B-aligned BO is validated (dtype/layout/strides/BO bounds)
and bound/copied as prepacked storage without re-running prepack; when direct-IO eligible it
binds with zero input copy passes, while explicit logical `LOGICAL`/`NCHW`/`NCL`/logical-sized
`RAW` views keep the existing prepack/quantization path. On the output side, `litenpu_exec_io.c::sess_unpack_output_view()` fuses FP32
dequantization with strided/layout-transformed unpack into the caller view via
`lp_layout_dequantize_f32_strided()` (contiguous `NONE` FP32 outputs remain a direct
`litenpu_cpu_dequantize_f32()` pass; non-FP32 strided/layout outputs use the layout/strided
unpack helpers). The user-tensor ↔ canonical-descriptor boundary lives solely in
`litenpu_exec_io.c` (`sess_prepare_input_binding`/`sess_unpack_output_view`); scalar FP32
quant/dequant semantics are shared from `litenpu_layout_f32.c`
(`lp_layout_quantize_f32_scalar`/`lp_layout_dequantize_f32_scalar`) by both the CPU helpers and
the fused strided/layout primitives. All runtime layout/stride/tail/weight/tile/group transforms
and geometry derivation are consolidated in the approved pure layout modules `litenpu_layout.c`,
`litenpu_layout_f32.c`, `litenpu_layout_runtime.c`, plus helper-only `litenpu_layout_view.c`
(declarations only in `litenpu_layout.h`/`litenpu_layout_view.h`), and runtime modules call
approved `lp_layout_*` helpers. In the current tree the legacy descriptor emitter is
removed: `litenpu_emit_*` definitions/calls and `litenpu_cmd_builder_ops.c`/
`litenpu_cmd_builder_internal.h` are gone, `compiler/plan_emitter.py` is the sole op→64B
`HWTileDesc` emitter, and `litenpu_cmd_builder.c` is a 149-line graph container/reloc/finalize
module (42 `driver/common/*.c` modules including the P6.S1 split runner owner modules;
literal §5.7 raw grep 25/42 is informational only, not an
acceptance claim).

**Shared contracts and guards:** Ownership/declaration-only header rules and descriptor guards
(`descriptor_emitter_reintroduction`, `descriptor_bitfield_mirror`,
`kernel_handwritten_op_branch`) plus ownership/operator/validator rules are enforced by
`tools/check_layers.py` + guard suites (`test_architecture_boundaries.py` canonical cached gate,
`test_p3a_boundary_rules.py`, `test_phase6_lint_rules.py`, `test_ownership_rules.py`,
`test_operator_registry.py`, `test_layout_runtime_residuals.py`). `OWNERSHIP_MANIFEST`/`OWNERSHIP_RULES`
(`ownership_private_field_access`, `ownership_include_direction`, `session_shell_ownership`,
`single_error_diag_owner_failures`, `runtime_probe_direct_field_access`,
`prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, `graph_handle_owner_violation`,
`validator_submodule_ownership`; never baselined) and `OPERATOR_METADATA_RULES`
(`operator_metadata_manual_mirror`; never baselined) are paired with the deterministic
`tools/ownership_metrics.py --stage <id>` gate. Legal stages: `P5.S2`/`P5.S3`/`P5.S4`/`P5`,
`P6.S1`–`P6.S4`/`P6`, `P7.S1`–`P7.S3`/`P7`, `P8.S1`–`P8.S9`/`P8`, `P10.S1`/`P10.S2`/`P10`;
`P5.S1`/unknown exits rc=2; a threshold failure still writes JSON and exits rc=1; the full 15-key
active set applies at `P8.S8`/`P8.S9`/`P8`/`P10.S1`/`P10.S2`/`P10` (`threshold_failures=[]`,
12/12 complete representative call chains, `max_public_to_leaf_hops<=3`, `direct_bypass_calls=0`).

- **Fixed execution-core header matrix:** five owner `.c` files `litenpu_exec_core.c`,
  `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`, `litenpu_exec_async.c`,
  `litenpu_exec_error.c`; opaque `litenpu_exec_core.h`; declaration-only
  `litenpu_exec_core_internal.h` (only the five core owners); core-private
  `litenpu_exec_core_private.h` (`litenpu_exec_core.c` only); per-owner
  `litenpu_exec_{io,shape_cache,async,error}_internal.h`; `litenpu_model_internal.h` for
  `litenpu_model.c` only. Session/Context are thin shells: only `litenpu_session.c`/`.h` under
  the session prefix (`litenpu_session_internal.h` deleted; `litenpu_session_io.c`/`_model.c`
  removed), handle fields `{core, owns_heap_struct, static_slot}`, no forwarding macros/loops/
  state caches/direct runner calls, `litenpu_session.c` ≤150 lines, context bound IO/batch
  storage owned by `exec_io`/`exec_async`.
- **Single per-core error/diag owner:** unique public `char last_error[` storage member in
  `struct litenpu_exec_error_state` (`litenpu_exec_error_internal.h`, with internal
  `ctx_last_error[]`/`err_spin`; no global/static/by-value owner state, non-core pointer fields,
  or context/session/runner/delegate copies); no public `litenpu_load_diag_t` state fields/copies
  in context/session/runner/delegate/core; internal `lp_load_diag_t` only as
  `litenpu_rt_model.load_diag`/`litenpu_rt_workspace.diag` owner fields with const getters; one
  non-static pure converter `litenpu_exec_error_load_diag_convert()` in `litenpu_exec_error.c`.
  `--stage P5.S4`/`P5` activate `single_error_diag_owner_failures=0`,
  `last_error_storage_declarations==1`, `call_chain_max_hops<=3` (baseline 3),
  `direct_bypass_calls=0`, and complete representative chains alongside the P5.S2/P5.S3 metrics.
- **Runtime caller-allocated ownership:** `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/
  `litenpu_rt_workspace_t` remain complete caller-allocated definitions in shared internal
  `litenpu_runtime.h` (stack/static allocation, `litenpu_rt_workspace_cfg_t::sync_state`, zero
  heap/static pool/RV32, no opaque creation API) with 88 narrow accessor/mutator declarations in
  `litenpu_runtime.h` and non-static definitions in `litenpu_runtime.c`; readonly views vs
  owner-private mutable fields are enforced by `runtime_caller_allocated_contract_failures`
  (informational) and non-owner direct/value/deref/cast/alias/chained/accessor-return field
  accesses are rejected by module-level type binding while `litenpu_runtime.h` stays
  include-allowed. Runtime-owned hot-path snapshot/preparation helpers (`litenpu_rt_hot_view_get`,
  `litenpu_rt_cache_ws_view_get`, `litenpu_rt_workspace_get_scratch_view`,
  `litenpu_rt_workspace_batch_view_get`, `litenpu_rt_workspace_sync_begin_cache_view`,
  `litenpu_rt_sync_state_cache_view`, etc.) keep callers accessor-only with caller-owned
  by-value views. `--stage P6.S3` activates `runtime_probe_direct_field_accesses=0` after the
  complete test/profiling probe migration: `test/test_*.py` and `test/profiling/**/*.py`
  embedded C harness strings are scanned with comment/string exclusions and type-bound field
  detection (only `test/test_ownership_rules.py` synthetic fixtures are exempt); accessor-only
  reads/writes, full-type stack/static declarations, and `wcfg.sync_state` assignment remain
  allowed. Runtime/workspace `pending_legacy=[]`, `cross_layer_private_field_accesses=0`, and
  `ownership_include_direction=0`.
- **Runner split/scratch and call-chain audit:** the `runner` owner group covers
  `litenpu_runner.c` (lifecycle/init/destroy, host/device helpers, introspection),
  `litenpu_runner_io.c` (IO/prepack/cache/direct-IO/pinning/copies, hot IO stats/workspace-sync
  helpers), `litenpu_runner_templates.c` (templates/reloc/baking), `litenpu_runner_kg.c` (kernel
  graph cache/CRC/bindings), `litenpu_runner_async.c` (sync/async/batch orchestration, scratch
  layout/async slots/batch, hot helpers/flag validation), and retained
  `litenpu_runner_rows.c` (row layout/copies). Declaration-only `litenpu_runner_internal.h` is
  allowed for runner modules plus existing core callers `litenpu_exec_{core,io,async}.c`;
  owner-only declaration-only type-layout `litenpu_runner_private.h` allows named layout types
  via an explicit `allowed_headers` edge to `internal.h` (no function bodies/static inline/mutable
  globals); all runner `.c`/`.h` and prefix `litenpu_runner_` are in kernel forbidden sets. Runner
  scratch uses the single `litenpu_runner_scratch_layout_calc()` helper with compile-time
  worst-case/static assertions; kernel batch state has an explicit dedicated `batch_state`
  substructure; static-profile capacity behavior is explicit/tested (no silent async-slot shrink;
  deterministic `ARENA_TOO_SMALL`). `--stage P6.S4`/`P6` enforce the 9-key P6 set with
  `call_chain_max_hops<=3`, `direct_bypass_calls=0`, 12/12 complete representative chains
  (public Context/Session -> Tier1 execution core -> Tier2 runner/executor/scheduler/runtime
  helpers -> Tier3 `backend_ops`/backend leaf), and representative `unresolved_calls=[]`;
  selected-chain unresolved symbols fail `call_chain_incomplete:<entry>`, auxiliary unknown
  symbols stay informational. `ownership_forwarding_only_wrapper_findings()` with the
  forwarding-wrapper allowlist rejects new forwarding-only wrappers on representative chains;
  prepared relocated template copies are baked per runner when `enable_hw_baking` is true or
  emitted per-run otherwise, and `static_desc_buf`/capacity supplies caller-owned descriptor
  storage.
- **Reloc/binding authority, kernel boundary and graph handles:** the freestanding
  `driver/common/litenpu_reloc_binding.c` + `driver/include/internal/litenpu_reloc_binding.h`
  (kernel shared subset via `driver/sources.mk` `LITENPU_DRIVER_KERNEL_SHARED_SRCS`, owner group
  `reloc_binding`, manifest `reloc_binding_helper`) is the single relocation/binding semantic
  implementation for width32 TILE fields/field-space mapping, width64 address-free
  `OP_SET_BASE` resolution/payload-zero checks, value/bias/template patching, bounds/span/
  address-fit checks, table validation, and per-space READ/WRITE/NO_SYNC derivation consuming
  generated `lp_hwd_*` constants. Kernel `npu_graph.c` independently validates every user
  descriptor/reloc and derives `space_access_flags`; `npu_queue.c` uses narrow scheduler lifecycle
  APIs (no `litenpu_internal.h` or userspace scheduler/device-state access); `backend_npu_dev.c`
  forwards raw canonical UAPI `npu_graph_reloc_v2`-layout relocs plus BO handle/offset only (no
  runtime->v2 translation/flag synthesis); validator, loader, runtime, scheduler, baremetal, and
  mock delegate to the same helper. Kernel-shared source/header/internal-header lists are explicit
  in `driver/sources.mk`/`driver/kernel/Makefile`; kernel core/bus direct includes use an explicit
  allowed-header list. Kernel-mode plan graph production (`litenpu_executor.c` graph builder +
  runner-owned canonical reloc scratch in `litenpu_runner_kg.c`, bounded `template_count * 24 B`
  for kernel-ops width64 plans) populates canonical raw width64 UAPI relocations for every
  `OP_SET_BASE` descriptor with plan `ABS_BASE`/`BASE_PLUS_OFFSET` kind/delta preserved and strips
  the template address payload to address-free zero before graph-key CRC; exact-capacity caller
  `static_desc_buf` allocates bounded create-time host reloc scratch (warm allocation 0, caller
  buffer never overflowed); `litenpu_cmd_graph_reset` clears `uapi_relocs`/`num_uapi_relocs`; no
  double translation is emitted for runtime-relocated width32 TILE fields; legacy scheduler
  `graph->relocs` remains rejected by the kernel backend. Scheduler thin APIs
  `litenpu_sched_submit_batch_ext`/`wait_fence_ext` (plus graph ensure/release helpers) carry
  kernel batch/fence delegation; runner kg cache is the single graph-handle owner
  (`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`; core/entry
  never dereference `prepared_graph`/`kernel_graph_handle`). UAPI/v6 schema/descriptor/reloc
  bytes/RTL are unchanged.
- **Validator/operator metadata and P10 cleanup:** five validator owner modules (`litenpu_plan_validator.c`
  + `litenpu_plan_validator_{plan,reloc,payload,hardening}.c`) sit behind declaration-only
  owner-only `litenpu_plan_validator_internal.h` with `validator_submodule_ownership` (owner-only
  includes, declaration-only body/no mutable globals, 9 narrow APIs, prefix layout-derivation ban)
  and shared `_validator_sources()` harness helper. `spec/ops.json` (plus `spec/ep_context.json`
  for Stage 3A EPContext) and the 11 generated artifacts (`GENERATED_RELS=11`, including
  `adapters/onnxruntime/_ep_context_gen.py` and adapter-local
  `adapters/onnxruntime/_ep_context_gen.h`) are generated by `tools/gen_contracts.py`, with
  operator metadata queried through `compiler/operators.py`; the zero-baseline
  `operator_metadata_manual_mirror` guard has exact 7
  `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS`, and descriptor
  aliases `LITENPU_OP_SET_BASE`/`LITENPU_OP_NOP_FENCE`. Additional guards include
  `legacy_hardware_template_marker`, `phase3a_dynamic_hook_dispatch`, `layout_primitive_ownership`,
  `validator_layout_derivation`, `mock_hardware_overlap_claim`, `loader_layout_derivation`,
  `oracle_independence_import`, `oracle_shared_math_symbol`, `legacy_pkg_abi_version_min`,
  `legacy_v5_package_surface`, and the four `CPU_FALLBACK_FREEZE_RULES` (`cpu_fallback_op_case_set`,
  `cpu_fallback_op_branch_set`, `cpu_fallback_file_set`, `cpu_fallback_symbol_set`; never
  baselined); `oracle_shared_math_symbol` locks `compiler/emulator.py` + private
  `compiler/emulator_math.py` to allowlisted pure constants/types. Baseline
  `tools/architecture_baseline.json` has 22 narrow entries; `check_layers.py` is
  `PASS: findings=98 baselined=98 non_baselined=0`; `gen_contracts.py --check` is
  `Contract check OK`. P10.S1 consolidated duplicate guard scans/ownership caches without
  weakening fail-closed rules; see [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md)
  for exact removed/kept items.

**Runtime direct-IO, staging reuse and CPU-fallback behavior:** eligible 1-in/1-out RAW
dense caller-BO runner bindings use direct-IO slot overrides (borrowed caller BOs, per-slot
logical offsets, local/async binding tables, coherent skip-sync mask) and skip input/output
workspace copies: measured runner staging copies drop from 2 passes / 256 B to **0 passes / 0 B**
via `litenpu_runner_get_io_copy_stats`/`litenpu_runner_reset_io_copy_stats` (internal
instrumentation; non-RAW/padded/aliased/data-pointer paths retain staging copies; framework
ORT/ET LOGICAL wrapper paths still total 4 boundary passes — 2 staging + 2 runner workspace
copies — and are not claimed as 0). Staging buffers are reused across warm sync/async/batch calls
(cache keyed on exclusive pin ownership; session-owned reusable fallback for async/cache-disabled),
context batch items beyond 16 use a context-owned reusable buffer, session >16 IO tracking lists
are allocated once per session/slot, and caller-facing execution remains 0-ULP; disclosed one-time
allocations are cold staging 256 B, lazy >16 context capacity growth 544/768 B, and one-time async
slot tracking 7616 B (no "zero on every first call" claim).
CPU-fallback layers map compiler v6 weights correctly (`GEMM`/`CONV2D`/`DEPTHWISE_CONV2D`
always tile-packed; `CONV_TRANSPOSE2D`/`PRELU`/`GROUPNORM`/`GATHER` raw), and HW
`IM2COL_NEEDED` steps materialize activation scratch through approved
`lp_layout_hw_input_prepass`/`lp_layout_hw_scratch_geom`/`_group_offset` helpers in the executor
prepass (with multi-layer segment split/sync and grouped per-group scratch, `pure_hw_single_seg=false`).
Parsing/quant helpers are unchanged from the Phase 5 public API contract.

**Async / poll / wait / cancel:** `run_async()` gives real asynchronous CommandRing execution
for pure-HW single-segment plans. The runner starts with one workspace root slot
(`litenpu_runner_num_arena_slots() == 1`) and lazily grows synthetic per-slot slice views on
demand via `litenpu_runner_ensure_arena_slots()` on eligible pure-HW single-segment paths
(including kernel graph-cache and ONCHIP-layout models when growth is permitted; bounded by
`LITENPU_RUNNER_ASYNC_MAX_SLOTS` / `async_slot_cap`; workspace root BO count unchanged; ONCHIP
workspaces demote to DDR fallback on grow when fallback admission is enabled). Each context
permits one active in-flight request (a second submit returns `LITENPU_ERR_BUSY` before
mutation) and does not grow the workspace; public session `run_async()` lazily requests up to its
async-slot cap (capped at 4) on first use and can keep multiple pure-HW single-segment requests
in flight across distinct arena slots up to its bounded capacity and the runner's achieved arena
slots (verified slot isolation/0-ULP in `test/test_p6_baremetal_batch.py`,
`test/test_context_concurrency.py`, and mixed/ONCHIP kernel
`test/test_batch_group_submission.py` / `test/test_p10_context_residency.py`; kernel
graph-cache and ONCHIP/mixed shared-root models reuse the single baked descriptor copy and one
graph handle for compatible width-32 windows (including demoted-ONCHIP batch4; per-item bindings
remain distinct), while shifted/mixed shared-root windows use independent per-slot stream
templates/graph handles per distinct window; width-64 relocation plans, strict ONCHIP workspaces
without fallback admission, and non-host-visible workspace roots stay depth-1/single-item
deterministically). Non-pure-HW plans (hybrid or multi-segment) run
synchronously inside the async slot and return a replayable handle whose `poll`/`wait` reports
the completed result. `poll()` returns `LITENPU_POLL_DONE`,
`LITENPU_POLL_PENDING`, the run's error code, or `LITENPU_ERR_JOB_NOT_FOUND` for unknown/stale
handles; repeated poll after completion reports `DONE` until consumed. `wait()` consumes
stats/output write-back once (also valid after `poll()` returned `DONE`); a wait timeout returns
`LITENPU_ERR_HAL_TIMEOUT` and leaves the context busy, the handle pending, and BO pins retained,
so retry or cancel remain valid. `cancel()` succeeds (`LITENPU_OK`) for a queued/deferred
scheduler request, removing it, releasing its pins, and retiring the handle with a non-success
`LITENPU_ERR_BUSY` completion reported by subsequent poll/wait; an in-flight/ring-committed
request returns `LITENPU_ERR_BUSY`, and an unknown handle returns `LITENPU_ERR_JOB_NOT_FOUND`.
Destroying a context/session with in-flight work waits/retires it before releasing resources; it
never unpins/frees a pending request and, on host/mock/bare-metal paths, loops bounded wait/poll
slices until terminal completion/fault/cancel/reset drain. **Kernel-backend limitation (known residual):**
`litenpu_soft_reset_core()` and `litenpu_device_reset()` return `LITENPU_ERR_UNSUPPORTED_OP`
(`driver/common/litenpu_bo.c`), so a kernel fence that never progresses and only
returns `LITENPU_ERR_HAL_TIMEOUT` can make runner/session/context destroy wait without a bound (no
use-after-free, but unbounded wait); non-kernel paths retire via watchdog/reset/drain.

**Batch:** `run_batch()` accepts `LITENPU_BATCH_FLAG_DMA_COHERENT_IO` and
`LITENPU_BATCH_FLAG_GROUP_WAIT`, and rejects `LITENPU_BATCH_FLAG_SPREAD` (reserved/removed bit;
public `LITENPU_ERR_UNSUPPORTED_OP` / kernel UAPI `-EOPNOTSUPP`, never a silent no-op) and
unknown flag bits with `LITENPU_ERR_INVALID_ARG` (`-EINVAL` kernel UAPI). `num_items == 0`
returns `INVALID_ARG`; `items == NULL` returns `NULL_PTR` (except the context bound-item
`NULL/0` form). Non-kernel/direct batch uses the bounded multi-slot slice path when the runner
supports it (session direct path submits up to W achieved arena slots in flight and drains them
in submission order; `litenpu_runner_run_batch_bo()` uses bounded multi-async frames when direct
caller BO parents are eligible, otherwise per-frame staged serial fallback; not limited to
`num_items <= 8`). The kernel batch path uses bounded up-to-W=4 chunks on eligible pure-HW
single-segment width-32 plans (`litenpu_runner_batch_capacity()` returns 1 when ineligible or the
achieved slice count after memory-tight growth): prepares per-item workspace slices/bindings with
cached graph handles reused across identical template windows and independent per-window
handles/relocated templates when windows differ (e.g. mixed shared-root/ONCHIP slots), issues one
`submit_batch_ext` carrying all chunk items, waits exactly once on the
returned group fence
(`GROUP_WAIT` maps deterministically to `NPU_BATCH_GROUP_FENCE`; without `GROUP_WAIT` the
backend still returns `group_fence` as the sole handle because no per-submit fence array is
requested), then finishes/unpacks each item; 5 items deterministically chunk `4 + 1` when full
capacity is achieved, while memory-tight growth achieves fewer slices (2-item batches grow only 2
slices). Workspace
grow slices replace workspace root BOs in place (3 roots for the micro fixture, BO count
unchanged, one-time cold growth, warm heap/BO alloc 0). `DMA_COHERENT_IO` deterministically
skips **per-frame external output-BO publish sync (`LITENPU_SYNC_TO_DEV`)** on supported direct
runner paths: runner async, synchronous and non-pure fallback paths through internal
`litenpu_runner_run_multi_flags()` (used by session/context batch for pure-HW and
layout-only/hybrid/CPU-fallback plans), and `litenpu_runner_run_batch_bo` (no per-frame
`TO_DEV` output sync plan at batch end). Staging copies and internal workspace INPUT/OUTPUT
boundary sync remain required because canonical descriptors bind workspace BOs, not caller BOs.
The public `litenpu_runner_run_multi()` path keeps default output-BO sync. The kernel batch path
accepts/forwards the public flag but kernel BO sync remains kernel-managed from binding flags
(`NPU_BIND_NO_SYNC` for device-local); there is no separate kernel UAPI coherent batch flag.
Measured host/mock §5.7 targets: pure 3 sync runs 13 ioctl-class, hybrid 3-seg 3 runs 39, 3-item
batch cold core 9 / warm 8, real-backend cold 19 with disclosed one-time workspace grow +10
(3 `BO_CREATE`+3 `BO_MAP`+3 `BO_DESTROY`+1 `QUERY_DEVICE`, 3 mmap); model BOs 3 shared across
contexts (delta 0), 3 workspace roots/context, warm alloc 0, explicit-range BO_SYNC
(0 full-BO/zero-size sentinel). Board/hardware timing is not claimed (host/mock evidence only).

**Internal runner / bare-metal execution surfaces:** the static-link internal runner API
(`litenpu_runner_create[_from_model]`, `litenpu_runner_run_multi`/`run`,
`litenpu_runner_prepare_async`/`submit_async`/`poll_async`/`finish_async`/`wait_async`,
`litenpu_runner_run_batch_bo`) and bare-metal `litenpu_bm_model_run_batch()` execute through the
same production serial executor/CommandRing path (real execution, not a placeholder). Direct runner
async APIs accept pure-HW single-segment plans and return `LITENPU_ERR_UNSUPPORTED_OP` otherwise;
the session/context async wrappers apply the synchronous-fallback behavior described above.

**Remaining deterministic rejects:** malformed/unsupported plans still reject without execution —
v4/v5/unknown packages `LITENPU_ERR_BAD_ABI`, geometry/required-feature mismatch
`LITENPU_ERR_HW_CAPS_MISMATCH`, static `waits_on`/conflict-closure/malformed-step violations
`LITENPU_ERR_BAD_PLAN`, unsupported feature/capability gates (for example `pipe_depth > 0`,
`COMPACT_ROWS`, reserved/removed `SPREAD` bit, non-pure-HW direct runner async, unsupported
layout/dtype) with `LITENPU_ERR_UNSUPPORTED_OP`/`LITENPU_ERR_UNSUPPORTED_DTYPE`. `-9` is not a
generic execution deferral anymore.

### 3.7 Delegate API (framework boundary)

```c
int  litenpu_delegate_init(const char *device_uri, const void *blob, size_t blob_bytes,
                           const litenpu_model_cfg_t *cfg, litenpu_delegate_t **out);
int  litenpu_delegate_execute(litenpu_delegate_t *dlg, const litenpu_tensor_view_t *inputs,
                              uint32_t num_in, litenpu_tensor_view_t *outputs, uint32_t num_out,
                              litenpu_run_stats_t *stats_out);
void litenpu_delegate_destroy(litenpu_delegate_t *dlg);
const char *litenpu_delegate_last_error(const litenpu_delegate_t *dlg);
uint32_t litenpu_delegate_num_inputs(const litenpu_delegate_t *dlg);
uint32_t litenpu_delegate_num_outputs(const litenpu_delegate_t *dlg);
```

`litenpu_delegate_init()` is a complete device+model+session bundle:

1. If the blob starts with the 16-byte `ETLT` header (`magic 0x544C5445`, version 1, payload length),
   it is unwrapped; a bad version returns `LITENPU_ERR_BAD_ABI`, a bad length
   `LITENPU_ERR_PKG_TRUNCATED` (`driver/common/litenpu_model.c`).
2. Device selection: explicit `device_uri` → `LITENPU_DEVICE_URI` → probe order
   `npu://`, `baremetal://` → `mock://` only when `LITENPU_ALLOW_MOCK_FALLBACK=1` and the
   library was built with `LITENPU_ENABLE_MOCK_BACKEND=1`.
3. Load + session create with default session config, then store device/model/session in the delegate.

The delegate loads v6 packages, validates the `ETLT` header/metadata, and executes through the production session/runner path: `litenpu_delegate_execute()` delegates to `litenpu_session_run()` (delegate `last_error` reflects the session). It therefore returns `-9 LITENPU_ERR_UNSUPPORTED_OP` only for genuinely unsupported features/capability gates (for example unsupported batch flags/plan features), not as a generic deferral. The delegate public API remains available as a device+model+session convenience wrapper, but the ORT and ExecuTorch runtime adapters do not use `litenpu_delegate_*` or `litenpu_session_*`: they hold an immutable shared `litenpu_model_t` and per-request/per-thread `litenpu_context_t` instances over public `litenpu.h` only (see §7.2 and §8.1). See [`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md) for P1–P10 commit/verification history.

### 3.8 Monitor API and `litenpu_monitor` CLI (P1; P2 auto clock)

`driver/include/litenpu_monitor.h` (included by `litenpu.h` at the bottom, so public monitor
declarations are visible through the single public header) exports seven `LITENPU_API` functions;
`liblitenpu.so` owns Linux UAPI translation, device enumeration, sysfs/PCIe BDF/link enrichment,
per-TGID client aggregation, sorting, and error mapping; callers own all returned arrays:

```c
int  litenpu_monitor_list_devices(litenpu_monitor_device_desc_t *devices_out,
                                  uint32_t max_devices, uint32_t *count_out);
int  litenpu_monitor_open(const char *uri, litenpu_monitor_t **mon_out);
void litenpu_monitor_close(litenpu_monitor_t *mon);
int  litenpu_monitor_get_info(litenpu_monitor_t *mon, litenpu_monitor_info_t *info_out);
int  litenpu_monitor_get_hw_info(litenpu_monitor_t *mon, litenpu_hw_info_t *out);
int  litenpu_monitor_query(litenpu_monitor_t *mon, litenpu_monitor_snapshot_t *snapshot_out);
int  litenpu_monitor_query_clients(litenpu_monitor_t *mon,
                                   litenpu_monitor_client_t *clients_out,
                                   uint32_t max_clients, uint32_t *count_out);
```

* `litenpu_monitor_list_devices()` enumerates up to `LITENPU_MONITOR_MAX_DEVICES` (16) NPU class
  devices ascending by `dev_index`; `litenpu_monitor_open()` accepts canonical monitor/openable
  URIs (`npu://`, `npu://N`, BDF, or explicit device suffix), and succeeds even when the kernel
  lacks telemetry ioctls (queries then return `LITENPU_ERR_UNSUPPORTED_OP`).
* `litenpu_monitor_get_info()` returns the cached static `litenpu_monitor_info_t` (geometry,
  memory, bus/BDF, per-lane `pci_link_speed_mts`/`pci_link_width` and max values, all `0` when
  unknown); `litenpu_monitor_get_hw_info()` returns the `litenpu_hw_info_t` cached at open with
  legacy fallback semantics described in §3.3/§3.4.2.
* `litenpu_monitor_query()` fills a zeroed `litenpu_monitor_snapshot_t` (`timestamp_ns`,
  `num_cores`, `bus_type`, memory totals/free/used, cumulative H2C/C2H bytes, job counters,
  `watchdog_resets`, and up to `LITENPU_MONITOR_MAX_CORES` (8) `litenpu_monitor_core_t` entries
  with cumulative `busy_cycles`/`stall_cycles`, `completed_jobs`, active/in-flight/queued
  descriptors, `watchdog_resets`, and `reset_epoch`). The raw per-core busy/stall counters are
  cumulative kernel sampled totals (monotonic `TOTAL_*` when `MONOTONIC_TELEMETRY` is advertised,
  legacy `PERF_*` accumulation otherwise); client `per_core_busy_cycles` are cumulative credits
  from the P1 hot-path watermark. Queries are pure reads with respect to attribution.
* `litenpu_monitor_query_clients()` returns `litenpu_monitor_client_t` rows aggregated by TGID
  across open fds (summed counters/memory/BO counts, `open_fds`, first non-empty `comm` or `"?"`,
  sorted ascending by `pid`); closing fds are omitted. `per_core_busy_cycles[]` is the best-effort
  kernel-attributed cumulative busy total per core; see §3.4.2/§9 for the attribution rules and
  same-core multi-client limitation. `max_clients == 0` with `clients_out == NULL` is the
  count-only query.
* The single-source CLI `software/monitor/litenpu_monitor_main.c` (version `1.1.0`, built as
  `litenpu_monitor` by `deploy/pcie_linux/Makefile` and `deploy/riscv_linux/Makefile` into their
  respective `OUT_DIR`) consumes only these public monitor APIs. It reports headless text,
  interactive TUI, and JSON `schema_version: 2`: `overall_util_pct` is the mean of clamped per-core
  utilization (0..100), `aggregate_util_pct` is the sum of clamped per-core utilization
  (0..`N*100`), `pcie_link_capacity_bytes_per_s` is the raw per-direction line-rate capacity
  `pci_link_speed_mts * 1e6 / 8 * pci_link_width`, `h2c_link_util_pct`/`c2h_link_util_pct` clamp
  each directional percentage to 0..100, and legacy `pcie_link_util_pct = max(h2c, c2h)`.
  `clock_warning` (`!clk`) is a non-sticky current-sample diagnostic when raw utilization exceeds
  100%, separate from `npu_hz_estimated`/`(assumed)`/`npu_hz_source:"assumed"`, which mark the
  100 MHz fallback used when a device has neither an explicit `--npu-hz`/valid `LITENPU_NPU_HZ`
  override nor a valid hardware-info clock.
  Baseline resets require a real cumulative counter decrease (or invalid timebase/core count);
  `reset_epoch`/`watchdog_resets` changes alone do not reset utilization baselines.
  **P2 clock resolution:** each device resolves its clock independently with priority
  `--npu-hz` (`"cli"`) > valid `LITENPU_NPU_HZ` (`"env"`) > `litenpu_monitor_get_hw_info()`
  (`"hw-info"`, requiring `LITENPU_HW_INFO_FLAG_CLOCKS_VALID` and `npu_clk_hz > 0`) >
  assumed 100 MHz (`"assumed"`, `npu_hz_estimated: true`, per-device stderr warning at open).
  `cli`/`env` overrides apply to all devices; without an override, mixed-clock multi-device
  systems use each device's own `hw-info` clock, and missing/legacy/local/mock hardware-info
  clocks fall back per device (cached `litenpu_monitor_get_hw_info()` errors are tolerated as an
  all-zero record). Headless text prints a per-device clock/source line; the TUI header shows the
  selected device's clock/source and `assumed`/`!clk` indicators.
  JSON `schema_version: 2` stays unchanged and additive: each device object carries `npu_hz`,
  `npu_hz_estimated`, and `npu_hz_source` (`"cli"|"env"|"hw-info"|"assumed"`), while top-level
  `npu_hz`/`npu_hz_estimated` mirror the first device for compatibility and are not authoritative
  for other devices. Full CLI, TUI, JSON schema, and limitation documentation:
  [`software/monitor/README.md`](../software/monitor/README.md).

---

## 4. Device URIs and Backend Behaviour

Scheme matching is case-insensitive and happens before backend open
(`driver/common/litenpu_bo.c:195-229`).

| Scheme | Backend file | Path/transport | DMA + inference | Notes |
|---|---|---|---|---|
| `npu://` | `driver/backends/backend_npu_dev.c` | NPU character devices via `litenpu_npu.ko` ioctl + mmap + poll | **Yes** — the sole Linux production deployment path | Kernel-arbitrated BOs, MSI completion, multi-process isolation. |
| `mock://` | `driver/backends/backend_mock.c` (+`mock_tile_exec.c`) | Host memory, bit-exact tile emulation | Yes (software) | Host test/benchmark-only and build-time opt-in via `LITENPU_ENABLE_MOCK_BACKEND=1` (excluded from the default production library); supports fault injection via internal API. |
| `baremetal://` | `driver/backends/backend_baremetal.c` | `<generated/csr.h>` MMIO | Yes | Canonical bare-metal scheme; authority part of the URI is ignored; configure via `backend_cfg` (`litenpu_baremetal_cfg_t`). |

Only these canonical schemes are registered; the Phase 3B clean build removed the former URI aliases.

### 4.1 `npu://`

| URI | Resolution |
|---|---|
| `npu://`, `npu://npu`, `npu://0` | default NPU character device, then indexed device nodes `0..15` (bare-default fallback only) |
| `npu://N` (`npu://npuN`) | indexed NPU character device `N`, `N` in `0..15`; **no** fallback → `LITENPU_ERR_NOT_FOUND` |
| `npu://` with explicit device-node URI suffix | explicit device node path |
| `npu://0000:1f:00.0`, `npu://1f:00.0`, `npu://bdf=1f:00.0`, `npu://?bdf=0000:1f:00.0` | matched against the kernel NPU sysfs class device symlinks |

Query/authority parsing: `driver/backends/backend_npu_dev.c:420-520`; `bdf` normalisation uses
`litenpu_linux_normalize_bdf()`. Multiple class entries for the same BDF resolve to the
lexicographically smallest name (`:350-381`).

### 4.2 Removed Linux bring-up schemes

The former Linux bring-up backends and their source files were removed in Phase 1 (ADR-0004);
`litenpu_open_uri()` resolves those removed schemes cleanly to `LITENPU_ERR_NOT_FOUND`. Use `npu://`
over `litenpu_npu.ko` for both RISC-V Linux and PCIe-host deployments.

### 4.3 `mock://`

`mock://` is a host test/benchmark-only opt-in backend: its sources are compiled only when
`driver/Makefile` is invoked with `LITENPU_ENABLE_MOCK_BACKEND=1` (or tests compile
`backend_mock.c`/`mock_tile_exec.c` directly). It is not part of the default production library.
`mock://` or `mock://N` (`N` = 1..8 cores). Query knobs (`driver/backends/backend_mock.c:172-315`):
`cores`, `base` (device base address), `vram`, `onchip_kb`, `device_local`/`mem_local`, `features`,
`dtypes`, `dma_phys_offset`, `phys_addr_bits`, `info_flags`, `npu_clk_hz`, `sys_clk_hz`,
`hw_config_id`, `legacy_info` (`legacy_info=1` zeros the entire `0xDC..0xF8` INFO/telemetry CSR
block and flag-gated mock caps/CSR values; `info_flags` gates mock clock/config/telemetry reads).
Unknown keys or malformed values return `LITENPU_ERR_INVALID_ARG`, and the whole URI is rejected if
it does not start with `mock:`.

Defaults (`driver/common/litenpu_internal.h:1025-1085`): 1 core, base `0x1000_0000`, 4 GiB VRAM, 64 KiB
on-chip, `feature_mask = LITENPU_FEAT_FULL`, `tile = 16×16×16`, `simd_k = lanes_n = 8`, `dma_bytes = 16`,
48 address bits.

### 4.4 `baremetal://`

The URI authority is ignored (`driver/backends/backend_baremetal.c:164-171`); everything is
configured through `litenpu_device_cfg_t.backend_cfg` = `litenpu_baremetal_cfg_t`
(`driver/include/internal/litenpu_baremetal.h:21-29`):

| Field | Meaning |
|---|---|
| `arena_base`, `arena_bytes` | Optional static DDR arena (`NULL`/`0` = auto: high DRAM when `MAIN_RAM_SIZE >= 4 MiB`, else a 256 KiB `.bss` arena) |
| `num_cores`, `csr_bases[8]` | Override the auto-discovered core count / CSR banks |
| `dma_phys_offset`, `use_custom_dma_offset` | Override the CPU→DMA base translation derived from `MAIN_RAM_BASE` |
| `clock_hz` | Timer/CPU clock (`0` = `CONFIG_CLOCK_FREQUENCY`, else 100 MHz) |

The backend auto-discovers CSR banks from `<generated/csr.h>` and uses a zero-malloc 64-byte
coalescing arena (`driver/backends/backend_baremetal.c:1-10,174-230`). Opening twice returns
`LITENPU_ERR_BUSY` (one global context). ISR users must forward completion by calling
`litenpu_bm_notify_irq(core_mask)` when `IRQ_STATUS` fires (`litenpu_baremetal.h:33-35`).

---

## 5. Package Binary ABI Guarantees

> **Package ABI/contract note (current tree):** package ABI remains v6-only and the 64B `HWTileDesc` wire layout is unchanged; the generated contract enforces generator structural invariants and dynamic capability feature bits from `spec/plan_contract.json` (hardcoded `_HWD_FEATURE_NAMES` removed; `align_semantics: metadata_only`; generated `compiler/_hw_desc_contract_gen.py` and `driver/include/internal/litenpu_hw_desc_contract_gen.h` refreshed; `--check` OK). `compiler/plan_emitter.py` runs a final full-config `evaluate_descriptor(..., check_config=True)` self-check over every emitted template (raising `EMITTED_DESCRIPTOR_CONTRACT` on failure) with emitted bytes unchanged. Production model load uses loader Option A context/full-config validation; structural-only validation is selected by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`. Kernel `driver/kernel/core/npu_graph.c` uses the generated table-driven full-config evaluator (no handwritten per-op branch; `_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty), UAPI ABI is v3 with graph-create v2 structural relocs/address-free binding, `NPU_BATCH_SPREAD` is removed/reserved-rejected and `GROUP_WAIT` maps to `NPU_BATCH_GROUP_FENCE`. `software/` and the test golden corpus are unchanged; read-only boot-ROM parity tests cover enum/constant/packer equality.

> **Phase 5 historical runtime note (committed at `0e4b5da`; independently verified PASS — `V-STATIC-P5`
> `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`):** the C runtime includes the production serial `ExecutionPlan`
> executor, serial runner (sync/async/batch/baking/static descriptors), `litenpu_context_*`
> context API, workspace admission/isolation over shared immutable model-owned BOs, exact
> workspace range sync, fused input layout+quantization staging, and scheduler/BO pin/cancel/
> reset wiring. The former Phase 4 behavior (all public execution APIs returning `-9`) is
> historical; `-9` is only for genuinely unsupported features/capability gates (for example
> `tile_loop.pipe_depth > 0`, `COMPACT_ROWS`, reserved/removed `SPREAD` bit, non-pure-HW direct runner async), while
> `BAD_ABI`/`HW_CAPS_MISMATCH`/`BAD_PLAN` deterministic rejects remain. `test_plan_executor_serial.py`
> covers both the Phase 4 minimal loader/CommandRing probe and the Phase 5 production
> serial executor/runner proof; Phase 5 local implementation/fix logs remain under
> `build/refactor/P5/` as implementation evidence.

> **Phase 4 historical baseline (verified at Phase 4 exit; retained for record):** package ABI is
> **v6-only** (`LITENPU_PKG_ABI_VERSION=6`; no `PKG_ABI_VERSION_MIN`). Exactly one immutable
> `ExecutionPlan` is carried in a versioned section directory/TLV; v4/v5/unknown/future versions
> are rejected before payload parsing with deterministic `LITENPU_ERR_BAD_ABI`. The v5 64-byte
> `litenpu_pkg_header_t`/`litenpu_layer_desc_t` table/IO-binding trailer/input-prepack
> `litenpu_pkg_io_binding_t`/`litenpu_pkg_layout64()` acceptance readers and `serialize_package`
> are removed; only clean-reject negative tests for old-version/corrupt blobs remain (no v4/v5
> acceptance fixtures). Later-phase changes are not covered by the Phase 4 verification.
> This section documents the current v6 schema; see `spec/plan_contract.json` and
> `driver/include/internal/litenpu_plan.h` for exact wire fields.

v6 package shape (`driver/include/internal/litenpu_plan.h` / `litenpu_reloc.h` /
`litenpu_plan_loader.h`; constants mirrored in `software/include/litenpu_abi.h`):

- **Header**: 128-byte `lp_pkg_v6_header_t` (`magic=0x4E4E584C`, `abi_version=6`,
  `header_size=128`, `total_size`, flags, `hw_geometry` 40-byte struct with FNV-1a64 covering
  hash, `required_features`, section directory offset/count, reserved-zero bytes). Little-endian
  fixed-width structs, `_Static_assert`/`offsetof` checked.
- **Section directory**: 32-byte entries (`section_id`, flags, alignment, offset, size, reserved;
  CRC32/FNV-1a64 per section) for known sections `EXEC_PLAN(1)`, `TENSORS(2)`, `STEPS(3)`,
  `BUFFERS(4)`, `TEMPLATES(5)`, `RELOCS(6)`, `NAMES(7)`, `CONSTANTS(8)`; `PLAN_DIRECTORY`
  range `0xFF00..0xFFFF` reserved but not implemented; unknown/duplicate/overlapping/out-of-bounds
  sections reject `BAD_PACKAGE`; plan cardinality requires exactly one `EXEC_PLAN`
  (`LITENPU_ERR_PLAN_COUNT` for 0/>1).
- **ExecutionPlan (plan schema v1)**: 128-byte plan header + canonical `lp_tensor_desc_t`
  (`RAW`/`PADDED_ROW`/`TILED_BLOCKED`/`ONCHIP`, dims/strides/spans/quant), `lp_buffer_slot_t`,
  closed 9-kind `lp_step_kind_t` with `engine_id` resource class, `waits_on[]`/`access[]`,
  `tile_loop{tile_count, pipe_depth, stages[]}` (`pipe_depth > 0` deterministically rejected
  `LITENPU_ERR_UNSUPPORTED_OP` on ABI v3; schema violations `BAD_PLAN`), real 64-byte
  `HWTileDesc` templates with `lp_reloc_t` width32 offsets and width64 `OP_SET_BASE` base-binding
  pseudo-descriptors, `NAMES` and `source_op_index` back-references.
- **LCP2 `CONSTANTS`**: 64-byte LCP2 header (magic `"LCP2"`, version 2, relative region
  offsets/sizes) + 64-byte-aligned regions: `weights`, `epilogue`, `params` (32B
  `ComputePayload` + 128B `GemmParams`), `aux` (float scales/zps), 128-byte `LOP1` `OpRecord`
  records in step order, and 64-byte `V6IoRecord` I/O records (direction/dtype/zp/ndim/
  arena_offset/byte_size/row_stride/scale/shape/name/layout/prepack_kind/prepack_pad_value/
  prepack_flags; v6 prepack kind `0=NONE`, `1=CH_PAD_NHWC`; no v5 package trailer).
- **Validation**: bounds/alignment/non-overlap/CRC32/FNV-hash, section sizes, plan/step/template/
  reloc rules, `hw_geometry` field-by-field + `required_features` pairing, LCP2 record/IO
  consistency, loader tensor/quant hardening and admission accounting; malformed sections/
  packages reject `BAD_PACKAGE`/`BAD_PLAN`/`BOUNDS`/`PLAN_COUNT`/`CRC_MISMATCH`/`BAD_ABI`.

Two independent version numbers must not be confused (`software/include/litenpu_abi.h:30-40`):

| Constant | Value | Applies to |
|---|---|---|
| `LITENPU_PKG_ABI_VERSION` | 6 | `.pkg.bin` layout (`lp_pkg_v6_header_t.abi_version`); single accepted version; v4/v5/unknown rejected `LITENPU_ERR_BAD_ABI` |
| `LITENPU_HW_ABI_VERSION` | 3 | Hardware `CAPS0[31:24]` (CSR + `HWTileDesc` layout), frozen RTL contract (`LITENPU_ABI_VERSION` is its legacy CSR/caps alias only) |

Other fixed ABI guarantees: `LITENPU_ALIGN_BYTES` = 64 (packages, arenas, BOs, ring entries),
`LITENPU_PHYS_ADDR_BITS` = 48 default, and `litenpu_hw_tile_desc_t` is exactly 64 bytes
(`software/include/litenpu_hal.h`). The retained production PCIe boot ROM sources live under
`software/pcie_boot_rom/`; removed job-table/serial wire-format definitions are no longer part
of the active ABI.

---

## 6. Minimal Recipes

All commands assume the repository root is the working directory and `source env.sh` has been run, so
`LITENPU_BUILD_DIR` (default `build`) is the only output location.

> **Execution note:** the public API flow in these recipes executes through the production
> serial executor/runner/context path; session/context `run*` APIs are not `-9` placeholders. `-9` remains only for genuinely unsupported features or
> capability gates (for example `tile_loop.pipe_depth > 0`, `COMPACT_ROWS`,
> reserved/removed `LITENPU_BATCH_FLAG_SPREAD` bit, non-pure-HW direct runner async, or
> unsupported layout/dtype cases). Host verification exercises the runtime over opt-in `mock://` plus the canonical
> harness tiers; board/hardware verification is out of scope and not claimed here.

### 6.1 Bare-metal (public API over `baremetal://`)

```c
#include "litenpu.h"

litenpu_device_t     *dev   = NULL;
litenpu_model_t      *model = NULL;
litenpu_session_t    *sess  = NULL;
litenpu_device_cfg_t  dc;
litenpu_model_cfg_t   mc;
litenpu_session_cfg_t sc;
litenpu_io_info_t     in_info, out_info;
litenpu_run_stats_t   st;

litenpu_device_cfg_init_default(&dc);
if (litenpu_open_uri("baremetal://0", &dc, &dev) != LITENPU_OK) { /* POST: report rc */ }

/* Policy first, then load. Package staged in DDR / linked into .rodata. With no host
   allocator the loader never copies the blob, so pkg_blob must stay resident. */
litenpu_model_cfg_init_default(&mc);
mc.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
if (litenpu_model_load_buffer(dev, pkg_blob, pkg_bytes, &mc, &model) != LITENPU_OK) { /* ... */ }

litenpu_model_get_input_info(model, 0u, &in_info);
litenpu_model_get_output_info(model, 0u, &out_info);

litenpu_session_cfg_init_default(&sc);
sc.override_runner_cfg = true;     /* apply the model policy/timeout set above */
if (litenpu_session_create(model, &sc, &sess) != LITENPU_OK) { /* ... */ }

litenpu_tensor_view_t in, out;
litenpu_tensor_view_init(&in);
in.data  = in_buf;                 /* native NHWC bytes, RAW layout */
in.dtype = in_info.dtype;
in.ndim  = in_info.ndim;
litenpu_tensor_view_init(&out);
out.data  = out_buf;
out.dtype = out_info.dtype;
out.ndim  = out_info.ndim;

if (litenpu_session_run(sess, &in, 1u, &out, 1u, &st) != LITENPU_OK) {
    /* litenpu_session_last_error(sess) */
}
```

Build (firmware is produced by the demo target wrapper, which compiles `driver/common` +
`driver/backends/backend_baremetal.c` with the LiteX `generated/` headers):

```sh
./deploy/baremetal/build.sh --target "${TARGET:?Set TARGET to your bare-metal target script, for example targets/rk_xcku5p_litenpu_baremetal.py}" \
    --features CNN --onnx path/to/model_int8_qdq.onnx
openFPGALoader -c "${JTAG_CABLE:?Set JTAG_CABLE to your openFPGALoader cable, for example ft2232}" "${LITENPU_BUILD_DIR:-build}/demo_baremetal/fpga.bit"
litex_term "${UART_PORT:?Set UART_PORT to your serial device path}" --speed "${UART_BAUD:-115200}" \
    --serial-boot --images "${LITENPU_BUILD_DIR:-build}/demo_baremetal/boot.json"
```

The bare-metal demo links only `driver/common` + `driver/backends/backend_baremetal.c` (see
`deploy/baremetal/Makefile`). `deploy/baremetal/main.c` additionally uses the internal, allocator-free
`litenpu_runner_*` API for its zero-copy batch path: `litenpu_runner_create()`,
`litenpu_runner_run()`, `litenpu_runner_run_multi()`, `litenpu_runner_run_batch_bo()`
(`driver/include/internal/litenpu_runner.h:221-340`). Those symbols exist only in
`liblitenpu.a`/firmware builds, never in `liblitenpu.so`.

### 6.2 RISC-V Linux (`npu://`)

```sh
./deploy/riscv_linux/build.sh --target "${TARGET:?Set TARGET to your RISC-V Linux target script, for example targets/rk_xcku5p_litenpu_riscv_linux.py}" \
    --features CNN --num-cores 1 --onnx path/to/model_int8_qdq.onnx
openFPGALoader -c "${JTAG_CABLE:?Set JTAG_CABLE to your openFPGALoader cable, for example ft2232}" "${LITENPU_BUILD_DIR:-build}/demo_riscv_linux/fpga.bit"
litex_term "${UART_PORT:?Set UART_PORT to your serial device path}" --speed "${UART_BAUD:-115200}" \
    --serial-boot --images "${LITENPU_BUILD_DIR:-build}/demo_riscv_linux/boot.json"
```

At the on-board shell (stage the model in the image and point `MODEL_PATH` at it):

```sh
litenpu_demo --uri npu://                 # zero-copy BO path, IRQs enabled
litenpu_demo --uri npu:// --user-buf      # plain heap buffers, runtime stages/syncs
litenpu_demo --uri npu:// --async --batch 4
litenpu_diag --uri npu://
```

Programmatic shape (same flow as the bare-metal snippet, with `dc`/`mc`/`sc` initialized the same
way; on Linux the file loader is available, so no package staging buffer is needed):

```c
litenpu_open_uri("npu://", &dc, &dev);   /* backends auto-register on open */
const char *model_path = getenv("MODEL_PATH");   /* image path chosen by the integrator */
litenpu_model_load_file(dev, model_path, &mc, &model);
litenpu_session_create(model, &sc, &sess);
/* litenpu_bo_alloc(dev, LITENPU_BO_INPUT, bytes, &bo);
   view.bo = bo; view.bo_offset = 0; view.data = litenpu_bo_host_ptr(bo);   */
```

Cross-building the library for the board (illustrative variables, no fixed paths):

```sh
make -C driver OUT_DIR="${LITENPU_BUILD_DIR:-build}/rv32_drv" \
     CC="${CROSS_CC:?Set CROSS_CC to your cross compiler, for example riscv64-unknown-elf-gcc}" \
     AR="${CROSS_AR:?Set CROSS_AR to your cross archiver, for example riscv64-unknown-elf-ar}" all ort_plugin
```

### 6.3 PCIe Linux host

```sh
# 1. Gateware (skip if you already have a SoC directory)
python3 "${TARGET:?Set TARGET to your PCIe target script, for example targets/rk_xcku5p_litenpu_pcie.py}" --build \
    --output-dir "${LITENPU_BUILD_DIR:-build}/pcie_soc"

# 2. Kernel module + userspace
./deploy/pcie_linux/build.sh --reuse-soc-dir "${LITENPU_BUILD_DIR:-build}/pcie_soc"
sudo insmod "${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/litenpu_npu.ko"

# 3. Enumerate, self-test, run
"${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/litenpu_diag" --list
"${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/litenpu_diag" --uri npu://0
"${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/litenpu_post" --uri npu://0 --post-dir "${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/post"
"${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/litenpu_demo" --uri npu://0 \
    --pkg "${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/models/model.pkg.bin" \
    --samples "${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/models/samples.bin" \
    --zero-copy --async --group-wait --batch 4 --iters 50
```

Concurrent / async requests in C use one context per infer-request (a single context or
session returns `LITENPU_ERR_BUSY` for overlapping submits):

```c
litenpu_context_t     *ctx[4];
litenpu_async_handle_t h[4];
for (unsigned i = 0; i < 4u; ++i)
    litenpu_model_create_context(model, NULL, &ctx[i]);
for (unsigned i = 0; i < 4u; ++i)
    litenpu_context_run_async(ctx[i], &in[i], num_in, &out[i], num_out, &h[i]);
for (unsigned i = 0; i < 4u; ++i)
    while (litenpu_context_poll(ctx[i], h[i]) == LITENPU_POLL_PENDING) { /* backoff */ }
for (unsigned i = 0; i < 4u; ++i)
    litenpu_context_wait(ctx[i], h[i], 0u, &stats[i]);
for (unsigned i = 0; i < 4u; ++i)
    litenpu_context_destroy(ctx[i]);
```

---

## 7. Framework Adapters

Both runtime adapters are thin over the public `litenpu.h` API only
(no internal headers/CSR/ioctl/UAPI access, no `litenpu_session_*` or `litenpu_delegate_*` calls)
and convert framework-owned tensors into `litenpu_tensor_view_t` with per-tensor layout selection
derived from the public `litenpu_io_info_t` metadata (logical shape/layout, storage dtype,
`byte_size`, `row_stride_bytes`, `prepack_kind`) plus framework dtype/shape/strides. Both adapters
share the single header-only pure C99/C++17 helper definitions in
`adapters/common/litenpu_adapter_io.h` (public `litenpu.h`/standard C headers only: element byte
widths, RAW shape/stride/prepack validation, unified framework-dense vs explicit-stride
view-layout selection, and the canonical `npu://`, `baremetal://` probe list). Contiguous
quantized/int framework tensors already in the package RAW storage shape (INT8/UINT8 NHWC for NCHW
models, NLC for NCL models, row-major for RAW bindings; prepack inputs included), or
logical-shaped tensors whose explicit ET strides already describe the dense RAW physical order
(e.g. channels-last NCHW/NCL INT8/UINT8), select `LITENPU_IO_LAYOUT_RAW` and pass through without
layout/quant staging. ET channels-last FP32 remaps keep the remapped raw shape with zero strides
but emit `LITENPU_IO_LAYOUT_NHWC` (including symmetric NCHW/NCL shapes where raw shape equals the
model logical shape) so the runtime suppresses legacy logical-shape auto-transposition and still
quantises/dequantises linearly over the dense channels-last bytes; ORT has no framework strides
and keeps symmetric logical-shaped FP32 tensors on `LITENPU_IO_LAYOUT_LOGICAL`. Logical-shaped
dense-logical NCHW/NCL tensors, logical FP32 boundary tensors, and non-contiguous/strided tensors
keep `LITENPU_IO_LAYOUT_LOGICAL`, enabling transparent FP32→INT8/UINT8 quantisation and
`NCHW↔NHWC` / `NCL↔NLC` transposition at the runtime user-tensor boundary
(`litenpu_exec_io.c`). Symmetric logical/RAW shapes with dense logical strides retain legacy
`LOGICAL` behavior rather than guessing. Standalone C/ET tensor-view APIs forward caller views
unchanged (including `RAW`/`NCHW`/`NCL`/`NHWC`/`LOGICAL` and BO-backed views); ORT/ET framework
wrappers still pass host views without BOs.
Both adapters own one immutable shared `litenpu_model_t` and use `litenpu_context_t` as the
concurrency unit (no per-execute session or context creation, no adapter per-execute heap
allocation).

### 7.1 ONNX Runtime (`liblitenpu_ort.so`)

| Item | Value |
|---|---|
| Custom op domain / name | `com.litenpu` / `LiteNPUSubgraph` (`adapters/onnxruntime/litenpu_ort_custom_op.h:32-33`) |
| Registration entry point | `OrtStatus *RegisterCustomOps(OrtSessionOptions *, const OrtApiBase *)` |
| Direct C kernel API | `litenpu_ort_custom_op_create/compute/destroy/last_error/num_inputs/num_outputs/idle_slots`, additive `litenpu_ort_custom_op_compute_batch()` (`litenpu_context_run_batch()` forwarding), `litenpu_ort_get_custom_op_descriptor()` |
| Node attributes | `device_uri` (overrides `LITENPU_DEVICE_URI`), `fallback_policy` (`disabled` default, `auto_cpu`/`auto`, `force_cpu`; propagated to both model and context cfg; deterministic `LITENPU_ERR_HW_CAPS_MISMATCH` for disabled packages with genuine CPU-fallback layers) |
| Context/threading model | One immutable shared `litenpu_model_t`; lazy mutex-protected pool of per-request `litenpu_context_t` slots (one context per active infer-request; sequential calls reuse the first free slot; retained idle slots bounded by `LITENPU_ORT_MAX_IDLE_SLOTS = 4` with excess trimmed on return with waiter wakeup and observable via `litenpu_ort_custom_op_idle_slots()`; mutex never held across execute; already-admitted active computes/pending trims are drained on destroy, callers must quiesce new calls first) |
| IO view buffers | Fixed stack view arrays (`LITENPU_ORT_STACK_IO = 16`) and slot-owned reusable arrays allocated only at slot setup when IO arity exceeds 16; no per-execute `calloc`/`free` |
| Error accessor | `litenpu_ort_custom_op_last_error()` returns a per-thread snapshot copied under the kernel mutex (valid until the next call on that thread); early `KernelContext` API/NULL-context count errors and all compute failures record `last_error`, cleared on the next successful return |
| Python partitioner | `adapters/onnxruntime/ep_partitioner.py` → `partition_onnx_for_litenpu(model, hw_config, fallback_policy="disabled", min_nodes=1, device_uri=None)` |
| Host runners | `ort_plugin_runner_c` (no ORT SDK needed) and `ort_runner` (needs the ORT C++ SDK) |
| Domain lifetime | `litenpu_ort_custom_op_release_domains()`; the plugin is linked `-z nodelete` |

Device resolution order inside the plugin: explicit `device_uri` → `LITENPU_DEVICE_URI` →
`npu://`, `baremetal://` → `mock://` only with `LITENPU_ALLOW_MOCK_FALLBACK=1` in a test build
compiled with `LITENPU_ENABLE_MOCK_BACKEND=1`
(see `open_ort_device` in `adapters/onnxruntime/litenpu_ort_custom_op.c`). Unsupported operators are
left as ordinary ORT nodes on the CPU execution provider.

### 7.2 ExecuTorch (`liblitenpu_et.a`)

| Item | Value |
|---|---|
| C++ backend | `litenpu::executorch::LiteNPUBackend` (`init`/`execute`/`destroy`/`last_error`/`num_inputs`/`num_outputs`) |
| ExecuTorch `BackendInterface` | `litenpu::executorch::LiteNPUETBackend`, registered by `litenpu_et_register_backend()` when built against ExecuTorch headers (`EXECUTORCH_HEADER_AVAILABLE`) |
| Delegate payload | 16-byte `ETLT` header + `.pkg.bin`: `magic 0x544C5445`, `version 1`, `payload_len`, `flags` (bits `[23:16]` = fallback policy) |
| Compile-spec keys | `device_uri`, `fallback_policy`, `timeout_ms`, `enable_hw_baking` (`preferred_core` is accepted but ignored) |
| Context/threading model | One handle-owned device + immutable shared `litenpu_model_t`; primary `litenpu_context_t` created at `init()` for deterministic init-time validation (disabled CPU-fallback rejection, geometry mismatch, workspace admission); each calling thread lazily maps a handle to a private context via a fixed 16-entry POD TLS cache keyed by handle pointer + generation, while the handle retains at most `kMaxRetainedContexts = 8` contexts with token/lease-protected idle reuse and eviction (stale TLS tokens fall back to idle records, never dereference freed records); handle destroy drains/destroys retained contexts; handle mutex guards error/stats/registry only (never held across execute) |
| IO view buffers | Fixed stack arrays `kMaxIoViews = 16` per side (32 total in the ET wrapper); models with >16 IO use context-owned `in_views`/`out_views` arrays allocated once at context setup (primary + lazy per-thread contexts) and reused across executes; the earlier separate `et_views` scratch array is removed, so only the context-owned view buffers exist; no arbitrary 16-IO cap and no per-execute heap allocation |
| Added context helpers | Standalone `execute_async` (args-span and split inputs/outputs), `poll`/`wait`/`cancel`, `execute_batch` (public `litenpu_batch_item_t`); async handle belongs to the calling thread's context. Each context record tracks the active async handle id (`active_async_handle_id`) and keeps async eviction protection until that matching request reaches a terminal outcome; wrong/stale-handle `poll`/`wait`/`cancel` (`JOB_NOT_FOUND`/`BUSY`) never clear protection, and timeout keeps it active. A wrong-thread `poll`/`wait`/`cancel` must acquire a context first and, when all `kMaxRetainedContexts = 8` records are async-protected, may return deterministic `LITENPU_ERR_POOL_EXHAUSTED` before reaching context-local `JOB_NOT_FOUND` without clearing protection. Handle `last_error()` returns a per-thread mutex-protected snapshot; wrapper early argument/tensor errors record `last_error` and success clears it. Retained context pool is hard-bounded to `kMaxRetainedContexts = 8`; when all records are protected, >8 active callers fail deterministically with `LITENPU_ERR_POOL_EXHAUSTED` |
| AOT export | `adapters/executorch/aot_partitioner.py`: `LiteNPUPartitioner`, `export_to_litenpu_pte(...)`, `compile_subgraph_to_delegate_blob`, `unpack_delegate_blob` |
| Runtime build | `adapters/executorch/build_et_runtime.sh --arch {x86_64,rv32ima} --driver-dir ... --output-dir ...` |

Both adapters share one public-API execution path: framework tensors → `litenpu_tensor_view_t`
(dtype mapping, adaptive `RAW`/`LOGICAL` layout selection from cached public model IO metadata,
`scale`/`zero_point`; ET standalone API also forwards caller `RAW`/BO-backed views) →
`litenpu_context_run[_async|_batch]()`; outputs are dequantised/re-laid-out at the runtime boundary
on the way back when the framework tensor is logical-shaped or FP32. ORT `KernelComputeV2`
requests outputs in the package logical ONNX shape (so those output views remain `LOGICAL`), while
the ET framework wrapper selects RAW vs LOGICAL per caller ET tensor dtype/shape/strides for both
inputs and outputs. Both load/inspect v6 packages through public model APIs,
propagate `fallback_policy` explicitly to model and context configuration, and add public
model-load/context-create diagnostics to adapter init errors. `disabled` rejects packages with
genuine CPU-fallback layers deterministically (`LITENPU_ERR_HW_CAPS_MISMATCH`; ET maps to
`DelegateInvalidCompatibility`), `auto_cpu` executes compiler-selected CPU-fallback layers with a
one-time ET stderr diagnostic, and neither adapter silently runs a whole graph on CPU. The
operator capability metadata is single-sourced in `spec/ops.json` (part of the 11 generated contract artifacts, `GENERATED_RELS=11`, including `compiler/_op_registry_gen.py`, `driver/include/internal/litenpu_op_registry_gen.h`, `adapters/onnxruntime/_ep_context_gen.py`, and adapter-local `adapters/onnxruntime/_ep_context_gen.h`) and queried through thin pure-query `compiler/operators.py` (P8.S7; 32 canonical ops/33 `OpType.__members__` with `SOFTMAX -> SOFTMAX_FP32`, 86 detailed ONNX ops with `DequantizeLinear` the sole `dispatch=false`/`dispatch_note` prepass/constant-expression exception, not a handler); the zero-baseline `operator_metadata_manual_mirror` guard (`OPERATOR_METADATA_RULES`, exact 7 `OPERATOR_METADATA_EXEMPT_SYMBOLS`, spec-derived `BOUNDARY_PASS_LAYER_OPS` not exempt, descriptor aliases `LITENPU_HW_REGS_DESC_OPCODE_ALIASES` = `SET_BASE`/`NOP_FENCE`; `operator_metadata_manual_mirror_findings=0` 15-key active set from P8.S8) enforces this split; `compiler/capabilities.py` derives `ONNX_OP_CAPABILITIES` and the other capability/constraint tables from that generated registry while owning feature predicates/fusion policy (`FallbackPolicy`/`normalize_fallback_policy`, `OnnxFusionContext`/`core_base_fusion_kind`/
`core_base_can_fuse_op`, `onnx_node_partition_decision`, `onnx_op_dtype_supported`/`onnx_axis_supported`),
and those decisions are shared by ORT `ep_partitioner.py` and ET `aot_partitioner.py`; both partitioners recursively
split clusters around CPU-only/unsupported-attr/compiled-CPU-fallback/compile-error nodes in
`disabled`/`auto_cpu` with deterministic embedded diagnostics (`litenpu.partition.diagnostics`
metadata JSON for ORT, `last_partition_diagnostics` for ET), never silently leaving a whole
cluster/graph on CPU. The former layout-only `COPY_STRIDED` `fallback_policy='disabled'` failure
remains resolved by FALLBACK_CLASSIFY: `litenpu_exec_inspect_plan()` counts `COMPUTE_CPU` steps as
`cpu_fallback_layers` and other non-compute layout mechanics (`COPY_STRIDED`, `PAD_TAIL`,
`TRANSPOSE`, `QUANTIZE`, `DEQUANTIZE`, `SYNC_RANGE`) as `layout_layers`;
`LITENPU_FALLBACK_DISABLED` rejects only genuine CPU-operator fallback and accepts HW +
layout-only plans (layout steps execute in declared order).

**Adapter/consistency evidence and truthful limitations:** `test/test_adapter_io_limits.py`
covers 17-in/17-out ET standalone/wrapper and ORT direct/kernel-pool 0-ULP with zero per-execute
adapter heap allocation and one-time context view allocation; `test/test_partitioner_capability_rules.py`
and `test/test_phase6_three_way_consistency.py` cover capability rules, partitioner parity, and
the A-09 compiler/partitioner/runtime three-way consistency check. Limitations kept explicit:
ORT `OrtCustomOp::KernelComputeV2` is a synchronous callback so no async ORT API is exposed
(additive direct `compute_batch` exercises `litenpu_context_run_batch`); ORT/ET framework wrappers
pass host views without BOs, select RAW only when the framework tensor is contiguous and
raw-shaped (otherwise keeping LOGICAL host views), and ORT `KernelComputeV2` allocates outputs in
the logical ONNX shape; direct zero-copy BO pass-through remains available through the standalone
C/ET tensor-view APIs, and logical/FP32 framework-wrapper paths retain CPU staging copies
(2 staging + 2 runner workspace copies) while raw-quantized pass-through avoids layout/quant
staging; symmetric logical-shaped dense-logical FP32 tensors and ORT symmetric logical==RAW tensors
stay on LOGICAL to avoid ambiguous relabeling while ET channels-last FP32 remaps use the explicit
`LITENPU_IO_LAYOUT_NHWC` marker; ET async handles are context-local (poll/wait/cancel on a
different thread/context returns deterministic context-local job-not-found, or deterministic
`POOL_EXHAUSTED` when all 8 retained records are async-protected, without clearing the owning
context's active async protection, which is only released by a matching terminal outcome or
successful cancel; timeouts keep it protected); the ET TLS cache holds 16 slot mappings per
thread while each handle retains at most `kMaxRetainedContexts = 8` private contexts with
token/lease-protected idle reuse/eviction (TLS cache eviction does not destroy contexts; handle
destroy does); ET wrapper/standalone >16 IO uses context-owned view buffers instead of rejecting
or carving a new arbitrary cap; ET/ORT `last_error()` returns a mutex-protected per-thread
snapshot. Current P1–P10 verification status and commit hashes are summarized in
[`software_stack_cleanup_audit.md`](software_stack_cleanup_audit.md).

---

## 8. Threading, Async, Zero-Copy and Timeouts

### 8.1 Concurrency model

> **Current contract (ADR-0007; implemented in the shared execution core):**
> public execution concurrency unit is `litenpu_context_t` (execution context; internal names
> `runner`/slot only). N contexts on one immutable model are concurrent-safe with isolated
> workspaces and shared immutable model BOs; operations within one context are in-order;
> concurrent submit on the same context (or submit while its async request is in flight) returns
> `LITENPU_ERR_BUSY` before mutation (no silent queue and no implicit lock); there is no explicit
> stream. Thread-safety matrix: device concurrent-safe (device/backend lock), model concurrent
> read-only safe (immutable after load), context NOT thread-safe (one per thread/infer-request),
> BO sync/sync_range/metadata concurrent-safe but host content access requires caller
> synchronization and explicit sync. `litenpu_session_t` is stable 1-context sugar. The ORT adapter owns an immutable shared model plus a mutex-protected pool
> of per-request contexts, and the ET adapter owns an immutable shared model plus handle/thread
> TLS contexts; both execute only via public `litenpu_model_*`/`litenpu_context_*` APIs and never
> create a session per execute or share one context concurrently across threads.

| Scope | Guarantee (current implementation) |
|---|---|
| One context, several threads | **Not thread-safe**: operations must be caller-serialized; concurrent submit/overlapping in-flight submit returns `LITENPU_ERR_BUSY` atomically before device/queue mutation. |
| ORT adapter | Kernel creates one shared immutable model and lazily pools per-request contexts under a mutex held only for checkout/return/shutdown/error; concurrent ORT compute calls run on distinct contexts; first context created at init. |
| ExecuTorch adapter | Handle owns one device + shared immutable model; primary context created at init; per-thread private contexts mapped through a fixed 16-entry POD TLS cache and bounded to `kMaxRetainedContexts = 8` handle-owned records with token/lease-based idle reuse/eviction; handle destroy drains/destroys all records; handle mutex never held across execute. |
| Several contexts, one model | Concurrent-safe: each context owns isolated mutable workspace BOs/staging/in-flight state while sharing immutable model-owned weights/epilogue/constants BOs (no duplicate model BOs). |
| One session, several threads | Session is 1-context/1-runner sugar; `session_cfg.thread_safe` (default true when platform mutex hooks exist) serializes entry points; multiple async slots may be in flight up to the session/runner capacity, while requests beyond that capacity return deterministic `LITENPU_ERR_BUSY`. Use one context per worker for parallel synchronous compute. |
| Several sessions, one device | Independent workspaces/in-flight state; sessions created from the same model share its immutable model BOs. Device lock serializes BO/scheduler metadata and the per-device admission lock serializes model/workspace BO allocation. |
| Several processes | Kernel backend only: per-fd BO isolation, `per_fd_quota_bytes` sysfs knob, cleanup on exit/`SIGKILL`. |
| Bare-metal | Single device open (`baremetal://` open returns `LITENPU_ERR_BUSY` if already open); explicit pool/default capacities are configured in `driver/include/internal/litenpu_runtime_config.h` and owned by `driver/common/litenpu_pool.c` (hosted defaults 4 devices / 4 models / 4 sessions / 4 delegates / 4 contexts / 4 runners; bare-metal profile 1 device / 2 models / 4 sessions / 1 delegate / 4 contexts / 4 runners, async slots 2 per session on bare-metal profile vs 4 without a host allocator and 8 with one). No implicit eviction: admission failures return deterministic errors with rollback. |

### 8.1.1 Bare-metal static capacity formula and worst-case worksheet (Phase 5)

> **Capacity worksheet (current-tree remeasurement).** Derived from
> `driver/common/` (`litenpu_internal.h`, `litenpu_pool.c`, `litenpu_bo.c`, `litenpu_context.c`,
> `litenpu_exec_core.c`, `litenpu_exec_io.c`, `litenpu_exec_shape_cache.c`,
> `litenpu_exec_async.c`, `litenpu_exec_error.c`, `litenpu_runner.c`, `litenpu_runner_io.c`,
> `litenpu_runner_templates.c`, `litenpu_runner_kg.c`, `litenpu_runner_async.c`,
> `litenpu_runner_rows.c`, `litenpu_session.c`,
> `litenpu_model.c`, `litenpu_plan_loader.c`, `litenpu_runtime.c`) and `driver/include/internal/` (`litenpu_runtime_config.h`,
> `litenpu_pool.h`/`litenpu_pool_impl.h`, `litenpu_cmd_builder.h`, `litenpu_runtime.h`,
> `litenpu_runner.h`, `litenpu_runner_internal.h`, `litenpu_runner_private.h`, `litenpu_plan_loader.h`) plus
> `compiler/{layout_normalize.py,plan_builder.py,plan_emitter.py}`; current-tree size/symbol
> probes are under `build/refactor/P5/FIX_M02_DOCS/capacity/` (earlier Phase 5 worksheet under
> `build/refactor/P5/FORMULA/`). Numbers below are the default `LITENPU_PROFILE_BAREMETAL=1` host
> C99 (LP64) compile; RV32 ILP32 sizes differ with pointer width (`litenpu_pool.o` `.bss`
> `613,072 B` on RV32 vs `618,376 B` LP64 totals below; post-P4.S1 remeasurement uses
> `sizeof(litenpu_bo_t) = 88 B` LP64 / `80 B` RV32; post-P4.S3 remeasurement:
> `sizeof(litenpu_rt_workspace_t) = 1,200 B` LP64 / `1,168 B` RV32,
> `sizeof(litenpu_rt_sync_state_t) = 5,024 B` LP64 / `4,768 B` RV32,
> post-P5.S4 remeasurement: `sizeof(struct litenpu_runner) = 13,704 B` LP64 / `12,368 B` RV32
> after removing the unused internal `load_diag` copy; P7.S1 remeasurement:
> `sizeof(struct litenpu_runner) = 13,720 B` LP64 / `12,376 B` RV32 (+16/+8 B for the embedded
> `litenpu_cmd_graph_t` canonical raw-UAPI-reloc fields; the 13,824 B runner pool slot span and
> all static pool totals below are unchanged).

`PAD64(x) = (x + 63) & ~63` (`LITENPU_ALIGN_BYTES = 64`).

**Static pool budget.** Scheduler-scope formula (16 KiB hard budget):
`S_sched = N_dev * sizeof(litenpu_device_t) + N_dev * BO_SLOTS * sizeof(litenpu_bo_t) + N_dev * JOB_SLOTS * sizeof(litenpu_sched_job_slot_t)`.
Bare-metal defaults are `N_dev = 1`, `BO_SLOTS = 64`, `JOB_SLOTS = 32`; measured current sizes
are `sizeof(litenpu_device_t) = 9,184` (includes embedded pin-set table `64 * 8 * 8 = 4,096 B`,
deferred queue `4 * 168 = 672 B`, and pool pointer/slot metadata; `LITENPU_DEFERRED_DESC_CAP = 0`
adds `0 B`), `sizeof(litenpu_bo_t) = 88`, `sizeof(litenpu_sched_job_slot_t) = 48`:
`9,184 + 64 * 88 + 32 * 48 = 16,352 B <= 16,384 B` (32 B margin).

Other bare-metal static pools (`driver/common` `.bss`, LP64 defaults; all built-in fallback
backing is owned by `driver/common/litenpu_pool.c` through the explicit default
`litenpu_pool_policy_t`/`litenpu_pool_t` — business modules carry no mutable `g_static_*` arrays;
callers may supply explicit `litenpu_pool_policy_t` regions or `litenpu_pool_ops_t` callbacks via
`litenpu_open_*_pool()`):
- Device `1 * 9,184 = 9,184 B`; BO metadata `1 * 64 * 88 = 5,632 B`; job/fence
  `1 * 32 * 48 = 1,536 B`; delegates `1 * 64 = 64 B`.
- Models `2 * 3,840 = 7,680 B` (pool slot span `LITENPU_POOL_MODEL_SLOT_BYTES = 3,840`; actual
  `sizeof(litenpu_model_t) = 3,800 B` embeds `litenpu_rt_model_t` 3,736 B including 16 static IO
  records, 16 static slot metadata records, admission free-byte snapshot, and the optional shared
  baked-template pointer/slot).
- Sessions `4 * 18,432 = 73,728 B` on the bare-metal profile (`LITENPU_POOL_SESSION_SLOT_BYTES =
  18,432`; the public `struct litenpu_session` handle is `{core, owns_heap_struct, static_slot}` =
  16 B, while the co-allocated execution-core block carries `shape_cache[8]` and
  `static_async_slots[2]` in the same session slot; async-slot capacity is 2 bare-metal / 4
  without host allocator / 8 with host allocator; hosted default profile keeps the 32,832 B slot
  span for 4-static-async sessions).
  Split execution-core owner state (P5.S2 measured LP64 host-compile / LP64 bare-metal / RV32
  bare-metal): `sizeof(struct litenpu_exec_core)` is 360 / 360 / 272 B; the no-host session
  block is 32,712 / 17,720 / 15,192 B and the context-path core block is 32,688 / 17,696 /
  15,176 B, all within the 32,832 / 18,432 / 18,432 B session slot spans; the context block is
  4,720 / 4,720 / 4,688 B within 5,184 B (the pre-split context block size is preserved for
  host-allocation diagnostics), all compile-time/runtime checked. Carved owner states are
  `exec_io` 64 / 64 / 40 B, shape-cache 1,608 / 1,608 / 1,416 B, async 1,368 / 760 / 608 B,
  and error 516 / 516 / 516 B. Host-alloc sessions measure 3,944 B LP64 host-compile header+core
  (3,920 B context-path core block) and 3,312 B LP64 bare-metal-layout core block (3,336 B
  header+core), plus a separate 59,968 B async slot+tracking block (8 slots) instead of the
  static tracking slice.
- Contexts `4 * 5,184 = 20,736 B` (pool slot span `LITENPU_POOL_CONTEXT_SLOT_BYTES = 5,184`);
  runners `4 * 13,824 = 55,296 B` (pool slot span `LITENPU_POOL_RUNNER_SLOT_BYTES = 13,824`;
  LP64 `sizeof(struct litenpu_runner) = 13,720 B`, RV32 `12,376 B` (post-P5.S4: 13,704 / 12,368 B;
  +16/+8 B embedded canonical raw UAPI reloc fields); each embeds
  `litenpu_rt_workspace_t` (`1,200 B` LP64 / `1,168 B` RV32), its linked
  `litenpu_rt_sync_state_t` sync sidecar storage (`5,024 B` LP64 / `4,768 B` RV32; linked by
  `ws.sync_state`; hosted `litenpu_rt_workspace_create()` allocates workspace + sidecar in one
  host block), and per-runner caches/state/binding-snapshot tracker). The no-host static profile now
  supports `LITENPU_RUNNER_STATIC_MAX_SLOTS = 4` concurrent runners/contexts/sessions matching the
  4-context pool (the next create fails deterministically `LITENPU_ERR_POOL_EXHAUSTED`), enabling
  concurrent dual-core/dual-Tile demo dispatch.
- Model-owned shared baked templates: `2 * 32,768 = 65,536 B` (`LITENPU_POOL_MODEL_TEMPLATES`,
  512 descriptors / 32 KiB per model) hold one immutable relocated template copy per model for
  address-free width-32 plans without ONCHIP slots on the static no-host profile; all contexts of
  that model borrow the same bytes and supply per-context base addresses through scheduler
  bindings (no per-context full template duplication). Models with ONCHIP addresses, width-64 or
  other relocations, templates above 512 descriptors, or no free model-template slot fall back to
  runner-owned descriptor storage: compatible width-32 slices (including demoted-ONCHIP batch4)
  reuse one shared runner baked descriptor copy and graph handle (per-item bindings remain
  distinct; no automatic per-slice copy), while only shifted/mixed shared-root windows use
  independent per-slot stream descriptor slices (subject to the 512-descriptor static runner cap
  unless a caller `static_desc_buf` is supplied). Eligible attach failures (pool claim or relocation apply)
  are recorded in `litenpu_rt_model_t.shared_templates_state` and returned by
  `litenpu_rt_model_attach_shared_templates()` instead of reporting success; relocation-apply
  failure releases any claimed template slot before returning the error, model load itself keeps
  the deterministic per-runner fallback, and per-runner lazy pool-claim failures surface as
  `LITENPU_ERR_POOL_EXHAUSTED` with rollback.
- Plan decode cache: `LITENPU_POOL_MODEL_PLAN_CACHE_SLOT_BYTES = 16,384 B` per model
  (`2 * 16,384 = 32,768 B` pool block) holds the immutable decoded steps/accesses/OpRecords/
  plan-summary cache; plans exceeding 16 KiB or models loaded with a custom pool lacking that
  region deterministically fall back to wire decode (no load failure, cache-attach failure is
  non-fatal).
- Runner descriptor/scratch pools: baked `4 * 512 * 64 = 131,072 B`, stream
  `4 * 512 * 64 = 131,072 B`, scratch `4 * 20,480 = 81,920 B`. Static runner scratch now holds
  only per-runner IO/liveness/template metadata cache and multi-slot async state, laid out by the
  single `litenpu_runner_scratch_layout_calc()` helper (cache + async header + 4 async slot
  states + 16-model-slot slice BO views + 32-IO input/output descriptor areas; all region
  starts absolutely 64-byte aligned for aligned or unaligned scratch bases; LP64 aligned
  `total_bytes` `10,880 B` (1/1/6/4) / `20,288 B` (32/32/16/4), `required_bytes` `11,064 B` /
  `20,472 B`, max unaligned `total_bytes` `10,943 B` / `20,351 B` <= required; RV32 worst-case
  `required_bytes` `15,832 B`; all <= `20,480 B` static scratch budget, compile-time bounded in
  `litenpu_runner_async.c` (assertion `runner_static_scratch_fits_budget`) and exercised by `test_runtime_pool_config.py` test_04/05 including
  unaligned-base helper/fast-path/init parity); relocated templates are never staged at
  `scratch[0]`. Static IO arrays are 16 per
  model/session/context and 32 active I/O per runner. Baking-enabled non-shared static runners
  claim their descriptor block for baked templates and reserve the per-runner stream block lazily
  only if a runtime stream-relocation fallback is actually used (non-baked runners claim the
  stream block at create). Explicit default pool state
  (`litenpu_pool_default_state`: policy/region descriptors + used bitmaps) is `2,152 B`;
  backend/platform registration uses explicit link-time sections rather than a static registry
  array. The aggregate built-in bare-metal pool backing is `618,376 B` (`sizeof` sum including
  pool state, mirrored by compile-time tests with `sizeof(litenpu_pool_t)` and RV32
  `.bss + .data` measurement), compile-time guarded by
  `LITENPU_POOL_STATIC_BUDGET_BYTES = 655,360 B`; RV32 freestanding `litenpu_pool.o` is
  `613,072 B` `.bss` + `2,032 B` `.data` (pool state, `615,104 B` total).
- Separate from these pools: the `baremetal://` backend default arena is a 256 KiB `.bss` arena
  when `MAIN_RAM_SIZE < 4 MiB` (high DRAM otherwise), and per-core CommandRing memory is
  `ring_bytes = 64 * 2^ring_order` allocated from the backend arena or a caller static ring
  (`order` default 10 -> `65,536 B/core`; order 5..16 -> `2 KiB..4 MiB/core`).

**Model / workspace / on-chip admission.**
- Loader required bytes:
  `model_loader_req = sum_{owner in {WEIGHTS, CONSTANT}} (buffer_i.size * buffer_i.copies) + templates_bytes + 16 * reloc_count`
  (`LP_RELOC_BYTES = 16`); checked against `mem_total_bytes` and `mem_free_bytes`, and runtime
  load re-checks the aligned `model_bo_req` under the per-device admission lock.
- Runtime model BO bytes:
  `model_bo_req = sum_{owner in {WEIGHTS, CONSTANT}} PAD64(per_copy_i * copies_i)`, where slot 1
  uses `max(size, LCP2 weights_size)`, slot 2 `max(size, epilogue_size)` and slot 3
  `max(size, constants_bytes)`. The canonical 6-slot compiler plan has 3 model-owned BOs (slots
  1/2/3 in WEIGHTS/LUT/AUX_KV).
- Per-context workspace:
  `workspace_req = sum_{owner not in {WEIGHTS, CONSTANT}} PAD64(size_i * copies_i)`; plan header
  `workspace_bytes` is the raw unpadded sum. The canonical 6-slot plan has 3 workspace BOs
  (slots 0 INPUT, 4 ARENA, 5 OUTPUT); mixed ONCHIP/DDR plans add the slot 6 DDR arena sibling
  (`BUFFER_SLOT_ARENA_DDR`, 4 workspace BOs). Without host allocator, buffer slots are capped at
  `LITENPU_RT_MAX_SLOTS = 16` (`LITENPU_ERR_POOL_EXHAUSTED` with expected/actual otherwise).
- On-chip (per-core `ONCHIP`/space 7) admission, affinity, binding and reclaim:
  - **Mapping:** a plan tensor with `layout_kind == LP_LAYOUT_ONCHIP` marks its spanning buffer
    slot ONCHIP; the single ONCHIP intermediate slot resolves to `SPACE_ONCHIP (7)` (canonical
    slot 4 is no longer unconditionally `ARENA`). Compiler-side slot policy
    (`compiler/passes/arena_plan.py`) commits the highest-traffic pure-HW subset of slot-4 roots
    that fits capacity (excluding non-pure / CPU-fallback roots; pure-HW `TILE_BLOCKED` roots keep
    their tile-blocked `OpRecord.layer_flags`/span semantics with the `ONCHIP` storage-layout kind
    instead of the loader-rejected `TILED_BLOCKED` layout kind); pure all-ONCHIP and all-DDR
    graphs keep the canonical 6-slot plan, while mixed graphs put the ONCHIP subset
    in slot 4 and all remaining arena roots plus host scratch in the optional slot 6
    (`BUFFER_SLOT_ARENA_DDR`, owner `ARENA`, DDR space 2). `compiler/layout_normalize.py`
    final-plan validation rejects any slot mixing ONCHIP/non-ONCHIP layouts, multiple ONCHIP
    slots, or ONCHIP layouts outside slot 4. Slots touched by non-`COMPUTE_HW` CPU/layout steps
    are deterministically demoted to their canonical host-accessible DDR space so CPU and HW
    steps address the same host-mapped BO; pure in-place `FLATTEN_RESHAPE` alias steps are no-ops
    and do not force demotion. Model-owned ONCHIP slots are rejected deterministically at model
    load (`LITENPU_ERR_UNSUPPORTED_OP`, no host mapping for immutable constants). Runtime B-06
    enforces the single-slot-space invariant: mixed ONCHIP+DDR spans in one slot, multiple ONCHIP
    slots, or multiple non-ONCHIP arena slots are rejected deterministically
    (`LITENPU_ERR_UNSUPPORTED_OP`) because the frozen v6 slot table has one binding per slot;
    `test/test_mixed_onchip_slot_fallback.py` and `test/test_onchip_reservation.py` cover mixed
    slot placement, pure all-ONCHIP preservation, and 0-ULP execution.
  - **Requirement/allocation:** `onchip_required_bytes = max(plan.total_onchip_bytes, max ONCHIP
    span end)`; model admission checks the plan total against `caps.onchip_bytes`, and workspace
    init under the per-device admission lock claims an explicit workspace owner token/epoch
    (`litenpu_onchip_owner_claim()`) and allocates ONCHIP-mapped slot BOs on the selected core
    as `OWNER_WORKSPACE` `ACTIVE` roots through internal `litenpu_onchip_alloc_owned()` (plus an
    extra reservation BO when a plan declares `total_onchip_bytes` with no ONCHIP-layout slot);
    public `litenpu_onchip_alloc()` creates caller-owned `OWNER_MANUAL` BOs. Reservations are
    charged cumulatively through the per-core bump arena from `litenpu_onchip_avail_bytes()`; partial failures roll
    back all DDR/ONCHIP BOs and scratch. Exhaustion returns `LITENPU_ERR_ARENA_TOO_SMALL` with
    required/available ONCHIP bytes; public context admission reports `cause = ONCHIP_OOM` with
    `required_onchip_bytes`/`available_onchip_bytes` (reconstructed post-rollback from model slot
    metadata and device availability; exact internal workspace diagnostics are not threaded
    through session/runner creation, so concurrent state changes are not snapshotted).
  - **DDR fallback:** `litenpu_rt_workspace_cfg_t.allow_onchip_ddr_fallback` (runtime workspace
    default `false`; runner/context/session paths enable it for public deployment) lets workspace
    init pick a DDR-capable core and demote planned ONCHIP workspace slots to ARENA when per-core
    ONCHIP capacity is exhausted. `litenpu_rt_workspace_cfg_t.force_ddr_workspace` (set by public
    runner/context/session paths when `fallback_policy == LITENPU_FALLBACK_FORCE_CPU`) instead
    admits plan-declared ONCHIP workspace slots directly as host-visible DDR ARENA up front even
    when per-core ONCHIP capacity is free (no ONCHIP reservation; 0-ULP CPU execution), while
    `AUTO_CPU` preserves ONCHIP placement and only demotes on capacity exhaustion/slice growth
    with `allow_onchip_ddr_fallback` enabled. Fallback records `onchip_fallback_bytes`,
    `onchip_fallback_mask`, `onchip_ddr_fallback`/`onchip_extra_skipped`, and a per-slot fallback
    flag; mixed fallback reuses the slot-6 DDR arena sibling (or a dedicated ARENA subview) while
    strict mode keeps deterministic `ARENA_TOO_SMALL`/`ONCHIP_OOM`. Model slot metadata stays
    ONCHIP while resolved workspace bindings use ARENA (safe for pure-HW fallback workspaces;
    host/layout steps are rejected/demoted by compiler rules). When `allow_onchip_ddr_fallback`
    is enabled, slice growth demotes live ONCHIP workspace slots to DDR ARENA (and grows
    shared-root slice views for mixed slot-4 ONCHIP / slot-6 DDR pairs with no-pin raw-address
    bindings); strict mode without fallback keeps deterministic `LITENPU_ERR_UNSUPPORTED_OP` on
    grow. Range sync keys plan-declared ONCHIP slots on model slot `space_id == ONCHIP`, so even
    slice-grow/fallback-demoted ONCHIP workspace slots never emit host BO cache maintenance
    (accounted in `skipped_onchip`). Model-owned shared templates are not attached for
    ONCHIP-layout models; their runner fallback uses a shared runner baked descriptor copy (and
    one graph handle for compatible width-32 windows, including demoted-ONCHIP batch4 slices with
    per-item bindings), and only shifted/mixed shared-root windows need per-slot stream
    descriptors/graph handles.
  - **Affinity/binding/reclaim:** explicit context `preferred_core` is a hard ONCHIP affinity
    binding (no migration/fallback; insufficient capacity fails deterministically); `CORE_ANY`
    scans compatible cores deterministically from the model preference/chosen core for the first
    with enough per-core ONCHIP capacity, else returns `ARENA_TOO_SMALL`. The selected core is
    recorded and used by runner/context and enforced by the scheduler. ONCHIP binding uses space
    7 with an owned ONCHIP BO (`bo_refs[7]`; no `BASE_REG`/`OP_SET_BASE`, width32 template
    operand spaces belonging to ONCHIP slots are rewritten to 7; cross-core/mismatched bindings
    are rejected; job pins include the ONCHIP BO). The demo `mlp_gemm_chain` binds its ONCHIP intermediate BO to `LITENPU_SPACE_ONCHIP` (7) when `use_onchip` is active and checks every `litenpu_binding_set_bo` return (logging and cleaning up on failure). Workspace destroy/fini frees slot and extra
    reservation BOs. ONCHIP BOs carry explicit ownership/lifecycle state (owner kind
    `MANUAL`/`WORKSPACE`, monotonic owner token/epoch, `ACTIVE`/`RELEASED`/`ABANDONED`) and each
    core tracks a monotonic ONCHIP reclaim epoch. Core reset/watchdog recovery reclaims only
    unpinned caller-owned manual BOs and workspace BOs explicitly detached to
    `RELEASED`/`ABANDONED`; live context/workspace `ACTIVE` reservations (and pinned BOs) are
    preserved across core reset and remain 0-ULP runnable, so another context's timeout/reset
    does not clobber an idle context's ONCHIP workspace. The per-core bump high-water is rebuilt
    from the remaining live allocations. Reclaimed/destroyed BO slots are returned to the BO
    metadata free-list while preserving `generation`; stale/reused-slot ONCHIP bindings are
    rejected deterministically via `onchip_generation` (`LITENPU_ERR_INVALID_ARG` on binding/
    template preparation) without aliasing a later context's reused metadata slot.
  - **Workspace lifecycle recovery (P4.S2):** workspace-owned slot/extra BOs use explicit
    `READY`/`INVALIDATED` lifecycle states (`litenpu_rt_workspace_state()`; no permanent stale
    latch). If a workspace BO is released/reclaimed/reused or its metadata generation/space/size
    or mixed-fallback subview parent linkage no longer matches, the next workspace use
    (`litenpu_rt_workspace_sync_begin()`, slot/binding/template lookup, or
    `litenpu_rt_workspace_grow_slices()`) attempts a transactional recovery under the device
    admission lock while the memoized warm path stays allocation-free: still-live owned BOs are
    preserved; missing/dead slots (and a mixed slot-4 ONCHIP/slot-6 DDR shared-root subview pair,
    rebuilding only the lost side or both root+subview) are reallocated/rebuilt with fresh BO
    generations; restoring an ONCHIP owner incarnation claims a fresh workspace owner token/epoch
    (or reuses the live workspace token when one ONCHIP owner BO survives); `onchip_reserved_bytes`/
    `onchip_remaining_bytes`, `sync_bind_version` and `mutation_generation` are refreshed. Admission
    or pin failures (`LITENPU_ERR_NO_MEM`, `LITENPU_ERR_ARENA_TOO_SMALL`,
    `LITENPU_ERR_POOL_EXHAUSTED`, `LITENPU_ERR_BUSY`) roll back all newly allocated BOs, keep the
    structured diagnostic in `ws->diag`, and leave the workspace `INVALIDATED` so a later call
    retries and recovers without leaks/double-free (no permanent failure after transient
    reset/OOM/BUSY). Explicitly detached still-live workspace `RELEASED`/`ABANDONED` ONCHIP BOs
    remain binding-rejected per the ownership state machine until reclaimed, grown/demoted, or
    explicitly recovered via `litenpu_rt_workspace_recover()` (which returns `BUSY` while pinned
    without mutation). `litenpu_rt_workspace_reinit()` releases current resources (atomic `BUSY`
    refusal if pinned) and re-runs admission, leaving a clean uninitialized state on admission
    failure for a later retry; `litenpu_rt_workspace_destroy()` retains the host workspace object
    and handles on `BUSY` so callers can retire in-flight work and retry (no UAF/leak). The runner
    refreshes its static scheduler binding table when the workspace binding snapshot/mutation
    generation/BO epoch changes (warm entries validate the cached snapshot directly without an
    extra sync call), so sync/async/batch inference after recovery/grow/reinit repairs cached
    bindings and remains 0-ULP with unchanged warm allocation/counter budgets.
  - **Limitations:** mixed graphs use the single ONCHIP slot 4 plus the DDR sibling slot 6
    (capacity-excluded pure-HW roots and non-pure/CPU-fallback roots stay DDR deterministically);
    `layout_normalize` rejects a slot mixing ONCHIP/non-ONCHIP layouts or multiple ONCHIP slots,
    and runtime rejects a slot mixing ONCHIP+DDR spans (canonical mixed 7-slot plans keep ONCHIP
    slot 4 and a separate slot 6 DDR ARENA sibling), multiple ONCHIP slots, multiple non-ONCHIP
    arena slots, and model-owned ONCHIP slots deterministically (B-06 single-slot-space
    invariant); allocator hole reuse is non-LIFO/high-water only (freeing a lower-offset workspace
    while a higher-offset reservation on the same core remains live does not make the hole
    available until the higher reservation is freed or the per-core bump high-water is rebuilt
    after safe reclaim; core reset preserves live workspace `ACTIVE` reservations); kernel
    `npu_dev_pack_bindings`/UAPI ONCHIP space-7 binding is not implemented and remains
    unclaimed (host mock tests do not claim kernel ONCHIP execution).
- Workspace template/scratch copy requires `templates_bytes` (or `cfg.scratch_bytes` if non-zero);
  caller `static_scratch_buf` must supply at least that size or init fails
  `LITENPU_ERR_ARENA_TOO_SMALL`. Runner workspaces use explicit descriptor storage / model-shared
  baked templates and request their exact per-runner IO/liveness cache + multi-slot async state
  layout (`litenpu_runner_required_scratch_bytes(rt)`, worst-case bounded by the `20,480 B`
  bare-metal static scratch pool block; model templates are never counted in runner scratch).
  Caller `static_arena_buf` for a runner must supply that cache/async span; the bare-metal
  runner static scratch pool provides `20,480 B` per runner for full multi-slot capacity.

**Workspace copies / `pipe_depth`.** `compiler/layout_normalize.py` emits `copies = 1` for every
`lp_buffer_slot_t`; `compiler/plan_builder.py` emits `pipe_depth = 0` / `max_pipe_depth = 0`;
the runtime validator/executor reject any active `tile_loop.pipe_depth > 0` with
`LITENPU_ERR_UNSUPPORTED_OP` on frozen HW ABI v3. Plan workspaces always execute `copies = 1`
(`workspace_req = sum PAD64(size_i)` over workspace slots): the runner initializes one workspace
slice (`litenpu_runner_num_arena_slots() == 1`) and lazily grows bounded synthetic per-item/per-slot
slice views over grown-in-place workspace root BOs (root BO count unchanged; warm heap/BO alloc 0;
bounded by `LITENPU_RUNNER_ASYNC_MAX_SLOTS` / session `async_slot_cap`, up to 4 concurrent async
slots on eligible pure-HW single-segment runners including kernel graph-cache and ONCHIP-layout
models; the first public session async request requests the session async-slot cap capped at 4;
ONCHIP workspaces demote to DDR ARENA fallback on grow when fallback admission is enabled,
including mixed slot-4 ONCHIP / slot-6 DDR shared-root slices; width-64 relocation plans, strict
ONCHIP workspaces without fallback admission, and non-host-visible workspace roots stay
depth-1/single-item; kernel graph-cache, ONCHIP, and mixed shared-root models share the single
baked descriptor copy and one graph handle for compatible width-32 windows (including
demoted-ONCHIP batch4, bindings per item), while shifted/mixed shared-root windows use
independent per-slot stream templates/graph handles per distinct window; memory-tight growth
achieves fewer slices deterministically). Phase 7's kernel batch path embeds bounded
up-to-W=4 per-item workspace slice views on eligible pure-HW single-segment width-32 plans
(memory-tight 2-item batches grow only 2 slices); direct/non-kernel batch keeps its
bounded multi-slot path when supported and otherwise streams serially. A future schema-only
`copies = C` plan would charge `sum PAD64(size_i * C)`; ABI v3 rejects `pipe_depth > 0`, so
multi-copy plan workspaces are not admissible/executable today.

**Max-K, descriptor and template capacity.** Default `max_k_chunk = 65,536` (`compiler/plan_emitter.py`, the sole op→descriptor emitter in the current tree):
`k_unit = group_size` for W4A8 `GROUP_QUANT` when `group_size > tile_k`, else `tile_k`;
`k_padded = align_up(K, tile_k)`;
`k_step_max = max(k_unit, floor(max_k_chunk / k_unit) * k_unit)`;
chunks per output tile `= ceil(k_padded / k_step_max)` (each chunk is one `HWTileDesc` with an
`accum_init`/`accum_out` partial-sum chain). A signed `INT8 x INT8` product has magnitude at most
`16,384` (`-128 * -128`), so a signed INT32 accumulator is overflow-safe for
`K <= floor((2^31 - 1) / 16,384) = 131,071` MACs per accumulator pass (historical docs cite
132,104 using the `16,256` positive-product bound; 25-bit zero-point row/column sums are exact
for `K <= 131,072`). The default 65,536 keeps `|partial sum| <= 1,073,741,824 < 2^31 - 1`; for
`K > 65,536`, each output tile emits `ceil(k_padded / 65,536)` descriptors (for example
`K = 131,071`, `tile_k = 16` -> `k_padded = 131,072`, 2 chunks; `K = 1,024` -> 1 chunk).

Descriptor limits: `LP_HW_TILE_DESC_BYTES = 64`; per-step `template_size <=
LP_MAX_TEMPLATE_BYTES = 65,536` (1,024 descriptors/step); plan total `template_count <=
LP_MAX_TEMPLATES = 4,096` (effective max 4,096 * 64 = 262,144 B, below
`LP_MAX_TEMPLATES_BYTES = 1,048,576`); `reloc_count <= LP_MAX_RELOCS = 8,192` (16 B each). A
GEMM/BMM step needs `batch * ceil(M / tile_m) * ceil(N / tile_n) * ceil(k_padded / k_step_max)`
descriptors, bounded by the 1,024/step and 4,096/plan caps. Bare-metal static per-runner and
model-shared pools are 512 descriptors (32,768 B) each (4 baked runner blocks, 4 stream blocks, and
2 model-shared template blocks), with 20,480 B per-runner scratch for cache/async state;
compatible width-32 slices (including demoted-ONCHIP batch4) share one baked descriptor copy and
graph handle instead of duplicating requirements 4x, so a plan within 512 descriptors fits the
single baked block. Plans with `desc_need > 512` require caller `static_desc_buf` (`static_desc_cap >= desc_need`) with hardware
baking enabled; non-baked no-host execution remains capped at 512 descriptors by the static stream
pool. `static_arena_buf` supplies the runner cache/async state span returned by
`litenpu_runner_required_scratch_bytes(rt)` (worst case <= 20,480 B; full multi-slot capacity
uses the static pool block). Kernel-backend plans with width64 `OP_SET_BASE` relocations reserve
a bounded internal reloc table of `template_count * sizeof(lp_reloc_binding_reloc_t)` (24 B per
descriptor): runner-owned heap descriptor storage places it in the create-time allocation tail
(`templates_bytes + template_count * 24 B`), while an exact-capacity caller `static_desc_buf`
(`static_desc_cap == desc_need`) gets a dedicated runner-owned create-time host allocation
(`template_count * 24 B`, warm inference allocation 0; caller storage is never written beyond
`desc_need` descriptors). Hostless profiles without a host allocator need
`static_desc_cap * 64 >= templates_bytes + template_count * 24 B` to use the caller tail
fallback; production bare-metal/mock backends expose no kernel ops and allocate zero reloc
scratch. Kernel-mode templates are canonicalized (address payload stripped to zero) before any
kernel graph-key CRC or graph creation, so warm graph handles remain stable for non-cacheable
caller static descriptor buffers; `litenpu_cmd_graph_t` reset clears both `uapi_relocs` and
`num_uapi_relocs`. Static pool sizes/spans are unchanged (`sizeof(struct litenpu_runner) =
13,720 B` LP64 / `12,376 B` RV32; 13,824 B runner slot span).

**Worst-case numeric worksheet (`pkg_main.bin` fixture, `copies = 1`, `pipe_depth = 0`).**
Package 8,128 B, 6 slots (INPUT 64, WEIGHTS 1536, EPILOGUE 576, CONSTANTS 4864, ARENA 128,
OUTPUT 64), `templates_bytes = 192` (3 descriptors), `reloc_count = 12` (192 B), on-chip 0:
`model_loader_req = 6,976 + 192 + 192 = 7,360 B`;
`model_bo_req = PAD64(1536) + PAD64(576) + PAD64(4864) = 6,976 B` (3 model BOs);
`workspace_req = PAD64(64) + PAD64(128) + PAD64(64) = 256 B` (3 workspace BOs); descriptors
`3 <= 512` fit the model-shared template slot (`32,768 B`) with runner scratch sized only for
per-runner cache/async state (well within the `20,480 B` static pool block). This matches the measured `RT2_ADMISSION` metrics
(`model_req=6976 loader_req=7360 ws_req=256 model_bos=3 ws_bos=3 slots=6`). BO-pool usage is
3 model BOs + 3 workspace BOs = 6 of 64 slots; the 65,536 B default ring fits the 256 KiB
bare-metal default arena. At theoretical maxima, a 4,096-descriptor / 262,144 B plan exceeds the
default static descriptor pools (512 descriptors / 32,768 B per block) and requires caller static
buffers; 512 descriptors / 32,768 B fits the default per-step and static pools exactly.

### 8.2 Async and batching

* `run_async()` gives real asynchronous CommandRing execution only for pure-HW single-segment
  plans (`litenpu_runner_is_pure_hw_single_seg()`); non-pure-HW plans execute synchronously inside
  the async slot and return a replayable handle whose `poll`/`wait` reports the result. Direct
  internal runner async APIs return `LITENPU_ERR_UNSUPPORTED_OP` for non-pure-HW single-seg plans.
* The runner starts with one workspace root slot (`litenpu_runner_num_arena_slots() == 1`) and
  grows bounded synthetic slice views lazily (`litenpu_runner_ensure_arena_slots()` / session
  async lazy grow) on eligible pure-HW single-segment runners (including kernel graph-cache and
  ONCHIP-layout models when growth is permitted) up to `LITENPU_RUNNER_ASYNC_MAX_SLOTS` (4
  in-flight async slots; bounded by runner scratch and session `async_slot_cap`). A context
  permits one active in-flight single-item async request (second submit returns
  `LITENPU_ERR_BUSY` before mutation) and does not grow the workspace; a session can have
  multiple in-flight pure-HW single-segment requests up to its async-slot cap and the achieved
  runner arena slots (exhaustion returns deterministic `LITENPU_ERR_BUSY`), with the first public
  session `run_async()` requesting up to the session async-slot cap capped at 4. Kernel
  graph-cache, ONCHIP, and mixed shared-root models reuse the single baked descriptor copy and
  one graph handle for compatible width-32 windows (including demoted-ONCHIP batch4, bindings
  per item), while shifted/mixed shared-root windows use independent per-slot stream templates
  and graph handles per distinct window; width-64 relocation plans, strict ONCHIP
  workspaces without fallback admission, and non-host-visible workspace roots stay
  depth-1/single-item; workspaces whose planned ONCHIP slot is demoted to DDR ARENA fallback
  (including mixed slot-4 ONCHIP / slot-6 DDR roots) grow shared-root slice views with no-pin
  raw-address bindings when fallback admission is enabled. Kernel batch slice views carry
  synthetic `LITENPU_RUNNER_BO_TAG_SLICE` ownership. The kernel batch path uses bounded
  up-to-W=4 per-item slices over grown-in-place workspace roots on eligible pure-HW
  single-segment width-32 plans (3 root BOs unchanged, warm heap/BO alloc 0; one
  `submit_batch_ext` carrying all chunk items + one group-fence wait per chunk; 5 items -> 4+1
  chunks; memory-tight 2-item batches grow only 2 slices).
* Non-kernel/direct `run_batch()` uses the bounded multi-slot slice path when the runner supports
  it (session direct path submits up to W achieved arena slots in flight and drains them in
  submission order; `litenpu_runner_run_batch_bo()` uses bounded multi-async frames for eligible
  direct caller BO parents) and otherwise executes serially (including non-pure/unsupported
  models); it does not need `num_items <= 8`, and aggregated stats are reported on success.
  Kernel-path `submit_batch_ext` batches up to `litenpu_runner_batch_capacity()` (4) items per
  chunk on eligible pure-HW single-segment width-32 plans (`litenpu_runner_batch_capacity()`
  returns 1 when ineligible, or the achieved slice count after memory-tight growth) and falls
  back to deterministic serial W=1 when the backend lacks `submit_batch_ext`/`wait_fence_ext`.
* Batch flags: `DMA_COHERENT_IO` skips **per-frame external output-BO publish sync
  (`LITENPU_SYNC_TO_DEV`)** on supported runner async / `litenpu_runner_run_batch_bo` and
  context/session batch paths (including non-pure synchronous fallback through
  `litenpu_runner_run_multi_flags()`); staging copies and internal workspace INPUT/OUTPUT
  boundary sync remain required; kernel batch BO sync remains kernel-managed from binding flags
  (`NPU_BIND_NO_SYNC` for device-local). `GROUP_WAIT` is accepted and mapped deterministically to
  `NPU_BATCH_GROUP_FENCE`/single group-fence wait on the kernel path and serial group wait on
  direct paths; `SPREAD` is a reserved/removed bit (UAPI ABI v3 removed `NPU_BATCH_SPREAD`)
  rejected with `LITENPU_ERR_UNSUPPORTED_OP` (`-EOPNOTSUPP` kernel UAPI), never a silent no-op;
  unknown flag bits return `LITENPU_ERR_INVALID_ARG` (`-EINVAL` kernel UAPI).

### 8.3 Zero-copy rules

| Condition | Requirement |
|---|---|
| `view.bo != NULL` | `bo_offset` 64-byte aligned; `bo_offset + byte span <= litenpu_bo_size(bo)`; no ONCHIP BO; view must be contiguous, non-quantised, no layout transform to stay zero-copy (`driver/common/litenpu_exec_io.c`, `driver/common/litenpu_exec_shape_cache.c`). |
| Strided or FP32 view | A host-visible `data` pointer is mandatory (`"Staged/quantized tensor view requires host data pointer"`), so the runtime can pack/quantise into its staging buffer. |
| Output views | Written back through staging when strided, quantised or layout-transformed; contiguous raw views are written in place. |
| `INT4`/`UINT4` views | Only contiguous (all-zero `byte_strides`), byte count must equal `info.byte_size`, and `((elems+1)>>1)` must match it. |

### 8.4 Cache synchronisation

> **Current behavior:**
> runtime execution syncs exact workspace access ranges at HW segment boundaries using the
> coalesced `litenpu_range_sync` plan and `litenpu_bo_sync_range()` calls. Model-owned immutable
> slots (weights/epilogue/CONSTANTS), plan-declared ONCHIP slots (skip keys on model slot
> `space_id == ONCHIP`, so a workspace slot demoted to DDR ARENA by slice growth/fallback still
> emits no host BO cache maintenance), unused slots, and zero-length ranges are skipped, so
> shared model weights are never whole-BO synced and only produced workspace spans are read back.
> Per-workspace sync schedules are cached in a bounded table (`LITENPU_SYNC_CACHE_ENTRIES = 24`,
> `LITENPU_SYNC_CACHE_RANGES = 96`) keyed by plan/step range/direction/input-pre-sync/skip mask,
> override signature, and workspace binding generation (cleared when the binding generation
> changes; validated against live BO incarnation/space/bounds on lookup); cached ranges are
> coalesced in place (same slot/direction, overlapping or adjacent) while replay preserves
> pre-coalesce `range_count_before` and emits the identical coalesced BO_SYNC bytes/calls;
> overflow falls back to uncached traversal. Input staging syncs exact written input spans;
> output staging syncs exact output byte ranges (per-output/BO subview); batch BO output syncs
> exact produced per-frame ranges and skips inter-frame stride gaps by default.
> `DMA_COHERENT_IO` skips only the per-frame external
> output-BO publish sync (`LITENPU_SYNC_TO_DEV`) on supported runner async/BO-batch and
> context/session batch paths; internal workspace INPUT/OUTPUT boundary sync and staging copies
> remain mandatory.

* Device/library path: sync is done by the backend (`mem_sync64`) — call
  `litenpu_bo_sync()` / `litenpu_bo_sync_range()` when you hand memory back and forth yourself.
* Bare-metal backend (Phase 7 MF-24): `bm_mem_sync64()` (`driver/backends/backend_baremetal.c`)
  computes/clips the exact `[host_ptr, host_ptr + size)` span and runs D-cache clean/invalidate
  (true range APIs when `<system.h>` advertises `HAS_*_CPU_DCACHE_RANGE`; otherwise full
  `flush_cpu_dcache()` fallback), optional L2 maintenance (`CONFIG_L2_SIZE > 0`;
  `flush_l2_cache_range()` when advertised else `flush_l2_cache()`), then the memory fence;
  a `NULL`/zero-size call performs no cache call but still fences. The reference LiteX VexRiscv
  exposes no range D-cache APIs, so full-flush fallback remains on those builds. When the backend
  advertises `LITENPU_SYNC_CAP_*_FULL_CACHE`, `litenpu_range_sync_plan_execute()` collapses
  consecutive same-direction ranges into one maintenance call using the first range with a
  non-NULL host pointer as carrier; a leading NULL-host/device-local BO therefore never suppresses
  maintenance for host-backed peers, all logical range bytes remain accounted in metrics, and
  mixed-direction fences/order are preserved. Range-capable profiles keep exact per-range
  calls and skip only NULL-host/zero-size spans. Use BO syncs rather than flushing inside tile
  loops.
* Kernel backend range sync (Phase 7 MF-22/23): exact `min_space_bytes + max_reloc_delta` ranges
  with same-BO coalescing (0 full-BO sync), `NO_SYNC`/non-access skip, and a VexRiscv shared-flush
  fast path; backend `mem_sync64` skips zero-size syncs before any `BO_SYNC` ioctl after
  bounds/direction validation. Runtime range syncs remain explicit offset/size (`size > 0`); a
  dedicated single-tensor BO whose span equals the BO extent is not a `size=0` full-BO fallback.
* Never flush inside a tile loop: the executor/runner batches exact-coalesced range syncs at HW
  segment boundaries and never issues whole-workspace/whole-weights syncs.
* Native-port DMA bypasses both the VexRiscv D-Cache and the LiteX L2, which is why the L2 flush is
  part of backend sync when `CONFIG_L2_SIZE` exists.
* Bare-metal timebase (`driver/include/internal/litenpu_bm_timebase.h`): builds whose generated
  LiteX hardware headers expose `CSR_TIMER0_BASE` prefer the sys_clk 32-bit `timer0` MMIO CSR
  (configured once per open as a free-running `0xFFFFFFFF -> 0` countdown, sampled via
  `update_value`, with the 32-bit wrap handled by delta accumulation) and convert with the
  precomputed nearest-rounded fixed-point reciprocal (`us_mult / 2^us_shift`, bounded to a 32-bit
  multiplier with retained fractional accumulator and wrap-safe 32-bit delta). This avoids
  relying on VexRiscv `rdcycle`, whose `mcycle` counter is not guaranteed to be implemented or
  advance on every CPU variant. Builds without a generated timer0 fall back to RISC-V `rdcycle`
  (RV32 reads the 32-bit counter, reference VexRiscv exposes no `rdcycleh`, through the same
  fixed-point path; RV64 reads 64-bit `rdcycle` via the exact `bm_now_us_rv64()` divider path
  using `litenpu_bm_udivmod64_32()`, shift-subtract helper, no libcalls), and builds without
  either fall back to the monotonic software tick. RV32 object builds contain no 64-bit software
  division symbols; host probes cover timer0-before-rdcycle selection, rounding, fractional
  accumulation, 32-bit counter wrap, timer0/software-tick fallback, and `wait_irq`
  notify/timeout behavior.

### 8.5 Timeouts and watchdog

> **Current behavior:** execution timeouts and scheduler watchdog/core reset are active in
> the runtime/scheduler paths. A timed-out async wait
> returns `LITENPU_ERR_HAL_TIMEOUT` while keeping the context busy, request pending, and BO pins
> retained so a later wait/poll/cancel can complete or retire it.

| Knob | Where | Behaviour |
|---|---|---|
| `default_timeout_ms` | device cfg, `5000` | Default for fence waits when a call passes `0`. |
| `timeout_ms` | model/session/context cfg | Overrides the device default for that model/session/context. |
| `timeout_ms` argument | `litenpu_session_wait()` / `litenpu_context_wait()` | `0` = use session/context timeout. |
| `dma_timeout_cycles` | device cfg, `0x00100000` | Hardware DMA timeout CSR value (with `override_dma_timeout`). |
| `watchdog_stall_ms` | device cfg, `0` | No-progress window; when the ring read pointer **and** `PERF_CYCLES` both stall against the last-seen watchdog baseline for this long, the core is declared hung, `watchdog_resets`/`dma_timeout_count` increment, the core is reset, and the waiter gets `LITENPU_ERR_HAL_TIMEOUT` (`driver/common/litenpu_scheduler.c`, `litenpu_scheduler_wait.c`). Steady-state polls keep the reduced CSR set; the watchdog RPTR/PERF baseline and progress timestamp refresh on ring progress, at `wait()`/`wait_idle()` entry, and in active `litenpu_get_device_stats()` when PERF/RPTR advanced (diagnostic snapshots and post-wait/runner PERF reads do not directly sync it); timeout checks call `sched_note_progress_locked` and refresh the baseline/progress timestamp only on an observed change, so a job that progresses once and then stalls is still reset on the next check. `0` means "same as the wait timeout". |

A timed-out wait leaves the async slot retryable if the core is still progressing: it returns
`LITENPU_ERR_HAL_TIMEOUT` and sets `litenpu_session_last_error()` to `"Async wait timed out"` while
keeping the request pending and BO pins retained. A hard stall/watchdog retirement drops the slot
and returns the terminal poll/retire error (typically `LITENPU_ERR_HAL_TIMEOUT`, or
`LITENPU_ERR_CORE_RESET` after a core reset) with `litenpu_session_last_error()` set to
`"Async wait failed"` (`driver/common/litenpu_exec_core.c`; the `"Async wait timed out"`
string is only the retryable progressing/pending branch). Deferred cancellation releases queued job
pins and retires the async handle with a non-success `LITENPU_ERR_BUSY` result;
in-flight/ring-committed cancel returns `LITENPU_ERR_BUSY`. On the kernel backend watchdog/reset
recovery is unavailable (`litenpu_soft_reset_core()`/`litenpu_device_reset()` return
`LITENPU_ERR_UNSUPPORTED_OP`; `driver/common/litenpu_bo.c:785-804,986-1009`), so a permanently
stalled kernel fence can make destroy wait unboundedly without use-after-free (see §3.6).

### 8.6 Common failures and what they mean

| Symptom | Likely cause / next step |
|---|---|
| `LITENPU_ERR_NOT_FOUND` (-22) on `npu://1` or a BDF | Strict by design: the card/BDF is absent. `litenpu_diag --list` to enumerate. |
| `LITENPU_ERR_HW_CAPS_MISMATCH` (-8) at `model_load`/`session_create` | Package `hw_geometry` (tile/simd/lanes/dma/onchip) differs from the selected core bitstream, a `required_features` bit is missing, or the geometry hash/feature pairing fails. Compare `litenpu_get_device_info()` with the v6 package header/plan. |
| `LITENPU_ERR_BAD_ABI` (-4) at `open` | Bitstream hardware ABI ≠ 3; re-flash a matching bitstream. |
| `LITENPU_ERR_BAD_ABI` (-4) at `model_load` | `.pkg.bin` built for an unsupported package ABI; only v6 is accepted and v4/v5/unknown are cleanly rejected before payload parsing. |
| `LITENPU_ERR_UNSUPPORTED_OP` (-9) at `session_run*`/`context_run*`/`runner_run*`/`delegate_execute` | A genuine unsupported feature/capability gate: `tile_loop.pipe_depth > 0`, `COMPACT_ROWS`, `LITENPU_BATCH_FLAG_SPREAD` (reserved/removed bit; UAPI v3 removed `NPU_BATCH_SPREAD` and rejects `-EOPNOTSUPP`), direct runner async on non-pure-HW plans, or unsupported layout/dtype/op path. It is no longer the generic Phase 4 execution deferral. |
| `LITENPU_ERR_BAD_PLAN` (-27) | Malformed plan/step/payload, cleared/malformed/forward `waits_on`, or uncovered static `access[]` conflict closure (WAW/WAR/RAW) rejected at load. |
| `LITENPU_ERR_CRC_MISMATCH` (-6) | Truncated/partially uploaded package, or text-mode transfer corruption. Re-upload and compare sizes. |
| `LITENPU_ERR_NO_MEM` (-20) / `LITENPU_ERR_ARENA_TOO_SMALL` (-7) | Device-memory or per-core ONCHIP/static-arena admission failure for model load or context/session workspace creation (e.g. resident models/contexts exceed capacity, cumulative per-core ONCHIP reservations exhaust a core, or static arena/staging too small). No implicit eviction; destroy children to release capacity. Internal diagnostics and public `litenpu_load_diag_t` (`litenpu_model_load_buffer_ex`/`litenpu_model_create_context_ex`) carry required/available device and ONCHIP bytes (`cause = ONCHIP_OOM` for cumulative ONCHIP admission). |
| `LITENPU_ERR_ALIGNMENT` (-2) | `bo_offset` not 64-byte aligned, or bare-metal package/arena not 64-byte aligned. Descriptor `operand.align` is metadata-only (computed, not enforced). |
| `LITENPU_ERR_BOUNDS` (-14) on a view | `shape` product × element size ≠ `info.byte_size`, or offset+size exceeds the BO. |
| `LITENPU_ERR_UNSUPPORTED_DTYPE` (-10) | View dtype is neither the model dtype nor FP32 (for INT8/UINT8 models). |
| `LITENPU_ERR_POOL_EXHAUSTED` (-21) | Static pool full (no host allocator): too many models/sessions/delegates/contexts, too many layers/IO for static arrays, or workspace/model BO pool exhausted (partial allocations rolled back). |
| `LITENPU_ERR_BUSY` (-23) | Concurrent submission on the same context or submit while an async request is in flight, in-flight/ring-committed cancel, `litenpu_bo_free()` on a pinned BO or BO with `ref_count > 1`, model create-child after destroy requested, double-wait, or scheduler deferred cancel on a non-deferred job. |
| `LITENPU_ERR_NOT_FOUND` (-22) on a removed Linux bring-up scheme | Use canonical `npu://` over `litenpu_npu.ko`; former bring-up schemes were removed per ADR-0004. |
| Non-zero `cpu_fallback_layers` | Working as configured, but the layer was not accelerated; check feature bits, op coverage, and dtype (UINT8 needs `POINTWISE`). |

---

## 9. Kernel UAPI Summary

Applications should not use ioctls directly; the table documents what `npu://` exposes so that
platform bring-up can be reasoned about. Full definitions: `driver/kernel/include/uapi/litenpu.h`.

| Group | Requests |
|---|---|
| Device | `NPU_IOC_QUERY_DEVICE` (`abi_version = NPU_UAPI_ABI_VERSION = 4`), `NPU_IOC_QUERY_STATS`, `NPU_IOC_QUERY_HW_INFO` (176-byte pointer-free `npu_ioc_hw_info`, IN/OUT `abi_version = 4`, `struct_size = sizeof(struct npu_ioc_hw_info)`; new in P0) |
| Telemetry | `NPU_IOC_QUERY_TELEMETRY`, `NPU_IOC_QUERY_CLIENTS` (raw per-core busy/stall cycles are cumulative monotonic values; pure reads with respect to attribution, P1) |
| BOs | `NPU_IOC_BO_CREATE`, `_DESTROY`, `_MAP`, `_SYNC`, `_IMPORT_DMABUF`, `_EXPORT_DMABUF`, `_WRITE`, `_READ`, `_QUERY`, `_IMPORT_USERPTR` (v4 additive BO transfer, metadata query, and shared-memory USERPTR import) |
| Graphs | `NPU_IOC_GRAPH_CREATE` (v1: immutable 64-byte TILE-only descriptors, zero relocs; rejects relocs/OP_SET_BASE/OP_NOP_FENCE/unknown), `NPU_IOC_GRAPH_CREATE_V2` (address-free TILE/OP_SET_BASE/OP_NOP_FENCE templates + 24B `npu_graph_reloc_v2` structural relocs; validates `abi_version`/`struct_size`), `_GRAPH_DESTROY` |
| Execution | `NPU_IOC_SUBMIT`, `_SUBMIT_BATCH`, `_WAIT` |

`NPU_IOC_QUERY_HW_INFO` returns the same field layout as public `litenpu_hw_info_t` (176 bytes,
`struct_size == 176`) with `info_flags` carrying `NPU_HW_INFO_FLAG_{CLOCKS_VALID,
MONOTONIC_TELEMETRY, CLOCK_DOMAIN_ASYNC, CONFIG_ID_VALID}`; kernel-side it is backed by
`litenpu_get_hw_info()` over device_info/core caps plus `INFO_*` CSRs. Bad ABI/size returns
`-EINVAL` (userspace maps bad UAPI ABI/size to `LITENPU_ERR_BAD_ABI`); legacy kernels without the
ioctl return `-ENOTTY`/`-EOPNOTSUPP`/`-ENOSYS`, which userspace treats as fallback with
`info_flags=0`, clocks=0, `hw_config_id=0` (never a guessed clock). Legacy bitstreams with all-zero
INFO CSRs likewise return flags/clocks/config 0 while preserving geometry/memory fields; valid
INFO ABI 1 records with a flag clear report the corresponding exported clock/config-id fields as
zero, and the mock backend `?legacy_info=1` mode zeros the entire new INFO/telemetry CSR block
(including `TOTAL_*` counters and flag-gated clocks/config-id).
Kernel telemetry attribution is hot-path in P1: `npu_telemetry_sync_core()` advances a per-core
monotonic watermark from fence wait/poll, drain, and closing release, crediting observed delta to
the oldest pending non-closing HW-fence owner (group/repeat deltas credited once; closing release
discards touched cores only; legacy and monotonic counters supported); `NPU_IOC_QUERY_TELEMETRY`
and `NPU_IOC_QUERY_CLIENTS` are pure reads and do not advance attribution or mutate client
counters. Same-core multi-client overlap and jobs completing without wait/poll observation remain
best-effort. See §3.4.2 and §3.8 for full semantics and the monitor JSON schema v2 guide
(P2 additive per-device `npu_hz`/`npu_hz_estimated`/`npu_hz_source` with top-level mirror) in
`software/monitor/README.md`.

Fixed limits: `NPU_UAPI_ABI_VERSION` = 4, 8 cores, 8 space bindings, 65536 descriptors, 4096
relocations, 1024 submits/batch, 4096 repeats. Bindable spaces are 1..6 (`WEIGHTS`, `ARENA`, `INPUT`,
`OUTPUT`, `AUX_KV`, `LUT`); graph-create v2 relocs support width32 `ABS_BASE`/`BASE_PLUS_OFFSET`
fields (`in_base`/`weight_base`/`epi_base`/`out_base`/`in2_base`/`in2_stride`) and width64
`OP_SET_BASE` `ABS_BASE`/`BASE_PLUS_OFFSET` with zero-payload templates; kernel resolves actual BO
bases at submit and enforces reloc-delta+span BO/core bounds. BO flags
`HOST_RW`/`DEVICE_ONLY`/`RING_HINT`; sync directions `TO_DEVICE`/`FROM_DEVICE`; priorities
`LOW`/`NORMAL`/`HIGH`; submit flags `SINGLE_TILE`, `KEEP_BASES`; batch flag mask contains only
`NPU_BATCH_GROUP_FENCE` (bit 1); bit 0 is `NPU_BATCH_SPREAD_REMOVED` (former `NPU_BATCH_SPREAD`)
and is reserved-rejected with `-EOPNOTSUPP` (unknown bits `-EINVAL`); user `GROUP_WAIT` maps to
`NPU_BATCH_GROUP_FENCE`. Physical addresses, CSRs and core IDs are never exposed to user space —
the driver validates and rewrites descriptors.

---

## 10. Documentation Drift (Verified Against Source)

These are the places where existing docs described something different from what the code compiles.
They are listed here so readers are not misled; item 1 was corrected in the Phase 2 documentation
update (`deploy/riscv_linux/README.md` now uses public `litenpu_get_device_info()`).

1. **`deploy/riscv_linux/README.md` formerly used internal-only API names (corrected).**
   It previously documented `litenpu_get_core_caps()`, `litenpu_bo_dev_addr()` and a
   `litenpu_tensor_view_t.phys_addr` / `LITENPU_DEV_ADDR_INVALID` field. None of these exist in the
   public `driver/include/litenpu.h`: the public view exposes the same 8 bytes as the opaque
   `_reserved_hw0` (`driver/include/litenpu.h:438`), and the named field plus
   `litenpu_bo_dev_addr()` are only in `driver/include/internal/`
   (`litenpu_session.h:173,209`, `litenpu_bo.h:282,364`). The README now uses public
   `litenpu_get_device_info()`/`litenpu_get_num_cores()`; internal `litenpu_get_core_caps()` is
   static-link only and not in `liblitenpu.so`/`driver/liblitenpu.map`. The demo itself includes only
   `litenpu.h` and never calls `litenpu_get_core_caps()` — only the internally-linked
   `software/litenpu_demo_suite.c` does.

2. **Former Linux bring-up URI wording is obsolete after ADR-0004.**
   The former Linux bring-up backend sources were deleted in Phase 1; historical notes describing
   BAR0/VRAM vtable support or UIO mapping details no longer apply. `npu://` over `litenpu_npu.ko`
   is the sole Linux production backend.

3. **Batch flags in session/context (UAPI ABI v3).**
   `litenpu_session_run_batch()` / `litenpu_context_run_batch()` validate all three public flags:
   `DMA_COHERENT_IO` skips only per-frame external output-BO publish sync (`LITENPU_SYNC_TO_DEV`)
   on supported direct runner async/BO-batch and context/session batch/fallback paths via
   `litenpu_runner_run_multi_flags()` (staging copies and internal workspace INPUT/OUTPUT
   boundary sync remain required; kernel batch BO sync is kernel-managed from binding flags);
   `GROUP_WAIT` is accepted and mapped deterministically to `NPU_BATCH_GROUP_FENCE`/one group-fence
   wait on the kernel path and serial group wait on direct paths; `SPREAD` is a reserved/removed
   bit (UAPI ABI v3 removed `NPU_BATCH_SPREAD`, `driver/kernel/include/uapi/litenpu.h` defines
   `NPU_BATCH_SPREAD_REMOVED`) rejected deterministically with `LITENPU_ERR_UNSUPPORTED_OP`
   (`-EOPNOTSUPP` kernel UAPI, never a silent no-op); unknown flag bits return
   `LITENPU_ERR_INVALID_ARG` (`-EINVAL` kernel UAPI). Kernel graph-create v2 structural reloc/
   `OP_SET_BASE`/`OP_NOP_FENCE` binding and kernel/user scheduler consistency are covered by the
   kernel/runtime test suites; kernel ONCHIP space-7 binding is not implemented and not claimed here.

4. **`deploy/baremetal/README.md` `litenpu_bo_sync()` call (corrected in Phase 3B docs update).**
   The handshake description now passes the device handle first:
   `litenpu_bo_sync(dev, in_bo, LITENPU_SYNC_FROM_DEV)` /
   `litenpu_bo_sync(dev, out_bo, LITENPU_SYNC_TO_DEV)`, matching
   `int litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)`
   (`driver/include/litenpu.h:535`, implementation `driver/common/litenpu_bo.c:1759-1762`).

Items that were checked and found **consistent** (no action needed): the `npu://` URI forms in
`driver/README.md` and `deploy/README.md` match `backend_npu_dev.c:420-520` exactly (including
`npu://npuN` and `bdf=` forms); `driver/README.md` matches the Makefile's
`${LITENPU_BUILD_DIR:-build}/driver` default; and the `npu://`-only IRQ/MSI claim in
`deploy/pcie_linux/README.md` matches `backend_npu_dev.c` using the kernel ops table
(`driver/backends/backend_npu_dev.c:2667-2687`).
