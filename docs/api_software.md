# LiteNPU Software & Runtime API Reference

Reference for software APIs a LiteNPU deployment touches: the public C11 library
(`liblitenpu`), the internal/static-link runtime API, the Linux kernel UAPI, and the framework
adapters. Sections §5–§5.6 document the current-tree legacy soft-core runtime / `LXSL` scheduler
(under `software/`), which is scheduled for hard deletion in Phase 3B per ADR-0012; new code must
use the public API and the refactored plan/runtime path.

Sources of truth used for this document (paths relative to the repository root):

| Area | Authoritative file |
|---|---|
| Public user-space C11 ABI | `driver/include/litenpu.h` |
| Internal (static-link only) API | `driver/include/internal/*.h` (`litenpu_bo.h`, `litenpu_package.h`, `litenpu_context.h`, `litenpu_profile.h`, `litenpu_backend.h`, ...) |
| Kernel UAPI (ioctl) | `driver/kernel/include/uapi/litenpu.h` |
| Soft-core runtime (legacy, current tree until Phase 3B) | `software/include/litenpu_runtime.h` |
| Soft-core HAL (legacy/shared) | `software/include/litenpu_hal.h` |
| Package / job binary ABI | `driver/include/internal/litenpu_package.h` (runtime schema; `software/include/litenpu_abi.h` mirrors current v5/boot-ROM schema) |
| `LXSL` scheduler (legacy, current tree until Phase 3B) | `software/include/litenpu_scheduler.h` |

Everything in this file is derived from those headers and the implementations that back them.
Where a demo README and the code disagree, the code wins and the difference is listed in
[§10](#10-documentation-drift-verified-against-source).

---

## 1. Scope and the Three Usage Modes

LiteNPU ships one model artifact (`.pkg.bin`, see [§5.7](#57-package-binary-abi-guarantees)) that is
executed by one of three software stacks. The artifact, the tensor-binding semantics, the status
codes and the package features are identical in all three; only the transport, the allocator and the
cache-maintenance path differ.

| Mode | Process context | Library / headers | Backends available | Typical URI |
|---|---|---|---|---|
| **Bare-metal** | Freestanding `rv32` firmware in the LiteX SoC (no MMU, no `malloc` in the default configuration) | `liblitenpu.a` built from `driver/`, or (current-tree legacy, deleted Phase 3B) the soft-core runtime from `software/` | `baremetal://` (current tree also accepts `soc://`/`litex://` aliases until Phase 3B; `mock://` for opt-in host pre-verification) | `baremetal://0` |
| **RISC-V Linux** | RV32IMA Linux user space (musl), `liblitenpu.so` | `driver/include/litenpu.h` | `npu://` (`litenpu_npu.ko`, the sole Linux production backend), test-only opt-in `mock://` | `npu://` |
| **PCIe host** | x86_64/ARM64 Linux user space, `liblitenpu.so` | `driver/include/litenpu.h` *(identical header)* | `npu://` (kernel driver, the sole Linux production backend), test-only opt-in `mock://` | `npu://0`, `npu://0000:1f:00.0` |

What is shared across the three modes:

* **Package format** — current tree package ABI v5: 64-byte `litenpu_pkg_header_t` + 64-byte layer
  descriptors + weights + epilogue table + 64-byte `litenpu_pkg_io_binding_t` trailer (schema in
  `driver/include/internal/litenpu_package.h`, mirrored in `software/include/litenpu_abi.h`).
  Target is **v6-only** (single `ExecutionPlan`, versioned section directory/TLV, reloc,
  `hw_geometry` fingerprint) with v4/v5 clean reject; implementation staging: Phase 3A
  schema/validator + v4/v5 clean-reject tests, Phase 4 v6-only compiler/loader switch removing
  v4/v5 acceptance paths (ADR-0010/0011/0012).
* **Public API surface** — one `litenpu.h` for bare-metal, RISC-V Linux, and PCIe hosts
  (`driver/include/litenpu.h`); only the public header is installed. Phase 2 freezes the public
  opaque `litenpu_context_t` execution-context typedef/API shape per ADR-0007 (full behavior
  Phase 5); `litenpu_session_t` remains stable sugar over one implicit context.
* **Tensor binding / layout / quantisation boundary** — `litenpu_tensor_view_t`
  (`driver/include/litenpu.h:341-374`, including `litenpu_tensor_view_init()`).
* **Status codes and capability bits** — `LITENPU_ERR_*` / `LITENPU_FEAT_*`
  (`driver/include/litenpu.h:39-77`).
* **Scheduling model** — current tree: immutable model + per-thread session + hardware `CommandRing v2`
  descriptors built by `driver/common/litenpu_cmd_builder.c`; target Phase 4/5: immutable model +
  `litenpu_context_t` execution contexts (N contexts concurrent-safe, same context in-order,
  concurrent submit returns `LITENPU_ERR_BUSY`, no explicit stream) executing compiler-emitted
  immutable `ExecutionPlan` steps with static partial order and reloc patch only (ADR-0007/0011).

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
| `liblitenpu.so` | Linked with `-Wl,--version-script=driver/liblitenpu.map`, so **only** the 39 documented symbols are exported (`driver/liblitenpu.map:1-44`); everything else stays hidden (`-fvisibility=hidden`, `driver/Makefile:54`). |
| `liblitenpu.a` | Same objects, no version script: internal entry points (`litenpu_runner_*`, `litenpu_get_core_caps`, `litenpu_bo_subview`, `litenpu_onchip_alloc`, `litenpu_bm_model_run_batch`, …) are linkable when the caller also includes `driver/include/internal/`. This is what bare-metal firmware uses. |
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
| Soft-core runtime (RV32 firmware) | `-I software/include -I <soc>/software/include -I <soc>/software/include/generated` | compiled into the firmware image |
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
(`demo/pcie_linux/README.md`, Stage F).

---

## 3. Public C11 API (`driver/include/litenpu.h`)

### 3.1 Constants and status codes

| Macro | Value | Meaning |
|---|---|---|
| `LITENPU_DRV_VERSION` | `0x00040000` | Library driver version (`litenpu.h:33`) |
| `LITENPU_MAX_CORES` | `8` | Max TileEngine cores per device |
| `LITENPU_TENSOR_MAX_DIMS` | `6` | Max tensor view rank |
| `LITENPU_CORE_ANY` | `0xFFFFFFFF` | "any core" for `preferred_core` |
| `LITENPU_POLL_DONE` / `_PENDING` | `1` / `0` | `litenpu_session_poll()` results |

Capability bits and presets (`litenpu.h:39-48`, mirrored in `software/include/litenpu_abi.h`):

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
| Cores per device | 8 | `litenpu.h:34` |
| Tensor view rank | 1..6 | `litenpu.h:35` |
| Package I/O bindings (trailer records) | 127 | `software/include/litenpu_abi.h:394` (`LITENPU_PKG_MAX_IO_BINDINGS`) |
| Package layers (driver validation bound) | 65536 | `driver/common/litenpu_runner.c:3924-3926` |
| Alignment: packages, arenas, BOs, `bo_offset`, ring entries | 64 bytes | `software/include/litenpu_abi.h:44-45` |
| `CommandRing v2` order / default | 5..16 (`32 … 65536` descriptors), default 10 | `software/include/litenpu_abi.h:80-83` |
| Fence wait timeout default | 5000 ms | `driver/common/litenpu_internal.h:82-83` |
| Hardware DMA timeout default | `0x00100000` cycles | `software/include/litenpu_abi.h:50-51` |
| In-flight async runs per session | 8 | `driver/common/litenpu_session.c:59` |
| Zero-malloc pools: models / sessions / delegates | 4 / 4 / 4 | `driver/common/litenpu_session.c:39-51` |
| Static I/O arrays without a host allocator | 16 per model/session | `driver/common/litenpu_session.c:53-55` |
| `LXSL` multi-I/O per job | 32 | `software/include/litenpu_scheduler.h:32` |

Status codes (`litenpu.h:52-77`; strings from `litenpu_strerror()`, `driver/common/litenpu_bo.c:1230-1261`):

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

The same enumeration is used verbatim by the soft-core runtime (`software/include/litenpu_hal.h:157-179`),
so a status returned by firmware is directly comparable with `litenpu_strerror()`.

### 3.2 Enumerations

**Data types** (`litenpu.h:97-107`; mirrored in `software/include/litenpu_abi.h`):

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

**I/O direction** (`litenpu.h:110-119`): `LITENPU_IO_DIR_INPUT` (0), `LITENPU_IO_DIR_OUTPUT` (1),
`LITENPU_IO_DIR_STATE_INOUT` (2 — counted as both an input and an output).

**Tensor view layouts** (`litenpu.h:133-147`):

| Macro | Value | Semantics |
|---|---|---|
| `LITENPU_IO_LAYOUT_RAW` | `0` | Native hardware NHWC / NLC / sequence buffer. Default from `litenpu_tensor_view_init()`. With an FP32 view on an `NCHW`/`NCL` model binding **and** `view->shape == info->shape`, the session auto-transposes for legacy FP32 callers. |
| `LITENPU_IO_LAYOUT_NCHW` | `1` | Explicitly `NCHW`; the session converts to hardware NHWC. |
| `LITENPU_IO_LAYOUT_NCL` | `2` | Explicitly `NCL`; converted to NLC. |
| `LITENPU_IO_LAYOUT_NHWC` | `3` | Explicitly NHWC/NLC — **suppresses** auto-transposition. Required for FP32 NHWC buffers whose shape is symmetric (e.g. `[1,4,4,4]`). |
| `LITENPU_IO_LAYOUT_LOGICAL` | `4` | Always the model's ONNX logical layout; used by the ORT/ExecuTorch adapters. |

**Buffer object usage** (`litenpu.h:155-161`) — values are the logical address-space IDs
(`software/include/litenpu_abi.h`):

| Name | Value | Address space |
|---|---|---|
| `LITENPU_BO_RAW` | 0 | `SPACE_RAW` |
| `LITENPU_BO_WEIGHTS` | 1 | `SPACE_WEIGHTS` |
| `LITENPU_BO_SCRATCH` | 2 | `SPACE_ARENA` (activation scratch) |
| `LITENPU_BO_INPUT` | 3 | `SPACE_INPUT` |
| `LITENPU_BO_OUTPUT` | 4 | `SPACE_OUTPUT` |

The internal enum additionally exposes `AUX_KV=5`, `LUT=6`, `ONCHIP=7` (BRAM scratchpad) and
`CMDQ_RING=8` (`driver/include/internal/litenpu_bo.h:50-62`); those values are not in the public
header.

**Fallback policy** (`litenpu.h:163-167`):

| Name | Value | Behaviour |
|---|---|---|
| `LITENPU_FALLBACK_AUTO_CPU` | 0 | Default. Layers that the bitstream cannot accelerate run on the soft-core/host CPU. |
| `LITENPU_FALLBACK_DISABLED` | 1 | Every layer must be hardware-feasible; otherwise the session is rejected with `LITENPU_ERR_HW_CAPS_MISMATCH` (`driver/common/litenpu_runner.c:4171-4176,4206-4209`). |
| `LITENPU_FALLBACK_FORCE_CPU` | 2 | Diagnostic: force every layer onto the CPU path. |

### 3.3 Structures

**`litenpu_device_cfg_t`** (`litenpu.h:238-248`; reserved pool/hook structs at `litenpu.h:206-235`) — device open configuration.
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

**`litenpu_device_info_t`** (`litenpu.h:252-270`): `abi_version` (hardware `CAPS0[31:24]`, currently `3`),
`drv_version` (`0x00040000`), `num_cores`, `tile_m/n/k`, `simd_k`, `lanes_n`, `dma_bytes`,
`feature_mask` (intersection across cores), `feature_mask_any` (union), `dtype_mask`,
`mem_is_device_local` (1 = discrete VRAM), `address_bits`, `mem_total_bytes`, `mem_free_bytes`,
`onchip_total_bytes`, `name[32]`.
For register-level backends, `mem_free_bytes` is the device total minus live BO allocations and
non-static ring buffers (`driver/common/litenpu_bo.c:762-848`).

**`litenpu_device_stats_t`** (`litenpu.h:272-283`): `num_cores`, `watchdog_resets`,
`submitted_jobs`, `completed_jobs`, `failed_jobs`, `active_jobs`, `peak_qdepth`,
`total_hw_cycles`, `total_stall_cycles`, `per_core_completed[8]`.

**`litenpu_model_cfg_t`** (`litenpu.h:287-293`) — defaults from
`litenpu_model_cfg_init_default()` (`driver/common/litenpu_session.c:457-472`):

| Field | Public name | Internal name | Default |
|---|---|---|---|
| fallback policy | `fallback_policy` | — | `LITENPU_FALLBACK_AUTO_CPU` |
| preferred core | `_reserved_core` | `preferred_core` | `LITENPU_CORE_ANY` |
| timeout | `timeout_ms` | — | `5000` |
| hardware baking | `enable_hw_baking` | — | `true` (cache reusable `CommandRing` graphs) |
| blob copy | `copy_pkg_blob` | — | `true` on Linux, `false` when no host allocator hook exists |

**`litenpu_io_info_t`** (`litenpu.h:295-309`) — one entry per package I/O binding, copied from the
64-byte trailer record: `direction`, `dtype`, `zp` (int8), `ndim`, `arena_offset`, `byte_size`,
`row_stride_bytes`, `scale` (float), `shape[4]`, `name[25]` (NUL-terminated), `layout`,
`prepack_kind` (`LITENPU_IO_PREPACK_*`; v5 `CH_PAD_NHWC`), `prepack_pad_value` (raw fill byte).
Sizes are in bytes and `shape` holds at most 4 logical dimensions (channels-last order).

**`litenpu_model_info_t`** (`litenpu.h:311-318`): `num_layers`, `required_features`
(`flags[7:0]` of the package header), `total_arena_bytes`, `onchip_arena_bytes`
(`flags[31:16]` KiB × 1024), `num_inputs`, `num_outputs` (`driver/common/litenpu_session.c:765-783`).

**`litenpu_session_cfg_t`** (`litenpu.h:327-339`) — defaults
(`driver/common/litenpu_session.c:816-829`):

| Field | Default | Meaning |
|---|---|---|
| `override_runner_cfg` | `false` | When false the model config wins for policy/core/timeout/baking. |
| `fallback_policy`, `_reserved_core` (=`preferred_core`), `timeout_ms`, `enable_hw_baking` | see model cfg | Only applied when `override_runner_cfg` is true. |
| `thread_safe` | `true` | Serialise `run*()` calls with a per-session mutex. |
| `enable_shape_cache` | `true` | Cache staging/BO bindings keyed by `(io index, dtype, layout, ndim, shape, strides)`. |
| `_reserved_arena_buf`/`_reserved_arena_bytes` | `NULL`/`0` | Static arena (`static_arena_buf/bytes`). |
| `_reserved_buf1`/`_reserved_u32` | `NULL`/`0` | Static descriptor buffer + capacity. |
| `_reserved_staging_buf`/`_reserved_staging_bytes` | `NULL`/`0` | Static staging buffer for strided/quantised views. |

**`litenpu_tensor_view_t`** (`litenpu.h:341-353`; initializer `litenpu_tensor_view_init()` at `litenpu.h:355-374`) — the binding type for every run:

| Field | Meaning |
|---|---|
| `data` | Host-visible pointer (required unless `bo != NULL` and the view is contiguous). |
| `_reserved_hw0` | Internal `phys_addr`; leave as `~(uint64_t)0` from `litenpu_tensor_view_init()` unless linking the internal API. |
| `bo` | Optional `litenpu_bo_t *` for zero-copy DMA buffers. |
| `bo_offset` | Byte offset inside `bo`; **must be 64-byte aligned** (`driver/common/litenpu_session.c:1268-1271`). |
| `dtype` | View dtype; equal to the model dtype, or `FP32` to request boundary quantisation. |
| `layout` | `LITENPU_IO_LAYOUT_*`. |
| `ndim` | `1..6`. |
| `shape[6]`, `byte_strides[6]` | All-zero strides mean "dense C-contiguous"; negative strides are rejected. |
| `scale`, `zero_point` | `scale > 0.0f` overrides the package binding scale/zp at the boundary; otherwise inherited (`driver/common/litenpu_session.c:1918-1937`). |

**`litenpu_async_handle_t`** (`litenpu.h:376-379`): `handle_id` plus reserved words; treat as opaque.

**`litenpu_batch_item_t`** (`litenpu.h:381-386`): `inputs`, `num_in`, `outputs`, `num_out`.

**`litenpu_run_stats_t`** (`litenpu.h:388-398`) — filled by every run variant:

| Field | Meaning |
|---|---|
| `elapsed_us` | Wall time of the whole call (or whole batch), measured with the backend `now_us()` hook. |
| `hw_cycles` / `stall_cycles` | TileEngine cycles / DMA stall cycles from the command ring (summed over the batch). |
| `logical_ops`, `padded_ops` | Useful vs. tile-padded MAC work (`padded − logical` = wasted lanes). |
| `total_layers`, `hw_layers`, `cpu_fallback_layers` | Layer accounting (a PASS that used fallback is not a full hardware pass). |
| `gops_x100` | GOPS × 100 = `logical_ops / (elapsed_us × 10)` (`driver/common/litenpu_runner.c:5108-5112`). |

### 3.4 Function reference

All declarations below are taken from `driver/include/litenpu.h:400-521` (line annotations removed; see the header for exact current line numbers).

#### 3.4.1 Utility

```c
const char *litenpu_strerror(int err_code);            /* litenpu.h */
```

There is no public platform-initialization call. Linux production backends (`npu`, and the
current-tree `npu_dev` alias until Phase 3B removes it per ADR-0012) are registered automatically
by `liblitenpu` startup/constructor logic and lazily on the first `litenpu_open()` /
`litenpu_open_uri()` call (`driver/backends/linux_backends_init.c`, strong-linked from
`driver/common/litenpu_bo.c`); `mock` is also registered only when the library is built with
`LITENPU_ENABLE_MOCK_BACKEND=1`. New callers should open the device directly and must not call
the internal legacy `litenpu_linux_init()` symbol (declared only in
`driver/include/internal/litenpu_linux.h` and retained for binary compatibility), nor rely on any
explicit init sequence.

#### 3.4.2 Device open / close / info / stats

```c
void  litenpu_device_cfg_init_default(litenpu_device_cfg_t *cfg);
int   litenpu_open(const char *uri, const litenpu_device_cfg_t *cfg,
                   litenpu_device_t **dev_out);
int   litenpu_open_uri(const char *uri, const litenpu_device_cfg_t *cfg,
                       litenpu_device_t **dev_out);
void  litenpu_close(litenpu_device_t *dev);
int   litenpu_get_device_info(litenpu_device_t *dev, litenpu_device_info_t *info_out);
int   litenpu_get_device_stats(litenpu_device_t *dev, litenpu_device_stats_t *stats);
uint32_t litenpu_get_num_cores(const litenpu_device_t *dev);
```

* `litenpu_open(NULL, …)` / `litenpu_open("", …)` is equivalent to `litenpu_open_uri("npu://", …)`
  (`driver/common/litenpu_bo.c:314-321`).
* `litenpu_open_uri()` resolves the scheme (case-insensitive) and returns
  `LITENPU_ERR_INVALID_ARG` for an empty scheme, `LITENPU_ERR_NOT_FOUND` for an unknown scheme
  (`driver/common/litenpu_bo.c:342-345`).
* Opening probes every core: hardware ABI must be `3`, and the geometry must satisfy
  `tile_k % simd_k == 0` and `tile_n % lanes_n == 0`, otherwise `LITENPU_ERR_HW_CAPS_MISMATCH`
  (`driver/common/litenpu_bo.c:631-664`). A core with a different hardware ABI fails with
  `LITENPU_ERR_BAD_ABI`.
* `litenpu_close()` frees all still-live root BOs and shuts down per-core `CommandRing` state; leaked
  user BOs cannot outlive the device handle (`driver/common/litenpu_bo.c:670-712`).

#### 3.4.3 Buffer objects

```c
int      litenpu_bo_alloc(litenpu_device_t *dev, litenpu_bo_usage_t usage,
                          uint64_t size_bytes, litenpu_bo_t **bo_out);
int      litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo);
void    *litenpu_bo_host_ptr(const litenpu_bo_t *bo);
uint64_t litenpu_bo_size(const litenpu_bo_t *bo);
int      litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir);
int      litenpu_bo_sync_range(litenpu_device_t *dev, litenpu_bo_t *bo,
                               uint64_t offset_bytes, uint64_t size_bytes,
                               uint32_t dir);
```

* Allocation is 64-byte aligned and padded with `LITENPU_PAD64`; `size_bytes == 0` and an invalid
  usage are rejected with `LITENPU_ERR_INVALID_ARG` (`driver/common/litenpu_bo.c:1046-1074`).
* `litenpu_bo_host_ptr()` returns the host mapping (`NULL` for on-chip/device-only BOs);
  `litenpu_bo_size()` returns the *requested* size, not the padded size (`litenpu_bo.c:1479-1487`).
* `dir` must be a non-zero combination of `LITENPU_SYNC_TO_DEV` (`1<<0`) and `LITENPU_SYNC_FROM_DEV`
  (`1<<1`); anything else is `LITENPU_ERR_INVALID_ARG`. Range sync with `size_bytes == 0` is a no-op
  returning `LITENPU_OK`, and an out-of-range request yields `LITENPU_ERR_BOUNDS`
  (`litenpu_bo.c:1346-1396`).
* Sync on an on-chip or freed BO returns `LITENPU_ERR_INVALID_ARG`
  (`litenpu_bo.c:1367-1371`).

#### 3.4.4 Models

```c
void     litenpu_model_cfg_init_default(litenpu_model_cfg_t *cfg);
int      litenpu_model_load_buffer(litenpu_device_t *dev, const void *pkg_blob,
                                   size_t pkg_bytes, const litenpu_model_cfg_t *cfg,
                                   litenpu_model_t **model_out);
int      litenpu_model_load_file(litenpu_device_t *dev, const char *path,
                                 const litenpu_model_cfg_t *cfg,
                                 litenpu_model_t **model_out);
void     litenpu_model_destroy(litenpu_model_t *model);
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

### 3.5 Package validation order

`litenpu_model_load_buffer()` validates integrity only — it does **not** require matching hardware
(`driver/common/litenpu_session.c:474-688`):

1. `dev`, `pkg_blob`, `model_out` non-NULL → else `LITENPU_ERR_NULL_PTR`.
2. `pkg_bytes >= 64` → else `LITENPU_ERR_PKG_TRUNCATED`.
3. Effective config: `cfg == NULL` ⇒ defaults with `copy_pkg_blob = (host_alloc != NULL)`.
4. `copy_pkg_blob` without a host allocator → `LITENPU_ERR_NO_MEM`.
5. `magic == 0x4E4E584C` (`"LXNN"`) → else `LITENPU_ERR_BAD_MAGIC`.
6. `abi_version` in `4..5` (`LITENPU_PKG_ABI_VERSION_MIN..LITENPU_PKG_ABI_VERSION`) → else `LITENPU_ERR_BAD_ABI`.
7. Canonical layout rule (`litenpu_pkg_layout()`): trailer offset, I/O count, total size →
   `LITENPU_ERR_BOUNDS` / `LITENPU_ERR_PKG_TRUNCATED`.
8. `pkg_bytes < expected_total` → `LITENPU_ERR_PKG_TRUNCATED`.
9. IEEE CRC32 over bytes `[64, total)` vs `payload_crc32` → `LITENPU_ERR_CRC_MISMATCH`.
10. I/O trailer directions: `INPUT`/`OUTPUT`/`STATE_INOUT` only, at least one of each →
    `LITENPU_ERR_INVALID_ARG`.
11. Allocate the model handle (host heap, or one of 4 static slots) → `LITENPU_ERR_POOL_EXHAUSTED`
    when the static pool is full and no allocator exists.

Hardware/feature validation happens later, at `litenpu_session_create()` → `litenpu_runner_create()`
(`driver/common/litenpu_runner.c:3878-4039, 4140-4230`):

1. Package header re-checks (magic, ABI, `tile_m/n/k > 0`, `num_layers <= 65536`).
2. Layout rule and CRC again, on the model's own copy.
3. `timeout_ms == 0` ⇒ device default (5000 ms).
4. `num_cores != 0`; `preferred_core` in range.
5. `caps.abi_version == LITENPU_HW_ABI_VERSION` (3) → else `LITENPU_ERR_HW_CAPS_MISMATCH`.
6. Geometry gate: `simd_k != 0`, `lanes_n != 0`, `tile_k % simd_k == 0`, `tile_n % lanes_n == 0`.
7. Package `simd_k` (`flags[15:8]`, `0` = wildcard) must equal the core's `simd_k`.
8. I/O trailer bounds (`arena_offset + storage_bytes <= arena_bytes`, where `storage_bytes = byte_size` for legacy/no-prepack bindings and `rows * row_stride_bytes` for ABI v5 channel-prepack input bindings) → `LITENPU_ERR_BOUNDS`.
9. Per-layer feasibility (`litenpu_can_accel_op`-style feature-bit + tile checks). With
   `LITENPU_FALLBACK_DISABLED`, any infeasible layer or non-matching tile aborts with
   `LITENPU_ERR_HW_CAPS_MISMATCH`; with `AUTO_CPU` the layer is executed on the CPU.
10. Static-pool capacity (layers, I/O count) → `LITENPU_ERR_POOL_EXHAUSTED`.

The soft-core runtime performs its own, stricter check at `litenpu_init()` — see [§5.7](#57-package-binary-abi-guarantees).

### 3.6 Sessions and execution

```c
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

`litenpu_session_t` remains public stable sugar (1 model + 1 implicit execution context) per
ADR-0007. The target public concurrency unit is `litenpu_context_t` with frozen API shape
(`litenpu_context_cfg_init_default`, `litenpu_model_create_context`, `litenpu_context_destroy`,
`litenpu_context_bind_io`, `litenpu_context_run[_async]`, `litenpu_context_poll`/`wait`/`cancel`,
`litenpu_context_run_batch`, `litenpu_context_last_error`); Phase 2 freezes typedef/API shape and
Phase 5 implements behavior.

Behaviour verified in `driver/common/litenpu_session.c`:

* `num_in`/`num_out` must equal `litenpu_model_num_inputs/outputs()`, else
  `LITENPU_ERR_INVALID_ARG` with `"Input/output tensor count mismatch"` (`:2313-2316`).
* `litenpu_session_last_error()` returns a session-local message set by the last failing call
  (`:1103-1109`); it is cleared on success.
* `run_async()` is *opportunistically* asynchronous: if the model is not a single-segment pure-HW
  graph, the call executes synchronously and the returned handle replays the stored result
  (`:2506-2513`). Otherwise one of up to 8 arena slots (`LITENPU_RUNNER_MAX_ARENA_SLOTS`) is claimed;
  exhausting them returns `LITENPU_ERR_BUSY` (`:2488-2545`).
* `poll()` returns `LITENPU_POLL_DONE` / `LITENPU_POLL_PENDING`, or the run's error code, or
  `LITENPU_ERR_JOB_NOT_FOUND` for an unknown/stale handle (`:2688-2712`).
* `wait()` with `timeout_ms == 0` uses `session_cfg.timeout_ms`; on timeout it returns
  `LITENPU_ERR_HAL_TIMEOUT`, leaves the slot retryable if the core is still making progress, and
  otherwise drops the slot (`:2760-2779`). Waiting twice on the same handle returns
  `LITENPU_ERR_BUSY`. On success the output views are unpacked (dequantise, strided write-back,
  NCHW/NCL→caller layout) before the handle is released (`:2802-2825`).
* `run_batch()` accepts `LITENPU_BATCH_FLAG_DMA_COHERENT_IO` (`1<<0`), `..._SPREAD` (`1<<1`) and
  `..._GROUP_WAIT` (`1<<2`); any other bit or `num_items == 0` is `LITENPU_ERR_INVALID_ARG`.
  Only `DMA_COHERENT_IO` is currently forwarded to the runner
  (`driver/common/litenpu_session.c:2858-2867`). In-flight depth is bounded by the model's arena slot
  count, the session async-slot capacity and 8; the function streams `num_items` through that window
  (`:2873-2889`). Aggregated stats sum `logical_ops`/`padded_ops` and compute `gops_x100` over the
  whole batch (`:3092-3100`).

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
   `LITENPU_ERR_PKG_TRUNCATED` (`driver/common/litenpu_session.c:3415-3430`).
2. Device selection: explicit `device_uri` → `LITENPU_DEVICE_URI` → probe order
   `npu://`, `baremetal://` → `mock://` only when `LITENPU_ALLOW_MOCK_FALLBACK=1` and the
   library was built with `LITENPU_ENABLE_MOCK_BACKEND=1`.
3. Load + session create with default session config, then store device/model/session in the delegate.

---

## 4. Device URIs and Backend Behaviour

Scheme matching is case-insensitive and happens before backend open
(`driver/common/litenpu_bo.c:138-195`).

| Scheme (aliases) | Backend file | Path/transport | DMA + inference | Notes |
|---|---|---|---|---|
| `npu://` (`npu_dev://` current-tree alias until Phase 3B) | `driver/backends/backend_npu_dev.c` | NPU character devices via `litenpu_npu.ko` ioctl + mmap + poll | **Yes** — the sole Linux production deployment path | Kernel-arbitrated BOs, MSI completion, multi-process isolation. `npu_dev://` is deleted in Phase 3B per ADR-0012; canonical `npu://` only thereafter. |
| `mock://` | `driver/backends/backend_mock.c` (+`mock_tile_exec.c`) | Host memory, bit-exact tile emulation | Yes (software) | Host test/benchmark-only and build-time opt-in via `LITENPU_ENABLE_MOCK_BACKEND=1` (excluded from the default production library); supports fault injection via internal API. |
| `baremetal://` (`soc://`, `litex://` current-tree aliases until Phase 3B) | `driver/backends/backend_baremetal.c` | `<generated/csr.h>` MMIO | Yes | Canonical bare-metal scheme; authority part of the URI is ignored; configure via `backend_cfg` (`litenpu_baremetal_cfg_t`). `soc://`/`litex://` are deleted in Phase 3B per ADR-0012. |

### 4.1 `npu://`

| URI | Resolution |
|---|---|
| `npu://`, `npu://npu`, `npu://0` | default NPU character device, then indexed device nodes `0..15` (bare-default fallback only) |
| `npu://N` (`npu://npuN`) | indexed NPU character device `N`, `N` in `0..15`; **no** fallback → `LITENPU_ERR_NOT_FOUND` |
| `npu://` with explicit device-node URI suffix | explicit device node path |
| `npu://0000:1f:00.0`, `npu://1f:00.0`, `npu://bdf=1f:00.0`, `npu://?bdf=0000:1f:00.0` | matched against the kernel NPU sysfs class device symlinks |

Query/authority parsing: `driver/backends/backend_npu_dev.c:273-366`; `bdf` normalisation uses
`litenpu_linux_normalize_bdf()`. Multiple class entries for the same BDF resolve to the
lexicographically smallest name (`:236-243`).

### 4.2 Removed legacy Linux bring-up schemes

The former legacy Linux bring-up backends and their source files were removed in Phase 1
(ADR-0004): `uio://` / `linux_uio://` / `devmem://` and `pcie://` / `pcie_linux://` are no longer
registered or linked into `liblitenpu`, and `litenpu_open_uri()` resolves them cleanly to
`LITENPU_ERR_NOT_FOUND`. Use `npu://` over `litenpu_npu.ko` for both RISC-V Linux and PCIe-host
deployments.

### 4.3 `mock://`

`mock://` is a host test/benchmark-only opt-in backend: its sources are compiled only when
`driver/Makefile` is invoked with `LITENPU_ENABLE_MOCK_BACKEND=1` (or tests compile
`backend_mock.c`/`mock_tile_exec.c` directly). It is not part of the default production library.
`mock://` or `mock://N` (`N` = 1..8 cores). Query knobs (`driver/backends/backend_mock.c:166-293`):
`cores`, `base` (device base address), `vram`, `onchip_kb`, `device_local`/`mem_local`, `features`,
`dtypes`, `dma_phys_offset`, `phys_addr_bits`. Unknown keys or malformed values return
`LITENPU_ERR_INVALID_ARG`, and the whole URI is rejected if it does not start with `mock:`.

Defaults (`driver/common/litenpu_internal.h:379-403`): 1 core, base `0x1000_0000`, 4 GiB VRAM, 64 KiB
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

## 5. Soft-Core Runtime (`software/include`) — legacy, current tree until Phase 3B

> **Legacy notice (ADR-0012)**: This section documents the legacy `software/src`/`software/include`
> soft-core runtime (`litenpu_context_t` here is the legacy firmware context, distinct from the
> public `litenpu_context_t` execution context frozen in ADR-0007 under `driver/include/litenpu.h`).
> The entire legacy runtime/LXSL stack is scheduled for hard deletion in Phase 3B; current
> `demo/baremetal/Makefile` already links `driver/common/*.c` + `driver/backends/backend_baremetal.c`
> (public API), not `software/src`. Do not use this legacy API for new code.

This is the freestanding C99 runtime that the VexRiscv soft core executes when it *is* the NPU host
(no Linux, no `liblitenpu`). Historically compiled straight into firmware; legacy sections remain
documented only for migration/current-tree reference until Phase 3B deletion.

### 5.1 Lifecycle and execution

```c
int  litenpu_init(litenpu_context_t *ctx, const void *pkg_addr, size_t pkg_max_bytes,
                  void *arena_addr, size_t arena_capacity);        /* litenpu_runtime.h:97 */
void litenpu_set_max_k_chunk(litenpu_context_t *ctx, uint32_t max_k_chunk);  /* :104 */
void litenpu_set_layer_prof_buffer(litenpu_context_t *ctx,
                                   litenpu_layer_prof_t *prof_buf, uint32_t cap); /* :106 */
int  litenpu_run(litenpu_context_t *ctx, const void *input_data, void *output_data); /* :111 */
int  litenpu_run_multi(litenpu_context_t *ctx, uint32_t num_inputs,
                       const void *const *input_ptrs, uint32_t num_outputs,
                       void *const *output_ptrs);                     /* :127 */
void litenpu_get_last_stats(const litenpu_context_t *ctx,
                            litenpu_run_stats_t *stats_out);          /* :134 */
```

`litenpu_context_t` (`litenpu_runtime.h:68-83`) is zero-malloc: header pointer, layer table, weights,
epilogue, arena, optional profiling buffer, and the last run's stats. `litenpu_init()` (implementation:
`software/src/litenpu_runtime.c:1615-1779`) validates in this order:

1. non-NULL arguments, then 64-byte alignment of `pkg_addr` and `arena_addr` → `LITENPU_ERR_ALIGNMENT`.
2. `pkg_max_bytes >= 64` (an unbounded length is rejected) → `LITENPU_ERR_PKG_TRUNCATED`.
3. `magic == "LXNN"` → `LITENPU_ERR_BAD_MAGIC`; `abi_version` outside `4..5` → `LITENPU_ERR_BAD_ABI`.
4. canonical layout rule (`litenpu_pkg_layout()`) and total size ≤ `pkg_max_bytes`.
5. payload CRC32 → `LITENPU_ERR_CRC_MISMATCH`.
6. `arena_capacity >= hdr->arena_bytes` → `LITENPU_ERR_ARENA_TOO_SMALL`; I/O binding offsets inside
   the arena → `LITENPU_ERR_BOUNDS`.
7. I/O trailer sanity: direction ≤ `STATE_INOUT`, dtype in `{INT8, UINT8, INT32}`,
   prepack fields valid (input bindings only), `arena_offset + storage_bytes <= arena_bytes`.
8. `litenpu_hal_read_caps()`, then the hardware ABI/geometry gates.
9. `feature_mask` must contain `required_features`, and `required_onchip_kb*1024` must fit the
   synthesized scratchpad → `LITENPU_ERR_HW_CAPS_MISMATCH`.
10. Primary dtype gate (UINT8 input only tolerated for pure CPU-fallback packages).
11. Per-layer bounds validation (`validate_layer_bounds`).
12. Cache flush of package + arena, then baked-graph cache invalidation.

`litenpu_run()` (single I/O) and `litenpu_run_multi()` differ deliberately: when the package carries an
I/O trailer with more than one binding, `litenpu_run()` rejects non-NULL pointers with
`LITENPU_ERR_INVALID_ARG`; passing `NULL, NULL` runs the arena-resident bindings, and per-I/O pointers
require `litenpu_run_multi()` (`software/src/litenpu_runtime.c:3603-3629`).

`litenpu_set_max_k_chunk(ctx, 0)` restores `LITENPU_DEFAULT_MAX_K_CHUNK` (65536), the safe K-slice
bound for the INT32 accumulator (`litenpu_runtime.h:27-30,1784-1790`).

### 5.2 Package inspection and binding lookup

```c
uint32_t litenpu_get_num_inputs(const litenpu_context_t *ctx);              /* :117 */
uint32_t litenpu_get_num_outputs(const litenpu_context_t *ctx);             /* :118 */
int litenpu_get_input_binding(const litenpu_context_t *ctx, uint32_t idx,
                              litenpu_pkg_io_binding_t *out);               /* :119 */
int litenpu_get_output_binding(const litenpu_context_t *ctx, uint32_t idx,
                               litenpu_pkg_io_binding_t *out);              /* :123 */
```

`litenpu_pkg_io_binding_t` (`litenpu_abi.h:439-451`) is the 64-byte on-wire record:
`direction`, `dtype`, `zp`, `ndim`, `arena_offset`, `byte_size`, `row_stride_bytes`, `scale`,
`shape[4]`, `name[24]`, `reserved[4]` where `reserved[0]` is the `LITENPU_IO_LAYOUT_*` hint.

### 5.3 Profiling and stats

| Type | Contents |
|---|---|
| `litenpu_run_stats_t` (`litenpu_runtime.h:50-65`) | `hw_cycles`, `hw_stall_cycles`, `total_cycles`, `hw_wall_cycles`, `im2col_cycles`, `compact_cycles`, `cpu_op_cycles`, `cache_sync_cycles`, `io_copy_cycles`, `tile_dispatches`, `cache_sync_count`, `hw_layers`, `cpu_layers`, `profiled_layers` |
| `litenpu_layer_prof_t` (`:38-47`) | per-layer `total_cycles`, `hw_cycles`, `hw_stall_cycles`, `im2col_cycles`, `compact_cycles`, `cpu_op_cycles`, `cache_sync_cycles`, `tile_dispatches` |
| `litenpu_hal_perf_t` (`litenpu_hal.h:428-433`) | cumulative HAL `hw_cycles`, `hw_stall_cycles`, `tile_dispatches`, `cache_flushes` |

Per-layer records are written only when `litenpu_set_layer_prof_buffer()` supplied a buffer; capacity
is capped by `LITENPU_MAX_LAYER_PROF` (64) and `profiled_layers` reports how many were recorded.

### 5.4 CommandRing controls

```c
void litenpu_set_cmd_ring_enabled(int enabled);                                   /* :137 */
int  litenpu_get_cmd_ring_enabled(void);                                          /* :138 */
int  litenpu_set_cmd_ring_buffer(litenpu_hw_tile_desc_t *buf_64b_aligned,
                                 uint32_t capacity);                              /* :139 */
void litenpu_invalidate_baked_cache(void);                                        /* :140 */
```

Implementation: `software/src/litenpu_hw_dispatch.c:73-110`. `litenpu_set_cmd_ring_buffer(NULL, …)`
reverts to the HAL-provided default ring; a misaligned buffer returns `LITENPU_ERR_ALIGNMENT` and
`capacity == 0` returns `LITENPU_ERR_BOUNDS`. Both setters invalidate the baked-graph cache, as does
every successful `litenpu_init()`.

Ring sizing limits (`litenpu_abi.h:62-64`): order `5..16` (32 … 65536 descriptors of 64 B), default
order 10. Descriptor opcodes (`litenpu_abi.h:55-59`): `TILE`, `SET_BASE`, `NOP_FENCE`.

### 5.5 HAL vtable highlights

The HAL is a flat function namespace with two implementations
(`software/src/litenpu_hal_litex.c` for silicon, `software/src/litenpu_hal_sw.c` for host emulation).

| Function (`litenpu_hal.h`) | Purpose |
|---|---|
| `litenpu_hal_read_caps(litenpu_hw_caps_t *)` (`:436`) | Decode `CAPS0`/`CAPS1`/`DTYPE_MASK`/`FEATURE_MASK` into `abi_version`, `simd_k`, `lanes_n`, `dma_bytes`, `tile_m/n/k`, `num_engines`, `dtype_mask`, `feature_mask`, `onchip_arena_bytes` (`:300-313`). |
| `litenpu_hal_read_topology(litenpu_hw_topology_t *)` (`:437`) | `TOPOLOGY_INFO` → `mem_is_device_local`, `phys_addr_bits`, `cmdq_fifo_depth`, `max_ring_order`, `onchip_kb`, `vram_bytes` (`:315-323`). |
| `litenpu_hal_set_base_reg/get_base_reg` (`:438-439`) | Per-engine `BASE_REG[space_id]` programming (64-bit). |
| `litenpu_hal_ptr_to_dma_addr` / `_dma_loc` (`:443-444`) | Translate a CPU pointer to a DMA address, or to `(offset32, space_id)`. On-chip pointers are synthetic tags (`litenpu_hal.h:212-241`). |
| `litenpu_hal_run_tile` (`:449`) | Execute one `litenpu_tile_desc_t`, returning cycles/stall cycles. |
| `litenpu_hal_pack_hw_desc` (`:452`) | Pack a `litenpu_tile_desc_t` into the 64-byte `litenpu_hw_tile_desc_t`. |
| `litenpu_hal_cmdq_reset/configure_ring/submit_cmd_ring/submit_desc_batch[_ex]` (`:454-471`) | `CommandRing v2` control, W1C error handling, and batched submission. |
| `litenpu_hal_sync_for_device` / `_for_cpu` (`:472-473`) | Cache maintenance at DMA boundaries. |
| `litenpu_hal_get_perf` / `_reset_perf` (`:475-476`) | Cumulative telemetry. |
| `litenpu_hal_sched_get/set/add_pending`, `_get/set_table_base`, `_get/set_status`, `litenpu_hal_read_cycles32` (`:479-486`) | Scheduler CSR glue used by `LXSL` and the persistent daemon. |

Cache rules in silicon (`software/src/litenpu_hal_litex.c:12-14`): CPU→DMA is
`flush_cpu_dcache()` (+ range `flush_l2_cache()` when `CONFIG_L2_SIZE` is enabled); DMA→CPU is the
L2 flush followed by `flush_cpu_dcache()`. The soft core calls these only at graph/fallback
boundaries — never inside a tile loop.

### 5.6 `LXSL` scheduler API

```c
size_t litenpu_sched_sizeof(void);                                        /* scheduler.h:84 */
int    litenpu_sched_debug_level(void);                                   /* :87 */
void   litenpu_sched_set_log_putc(litenpu_scheduler_t *, litenpu_uart_putc_fn); /* :90 */
void   litenpu_sched_reset(litenpu_scheduler_t *);                        /* :93 */
int    litenpu_sched_init_table(litenpu_scheduler_t *, void *table_mem, size_t mem_bytes,
                                uint32_t capacity, uint32_t default_arena_addr,
                                uint32_t default_arena_bytes);            /* :96 */
int    litenpu_sched_attach(litenpu_scheduler_t *, void *table_mem, size_t max_bytes); /* :105 */
void   litenpu_sched_set_addr_base(litenpu_scheduler_t *, uintptr_t);     /* :111 */
void   litenpu_sched_set_running_hook(litenpu_scheduler_t *, litenpu_sched_hook_fn, void *); /* :114 */
int    litenpu_sched_add_job(litenpu_scheduler_t *, const litenpu_job_desc_t *spec,
                             uint32_t *slot_out);                         /* :120 */
int    litenpu_sched_remove_job(litenpu_scheduler_t *, uint32_t job_id, uint32_t *slot_out); /* :126 */
int    litenpu_sched_reclaim_finished(litenpu_scheduler_t *);             /* :132 */
int    litenpu_sched_step(litenpu_scheduler_t *, int *executed_slot_out); /* :135 */
int    litenpu_sched_run_forever(litenpu_scheduler_t *, litenpu_sched_hook_fn,
                                 void *user_data);                        /* :138 */
int    litenpu_sched_service_serial_once(litenpu_scheduler_t *, litenpu_uart_getc_fn,
                                         litenpu_uart_getc_fn, litenpu_uart_putc_fn); /* :144 */
int    litenpu_sched_poll_litex_uart(litenpu_scheduler_t *, void *);      /* :151 */
```

| Property | Value |
|---|---|
| Persistent LRU context cache | `LITENPU_SCHED_CTX_CACHE_SLOTS` = 4 (`scheduler.h:29`) — zero-reinit model switching |
| Max multi-I/O per job | `LITENPU_SCHED_MAX_MULTI_IO` = 32 (`:32`) |
| `LXSL` scratch | `LITENPU_SCHED_RX_SCRATCH_BYTES` = 1088 (1024-byte `WRITE_MEM` chunks) |
| Job states | `LITENPU_JOB_FREE/WRITING/PENDING/RUNNING/DONE/ERROR/CANCELLED` (`litenpu_abi.h:288-296`) |
| Job flags | `AUTO_FREE`, `NO_CMD_RING`, `MULTI_IO` (`litenpu_abi.h:299-302`) |
| Console verbosity | `LITENPU_SCHED_DEBUG_SILENT/INFO/PROFILE` (`litenpu_abi.h:310-316`) |

Scheduling rules: `litenpu_sched_step()` executes at most one `PENDING` job, ordered by
`priority` (higher first) with FIFO tie-breaking on `submit_seq` (`litenpu_job_desc_t`,
`litenpu_abi.h:474-491`). Removing a `RUNNING` job fails with `LITENPU_ERR_JOB_BUSY`; adding to a
full table fails with `LITENPU_ERR_JOB_TABLE_FULL`.

`LXSL` wire protocol (`litenpu_abi.h:271-285`): sync word `"LXSL"` (`0x4C58534C`), commands
`PING 0x01`, `LOAD_PKG 0x02`, `LOAD_IN 0x03`, `RUN 0x04`, `ACK 0x06`, `WRITE_MEM 0x10`,
`READ_MEM 0x11`, `ADD_JOB 0x12`, `REMOVE_JOB 0x13`, `QUERY_STATUS 0x14`, `SET_TABLE 0x15`,
`REBOOT 0x1F`, replies OR-ed with `0x80`. `NAK` shares the `0x15` code with `SET_TABLE` and is
distinguished by frame direction only.

Host-side counterpart: `deploy/transport.py` (`LXSLClient` with `ping`, `query_status`, `write_mem`,
`read_mem`, `add_job`, `remove_job`, `set_table`, `wait_until_idle`, `read_xadc`, `reboot`;
CLI sub-commands `load`, `status`, `read-mem`, `reboot`, `commands`, `xadc`).

### 5.7 Package binary ABI guarantees

> **Current tree vs target**: current package ABI is **v5** (`LITENPU_PKG_ABI_VERSION=5`,
> `LITENPU_PKG_ABI_VERSION_MIN=4`), with v4–v5 accepted as baseline until the Phase 4 v6-only
> compiler+loader switch. Frozen target (ADR-0010/0011/0012, E-02) is **v6-only**: exactly one
> immutable `ExecutionPlan`, versioned section directory/TLV (constants, tensor layout/quant,
> reloc/templates, NAMES), `hw_geometry` fingerprint, robust bounds/overlap/hash/CRC checks;
> Phase 3A freezes schema/validator + v4/v5 clean-reject negative tests (no v4/v5 accept fixtures);
> Phase 3B deletes legacy stack only; **Phase 4 removes v4/v5 accept paths** and requires
> end-to-end clean reject (`LITENPU_ERR_BAD_ABI`) with no v4/v5 fallback/accept fixtures. This
> section documents the current v5 baseline schema.

Header (`driver/include/internal/litenpu_package.h`; mirrored in `software/include/litenpu_abi.h`),
64 bytes, `_Static_assert`-checked:

| Field | Meaning |
|---|---|
| `magic` | `0x4E4E584C` `"LXNN"` |
| `abi_version` | Current tree `LITENPU_PKG_ABI_VERSION` = **5** (`4` accepted baseline until Phase 4 switch; target v6-only with v4/v5 clean reject) |
| `flags` | `[7:0]` required feature bits, `[15:8]` packed `simd_k` (0 = wildcard), `[31:16]` required on-chip KiB |
| `num_layers` | 64-byte `litenpu_layer_desc_t` records start at offset 64 |
| `arena_bytes` | activation arena size |
| `input_offset/bytes`, `output_offset/bytes` | legacy 1-in/1-out bindings |
| `tile_m/n/k` | int8; must match `CAPS1` |
| `reserved_u8` | `num_io_bindings` (`0..127`); 0 = legacy, no trailer |
| `input_dtype/output_dtype`, `input_zp/output_zp` | primary I/O |
| `weights_offset/bytes`, `epilogue_offset/bytes` | payload regions |
| `payload_crc32` | IEEE CRC32 over bytes `[64, total_bytes)` |

Canonical layout rule (single rule shared by packer, emulator, driver and firmware):

```text
base_end    = max(64 + 64*num_layers, weights_offset+weights_bytes, epilogue_offset+epilogue_bytes)
trailer_off = align_up(base_end, 64)
io_cnt      = (uint8_t)reserved_u8        # <= 127
total_bytes = trailer_off + io_cnt * 64
```

Package ABI v5 input-prepack contract (`litenpu_pkg_io_binding_t.reserved[0..3]`):

- `reserved[0]` = logical IO layout (`LITENPU_IO_LAYOUT_*`).
- `reserved[1]` = prepack kind: `0 = NONE`, `1 = CH_PAD_NHWC` (source logical rows `[rows, C]` →
  internal padded rows `[rows, row_stride_bytes]`, trailing channels filled with `reserved[2]`).
- `reserved[2]` = raw pad/fill byte (normally the input zero-point byte); `reserved[3]` = flags (0).
- For prepack bindings the external logical `byte_size` stays `rows * C * elem_bytes` while
  internal storage is `rows * row_stride_bytes`; `row_stride_bytes` is the padded channel stride.
  Runtime/session/emulator prepack logical input rows into the arena/staging with fused layout
  transpose and FP32 quantization where applicable; no graph CPU `PAD` layer is emitted. Legacy v4
  packages decode `reserved[1..3] == 0` as no-prepack and keep their graph CPU PAD fallback
  (current tree baseline until Phase 4 removes v4/v5 acceptance; target v6-only has no v4/v5
  fallback/fixtures).

Two independent version numbers must not be confused (`software/include/litenpu_abi.h:32-42`):

| Constant | Value | Applies to |
|---|---|---|
| `LITENPU_PKG_ABI_VERSION` | 5 | `.pkg.bin` layout (`litenpu_pkg_header_t.abi_version`); current baseline minimum accepted `4` until Phase 4 v6-only switch (target v6-only + v4/v5 clean reject) |
| `LITENPU_HW_ABI_VERSION` | 3 | Hardware `CAPS0[31:24]` (CSR + `HWTileDesc` layout), frozen RTL contract |

Other fixed ABI guarantees: `LITENPU_ALIGN_BYTES` = 64 (packages, arenas, BOs, ring entries),
`LITENPU_PHYS_ADDR_BITS` = 48 default, `litenpu_hw_tile_desc_t` is exactly 64 bytes
(`software/include/litenpu_hal.h`), and the legacy job table header/slot are 64 bytes with magic
`"LXJB"` and job ABI 2 (`software/include/litenpu_abi.h`; legacy deleted Phase 3B).

---

## 6. Minimal Recipes

All commands assume the repository root is the working directory and `source env.sh` has been run, so
`LITENPU_BUILD_DIR` (default `build`) is the only output location.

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
./demo/baremetal/build.sh --target "${TARGET:?Set TARGET to your bare-metal target script, for example targets/rk_xcku5p_litenpu_baremetal.py}" \
    --features CNN --onnx path/to/model_int8_qdq.onnx
openFPGALoader -c "${JTAG_CABLE:?Set JTAG_CABLE to your openFPGALoader cable, for example ft2232}" "${LITENPU_BUILD_DIR:-build}/demo_baremetal/fpga.bit"
litex_term "${UART_PORT:?Set UART_PORT to your serial device path}" --speed "${UART_BAUD:-115200}" \
    --serial-boot --images "${LITENPU_BUILD_DIR:-build}/demo_baremetal/boot.json"
```

The demo firmware (`demo/baremetal/main.c`) additionally uses the internal, allocator-free
`litenpu_runner_*` API for its zero-copy batch path: `litenpu_runner_create()`,
`litenpu_runner_run()`, `litenpu_runner_run_multi()`, `litenpu_runner_run_batch_bo()`
(`driver/include/internal/litenpu_runner.h:221-340`). Those symbols exist only in
`liblitenpu.a`/firmware builds, never in `liblitenpu.so`.

### 6.2 RISC-V Linux (`npu://`)

```sh
./demo/riscv_linux/build.sh --target "${TARGET:?Set TARGET to your RISC-V Linux target script, for example targets/rk_xcku5p_litenpu_riscv_linux.py}" \
    --features CNN --num-cores 1 --onnx path/to/model_int8_qdq.onnx
openFPGALoader -c "${JTAG_CABLE:?Set JTAG_CABLE to your openFPGALoader cable, for example ft2232}" "${LITENPU_BUILD_DIR:-build}/demo_riscv_linux/fpga.bit"
litex_term "${UART_PORT:?Set UART_PORT to your serial device path}" --speed "${UART_BAUD:-115200}" \
    --serial-boot --images "${LITENPU_BUILD_DIR:-build}/demo_riscv_linux/boot.json"
```

At the on-board shell (stage the model in the image and point `MODEL_PATH` at it):

```sh
demo_riscv_linux --uri npu://                 # zero-copy BO path, IRQs enabled
demo_riscv_linux --uri npu:// --user-buf      # plain heap buffers, runtime stages/syncs
demo_riscv_linux --uri npu:// --async --batch 4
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
./demo/pcie_linux/build.sh --reuse-soc-dir "${LITENPU_BUILD_DIR:-build}/pcie_soc"
sudo insmod "${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/litenpu_npu.ko"

# 3. Enumerate, self-test, run
"${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/litenpu_diag" --list
"${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/litenpu_diag" --uri npu://0
"${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/post_linux"   --uri npu://0 --post-dir "${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/post"
"${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/demo_pcie_linux" --uri npu://0 \
    --pkg "${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/models/model.pkg.bin" \
    --samples "${LITENPU_BUILD_DIR:-build}/demo_pcie_linux/models/samples.bin" \
    --zero-copy --async --group-wait --batch 4 --iters 50
```

Async pipelining in C:

```c
litenpu_async_handle_t h[4];
for (unsigned i = 0; i < 4u; ++i)
    litenpu_session_run_async(sess, &in[i], num_in, &out[i], num_out, &h[i]);
for (unsigned i = 0; i < 4u; ++i)
    while (litenpu_session_poll(sess, h[i]) == LITENPU_POLL_PENDING) { /* backoff */ }
for (unsigned i = 0; i < 4u; ++i)
    litenpu_session_wait(sess, h[i], 0u, &stats[i]);
```

---

## 7. Framework Adapters

Both adapters convert framework-owned tensors into `litenpu_tensor_view_t` with
`layout = LITENPU_IO_LAYOUT_LOGICAL`, which is what enables transparent FP32→INT8/UINT8
quantisation and `NCHW↔NHWC` / `NCL↔NLC` transposition inside the session.

### 7.1 ONNX Runtime (`liblitenpu_ort.so`)

| Item | Value |
|---|---|
| Custom op domain / name | `com.litenpu` / `LiteNPUSubgraph` (`adapters/onnxruntime/litenpu_ort_custom_op.h:32-33`) |
| Registration entry point | `OrtStatus *RegisterCustomOps(OrtSessionOptions *, const OrtApiBase *)` |
| Direct C kernel API | `litenpu_ort_custom_op_create/compute/destroy/last_error/num_inputs/num_outputs`, `litenpu_ort_get_custom_op_descriptor()` (`:272-293`) |
| Node attributes | `device_uri` (overrides `LITENPU_DEVICE_URI`), `fallback_policy` (`disabled` default, `auto_cpu`/`auto`, `force_cpu`; `adapters/onnxruntime/litenpu_ort_custom_op.c:376-395`) |
| Python partitioner | `adapters/onnxruntime/ep_partitioner.py` → `partition_onnx_for_litenpu(model, hw_config, fallback_policy="disabled", min_nodes=1, device_uri=None)` |
| Host runners | `ort_plugin_runner_c` (no ORT SDK needed) and `ort_runner` (needs the ORT C++ SDK) |
| Domain lifetime | `litenpu_ort_custom_op_release_domains()`; the plugin is linked `-z nodelete` |

Device resolution order inside the plugin: explicit `device_uri` → `LITENPU_DEVICE_URI` →
`npu://`, `baremetal://` → `mock://` only with `LITENPU_ALLOW_MOCK_FALLBACK=1` in a test build
compiled with `LITENPU_ENABLE_MOCK_BACKEND=1`
(`adapters/onnxruntime/litenpu_ort_custom_op.c:95-130`). Unsupported operators are left as ordinary
ORT nodes on the CPU execution provider.

### 7.2 ExecuTorch (`liblitenpu_et.a`)

| Item | Value |
|---|---|
| C++ backend | `litenpu::executorch::LiteNPUBackend` (`init`/`execute`/`destroy`/`last_error`/`num_inputs`/`num_outputs`) |
| ExecuTorch `BackendInterface` | `litenpu::executorch::LiteNPUETBackend`, registered by `litenpu_et_register_backend()` when built against ExecuTorch headers (`EXECUTORCH_HEADER_AVAILABLE`) |
| Delegate payload | 16-byte `ETLT` header + `.pkg.bin`: `magic 0x544C5445`, `version 1`, `payload_len`, `flags` (bits `[23:16]` = fallback policy) |
| Compile-spec keys | `device_uri`, `fallback_policy`, `timeout_ms`, `enable_hw_baking` (`preferred_core` is accepted but ignored) |
| AOT export | `adapters/executorch/aot_partitioner.py`: `LiteNPUPartitioner`, `export_to_litenpu_pte(...)`, `compile_subgraph_to_delegate_blob`, `unpack_delegate_blob` |
| Runtime build | `adapters/executorch/build_et_runtime.sh --arch {x86_64,rv32ima} --driver-dir ... --output-dir ...` |

Both adapters therefore share one conversion boundary: framework tensors → `litenpu_tensor_view_t`
(dtype mapping, `LOGICAL` layout, `scale`/`zero_point`), then `litenpu_session_run()`; outputs are
dequantised and re-laid-out on the way back.

---

## 8. Threading, Async, Zero-Copy and Timeouts

### 8.1 Concurrency model

> **Target contract (ADR-0007, frozen Phase 2; behavior Phase 5)**: public execution concurrency
> unit is `litenpu_context_t` (execution context; internal names `runner`/slot only). N contexts on
> one immutable model are concurrent-safe; operations within one context are in-order; concurrent
> submit on the same context returns `LITENPU_ERR_BUSY` (no silent queue/implicit lock); no explicit
> stream. Thread-safety matrix: device concurrent-safe (backend lock), model concurrent read-only
> safe, context NOT thread-safe (one per thread), BO sync concurrent-safe but content access not
> guaranteed. `litenpu_session_t` remains stable 1-context sugar. Current tree still exports
> session-centric behavior below; Phase 5 implements the context semantics and Phase 6 moves
> adapters to contexts.

| Scope | Guarantee (current tree; target context semantics per ADR-0007) |
|---|---|
| One session, several threads | Serialised by a per-session mutex when `session_cfg.thread_safe` is true (`litenpu_session.c:939-949`) and the platform hooks provide mutexes. |
| Several sessions, one device | Independent; the device has its own lock for BO/job metadata. |
| Several processes | Kernel backend only: per-fd BO isolation, `per_fd_quota_bytes` sysfs knob, cleanup on exit/`SIGKILL`. |
| Bare-metal | Single context (`baremetal://` open returns `LITENPU_ERR_BUSY` if already open); static pools for models/sessions/delegates are 4 each, async slots 4 without a host allocator, 8 with one (`driver/common/litenpu_session.c:39-61`). |

### 8.2 Async and batching

* `run_async()` gives real overlap only for single-segment pure-HW graphs; otherwise it degrades to a
  synchronous run plus a replayable handle. Use `litenpu_runner_is_pure_hw_single_seg()` (internal) or
  simply check whether `poll()` already returns `DONE`.
* Overlap depth is the model's arena-slot count, capped at 8. Exceeding it returns
  `LITENPU_ERR_BUSY`; treat that as backpressure signal, not an error to abort on.
* `run_batch()` streams work through that same window; it does not need `num_items <= 8`.
* Batch flags: `DMA_COHERENT_IO` tells the runtime the buffers are already device-coherent (skip
  per-frame sync); `SPREAD`/`GROUP_WAIT` are accepted and validated but not forwarded by the session
  layer (`litenpu_session.c:2867`).

### 8.3 Zero-copy rules

| Condition | Requirement |
|---|---|
| `view.bo != NULL` | `bo_offset` 64-byte aligned; `bo_offset + byte span <= litenpu_bo_size(bo)`; no ONCHIP BO; view must be contiguous, non-quantised, no layout transform to stay zero-copy (`litenpu_session.c:1263-1275,1426-1438,2047-2053`). |
| Strided or FP32 view | A host-visible `data` pointer is mandatory (`"Staged/quantized tensor view requires host data pointer"`), so the runtime can pack/quantise into its staging buffer. |
| Output views | Written back through staging when strided, quantised or layout-transformed; contiguous raw views are written in place. |
| `INT4`/`UINT4` views | Only contiguous (all-zero `byte_strides`), byte count must equal `info.byte_size`, and `((elems+1)>>1)` must match it. |

### 8.4 Cache synchronisation

* Device/library path: sync is done by the backend (`mem_sync64`) — you only call
  `litenpu_bo_sync()` / `litenpu_bo_sync_range()` when you hand memory back and forth yourself.
* Bare-metal with raw pointers (no BO): call `litenpu_hal_sync_for_device()` before a run and
  `litenpu_hal_sync_for_cpu()` after, exactly at graph boundaries.
* Never flush inside a tile loop: the runtime batches placement of syncs and reports
  `cache_sync_count` / `cache_sync_cycles` in the stats.
* Native-port DMA bypasses both the VexRiscv D-Cache and the LiteX L2, which is why the L2 flush is
  part of `sync_for_device`/`sync_for_cpu` when `CONFIG_L2_SIZE` exists.

### 8.5 Timeouts and watchdog

| Knob | Where | Behaviour |
|---|---|---|
| `default_timeout_ms` | device cfg, `5000` | Default for fence waits when a call passes `0`. |
| `timeout_ms` | model/session cfg | Overrides the device default for that model/session. |
| `timeout_ms` argument | `litenpu_session_wait()` | `0` = use session timeout. |
| `dma_timeout_cycles` | device cfg, `0x00100000` | Hardware DMA timeout CSR value (with `override_dma_timeout`). |
| `watchdog_stall_ms` | device cfg, `0` | No-progress window; when the ring read pointer **and** `PERF_CYCLES` both stall for this long, the core is declared hung, `watchdog_resets`/`dma_timeout_count` increment, the core is reset, and the waiter gets `LITENPU_ERR_HAL_TIMEOUT` (`driver/common/litenpu_scheduler.c:2409-2443`). `0` means "same as the wait timeout". |

A timed-out wait leaves the async slot retryable if the core is still progressing; a hard stall drops
the slot and returns `LITENPU_ERR_HAL_TIMEOUT` with `litenpu_session_last_error()` set to
`"Async wait timed out"`.

### 8.6 Common failures and what they mean

| Symptom | Likely cause / next step |
|---|---|
| `LITENPU_ERR_NOT_FOUND` (-22) on `npu://1` or a BDF | Strict by design: the card/BDF is absent. `litenpu_diag --list` to enumerate. |
| `LITENPU_ERR_HW_CAPS_MISMATCH` (-8) at `session_create` | Package `simd_k`/tile geometry differs from the bitstream, a required feature bit is missing, or `FALLBACK_DISABLED` was requested for a model with non-accelerable layers. Compare `litenpu_get_device_info()` with the `.pkg.bin` header. |
| `LITENPU_ERR_BAD_ABI` (-4) at `open` | Bitstream hardware ABI ≠ 3; re-flash a matching bitstream. |
| `LITENPU_ERR_BAD_ABI` at `model_load` | `.pkg.bin` built for an unsupported package ABI (current tree accepts `4..5`; after the Phase 4 v6-only switch only v6 is accepted and v4/v5/unknown are cleanly rejected). |
| `LITENPU_ERR_CRC_MISMATCH` (-6) | Truncated/partially uploaded package, or text-mode transfer corruption. Re-upload and compare sizes. |
| `LITENPU_ERR_ARENA_TOO_SMALL` (-7) | Bare-metal arena smaller than `hdr->arena_bytes`. |
| `LITENPU_ERR_ALIGNMENT` (-2) | `bo_offset` not 64-byte aligned, or bare-metal package/arena not 64-byte aligned. |
| `LITENPU_ERR_BOUNDS` (-14) on a view | `shape` product × element size ≠ `info.byte_size`, or offset+size exceeds the BO. |
| `LITENPU_ERR_UNSUPPORTED_DTYPE` (-10) | View dtype is neither the model dtype nor FP32 (for INT8/UINT8 models). |
| `LITENPU_ERR_POOL_EXHAUSTED` (-21) | Static pool full (no host allocator): too many models/sessions/delegates, or too many layers/IO for static arrays. |
| `LITENPU_ERR_BUSY` (-23) | All async arena slots busy, `litenpu_bo_free()` on a BO with `ref_count > 1`, or double-wait on a handle. |
| `LITENPU_ERR_NOT_FOUND` (-22) on `uio://`, `linux_uio://`, `devmem://`, `pcie://`, `pcie_linux://` | These legacy Linux bring-up schemes were removed per ADR-0004; migrate to `npu://` over `litenpu_npu.ko`. |
| Non-zero `cpu_fallback_layers` | Working as configured, but the layer was not accelerated; check feature bits, op coverage, and dtype (UINT8 needs `POINTWISE`). |

---

## 9. Kernel UAPI Summary

Applications should not use ioctls directly; the table documents what `npu://` exposes so that
platform bring-up can be reasoned about. Full definitions: `driver/kernel/include/uapi/litenpu.h`.

| Group | Requests |
|---|---|
| Device | `NPU_IOC_QUERY_DEVICE`, `NPU_IOC_QUERY_STATS` |
| BOs | `NPU_IOC_BO_CREATE`, `_DESTROY`, `_MAP`, `_SYNC`, `_IMPORT_DMABUF`, `_EXPORT_DMABUF` |
| Graphs | `NPU_IOC_GRAPH_CREATE` (immutable 64-byte descriptors + relocations + `required_features`), `_GRAPH_DESTROY` |
| Execution | `NPU_IOC_SUBMIT`, `_SUBMIT_BATCH`, `_WAIT` |

Fixed limits: `NPU_UAPI_ABI_VERSION` = 1, 8 cores, 8 space bindings, 65536 descriptors, 4096
relocations, 1024 submits/batch, 4096 repeats. Bindable spaces are 1..6 (`WEIGHTS`, `ARENA`, `INPUT`,
`OUTPUT`, `AUX_KV`, `LUT`); BO flags `HOST_RW`/`DEVICE_ONLY`/`RING_HINT`; sync directions
`TO_DEVICE`/`FROM_DEVICE`; priorities `LOW`/`NORMAL`/`HIGH`; submit flags `SINGLE_TILE`,
`KEEP_BASES`; batch flags `SPREAD`, `GROUP_FENCE`. Physical addresses, CSRs and core IDs are never
exposed to user space — the driver validates and rewrites descriptors.

---

## 10. Documentation Drift (Verified Against Source)

These are the places where existing docs described something different from what the code compiles.
They are listed here so readers are not misled; item 1 was corrected in the Phase 2 documentation
update (`demo/riscv_linux/README.md` now uses public `litenpu_get_device_info()`).

1. **`demo/riscv_linux/README.md` formerly used internal-only API names (corrected).**
   It previously documented `litenpu_get_core_caps()`, `litenpu_bo_dev_addr()` and a
   `litenpu_tensor_view_t.phys_addr` / `LITENPU_DEV_ADDR_INVALID` field. None of these exist in the
   public `driver/include/litenpu.h`: the public view exposes the same 8 bytes as the opaque
   `_reserved_hw0` (`driver/include/litenpu.h:343`), and the named field plus
   `litenpu_bo_dev_addr()` are only in `driver/include/internal/`
   (`litenpu_session.h:132,151`, `litenpu_bo.h:231-234`). The README now uses public
   `litenpu_get_device_info()`/`litenpu_get_num_cores()`; internal `litenpu_get_core_caps()` is
   static-link only and not in `liblitenpu.so`/`driver/liblitenpu.map`. The demo itself includes only
   `litenpu.h` and never calls `litenpu_get_core_caps()` — only the internally-linked
   `demo/app_common/litenpu_demo_suite.c` does.

2. **Legacy Linux bring-up URI wording is obsolete after ADR-0004.**
   The former `backend_pcie.c` and `backend_linux_uio.c` sources were deleted in Phase 1; any
   historical note describing BAR0/VRAM vtable support for `pcie://` or UIO mapping details for
   `uio://` no longer applies. `npu://` over `litenpu_npu.ko` is the sole Linux production backend.

3. **`LITENPU_BATCH_FLAG_SPREAD` / `LITENPU_BATCH_FLAG_GROUP_WAIT` are accepted but inert in the
   session layer.** `litenpu_session_run_batch()` validates all three flags but forwards only
   `LITENPU_RUNNER_FLAG_DMA_COHERENT_IO` (`driver/common/litenpu_session.c:2858-2867`). The kernel
   UAPI does have real `NPU_BATCH_SPREAD` / `NPU_BATCH_GROUP_FENCE` bits
   (`driver/kernel/include/uapi/litenpu.h:68-70`), so the two flag vocabularies are not equivalent
   today even though the names suggest otherwise.

4. **`demo/baremetal/README.md:63,66` shows a stale two-argument `litenpu_bo_sync()`.**
   The handshake description calls `litenpu_bo_sync(in_bo, LITENPU_SYNC_FROM_DEV)` /
   `litenpu_bo_sync(out_bo, LITENPU_SYNC_TO_DEV)`, but the current declaration takes the device first:
   `int litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)`
   (`driver/include/litenpu.h:428`, implementation `driver/common/litenpu_bo.c:1405`). Any code
   copied from that paragraph will not compile against the current header.

Items that were checked and found **consistent** (no action needed): the `npu://` URI forms in
`driver/README.md:85-90` and `demo/README.md` match `backend_npu_dev.c:273-366` exactly (including
`npu://npuN` and `bdf=` forms); `driver/README.md:29` matches the Makefile's
`${LITENPU_BUILD_DIR:-build}/driver` default; and the `npu://`-only IRQ/MSI claim in
`demo/pcie_linux/README.md` matches `backend_npu_dev.c` using the kernel ops table
(`driver/backends/backend_npu_dev.c:1341`).
