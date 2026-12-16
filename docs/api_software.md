# LiteNPU Software & Runtime API Reference

Reference for software APIs a LiteNPU deployment touches: the public C11 library
(`liblitenpu`), the internal/static-link runtime API, the Linux kernel UAPI, the framework
adapters, and the package binary ABI shared with firmware and the production PCIe boot ROM.
The production runtime lives in `driver/`; the former soft-core runtime was removed in the
Phase 3B clean build (Phase 0/1/2/3A/3B committed at `899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`).
**Phase 4 implementation status (working tree; independently verified PASS; ready for the Phase 4
commit — no commit hash claimed):** v6-only compiler/loader implementation is complete and
independently verified: `V-STATIC-P4` PASS zero remaining defects
(`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates
`git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile,
no RTL/target changes all PASS) and `V-SIM-P4` PASS
(`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final
emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin`
unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in
`LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix
3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix
prod/mock/kernel/RV32/boot ROM syntax; no board tests/no large `migen.sim`). Full 41/41 3-tier
sweep passes, required-5/W4 proxies pass, 63 test files, one documented opt-in skip. Phase 4 C
runtime supports v6 load/info/IO/capability/admission/binding with zero-allocation loader;
production execution APIs return deterministic `-9 LITENPU_ERR_UNSUPPORTED_OP` pending Phase 5.

Sources of truth used for this document (paths relative to the repository root):

| Area | Authoritative file |
|---|---|
| Public user-space C11 ABI | `driver/include/litenpu.h` |
| Internal (static-link only) API | `driver/include/internal/*.h` (`litenpu_bo.h`, `litenpu_package.h`, `litenpu_plan.h`, `litenpu_reloc.h`, `litenpu_plan_loader.h`, `litenpu_context.h`, `litenpu_profile.h`, `litenpu_backend.h`, ...) |
| Kernel UAPI (ioctl) | `driver/kernel/include/uapi/litenpu.h` |
| Package / I/O binary ABI | `driver/include/internal/litenpu_plan.h` / `litenpu_plan_loader.h` / `litenpu_reloc.h` / `litenpu_package.h` (v6-only schema; `software/include/litenpu_abi.h` mirrors the v6-only ABI/boot-ROM constants) |
| Retained production `software/` headers | `software/include/litenpu_abi.h`, `software/include/litenpu_hal.h` |
| Production PCIe boot ROM | `software/pcie_boot_rom/` (`litenpu.software.get_boot_rom_dir()`) |

`litenpu.software` exposes only `get_include_dir()` (for `software/include`) and
`get_boot_rom_dir()` (for `software/pcie_boot_rom`). Clean-build Phase 4 artifacts accept only
v6 packages and are not compatible with pre-3B bitstreams or `.pkg.bin` packages; rebuild both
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
  (`driver/include/litenpu.h`); only the public header is installed. Phase 2 freezes the public
  opaque `litenpu_context_t` execution-context typedef/API shape per ADR-0007 (full behavior
  Phase 5); `litenpu_session_t` remains stable sugar over one implicit context.
* **Tensor binding / layout / quantisation boundary** — `litenpu_tensor_view_t`
  (`driver/include/litenpu.h:344-356`, including `litenpu_tensor_view_init()`).
* **Status codes and capability bits** — `LITENPU_ERR_*` / `LITENPU_FEAT_*`
  (`driver/include/litenpu.h:39-80`).
* **Scheduling model** — Phase 4 current tree: immutable v6 model + zero-allocation loader/binder
  (`driver/common/litenpu_plan_loader.c/.h`) views + per-thread session; production execution
  APIs deterministically return `-9 LITENPU_ERR_UNSUPPORTED_OP` pending Phase 5 (no production
  serial executor/context/scheduler/BO allocation yet). Phase 5 target: immutable model +
  `litenpu_context_t` execution contexts (N contexts concurrent-safe, same context in-order,
  concurrent submit returns `LITENPU_ERR_BUSY`, no explicit stream) executing compiler-emitted
  immutable `ExecutionPlan` steps in declared order with reloc patch and `engine_id`
  classification only (ADR-0007/0011/0013).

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
| Bare-metal firmware (RV32 demo) | `-I driver/include -I driver/include/internal -I driver/common -I <soc>/software/include -I <soc>/software/include/generated` | `driver/common/*.c` + `driver/backends/backend_baremetal.c` (see `demo/baremetal/Makefile`) |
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
| Package I/O records (`V6IoRecord` in LCP2 `CONSTANTS`) | 127 | `spec/plan_contract.json` (`limits.max_io`; `LP_MAX_IO` in `litenpu_plan_contract_gen.h`) |
| Plan steps (`lp_step_t`) | 4096 | `spec/plan_contract.json` (`limits.max_steps`; `LP_MAX_STEPS`) |
| Per-step templates (`HWTileDesc` bytes) | 65536 | `spec/plan_contract.json` (`limits.max_template_bytes`; `LP_MAX_TEMPLATE_BYTES`) |
| Alignment: packages, arenas, BOs, `bo_offset`, ring entries | 64 bytes | `software/include/litenpu_abi.h:44-45` |
| `CommandRing v2` order / default | 5..16 (`32 … 65536` descriptors), default 10 | `software/include/litenpu_abi.h:80-83` |
| Fence wait timeout default | 5000 ms | `driver/common/litenpu_internal.h:82-83` |
| Hardware DMA timeout default | `0x00100000` cycles | `software/include/litenpu_abi.h:50-51` |
| In-flight async runs per session | 8 | `driver/common/litenpu_session.c:59` |
| Zero-malloc pools: models / sessions / delegates | 4 / 4 / 4 | `driver/common/litenpu_session.c:39-51` |
| Static I/O arrays without a host allocator | 16 per model/session | `driver/common/litenpu_session.c:53-55` |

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
| `LITENPU_ERR_BAD_PACKAGE` | `-26` | Malformed package section/TLV |
| `LITENPU_ERR_BAD_PLAN` | `-27` | Invalid execution plan |
| `LITENPU_ERR_PLAN_COUNT` | `-28` | Package must contain exactly one execution plan |

The same enumeration is mirrored in the retained production headers
`software/include/litenpu_abi.h` / `software/include/litenpu_hal.h`, so a status returned by
firmware or the production PCIe boot ROM is directly comparable with `litenpu_strerror()`.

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

**`litenpu_io_info_t`** (`litenpu.h:298-312`) — one entry per v6 `V6IoRecord`, decoded from the
LCP2 `CONSTANTS` `io_records` region: `direction`, `dtype`, `zp` (int8), `ndim`, `arena_offset`,
`byte_size`, `row_stride_bytes`, `scale` (float), `shape[4]`, `name[25]` (NUL-terminated),
`layout`, `prepack_kind` (`LITENPU_IO_PREPACK_*`; v6 `CH_PAD_NHWC`), `prepack_pad_value` (raw
fill byte). Sizes are in bytes and `shape` holds at most 4 logical dimensions (channels-last
order). No v5 trailer record exists.

**`litenpu_model_info_t`** (`litenpu.h:314-321`): `num_layers` = v6 plan `step_count`,
`required_features` = v6 package header `required_features`, `total_arena_bytes` =
plan `total_arena_bytes`, `onchip_arena_bytes` = plan `total_onchip_bytes` requirement,
`num_inputs`/`num_outputs` = v6 `V6IoRecord` input/output counts (`driver/common/litenpu_session.c:662-704`).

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

**`litenpu_run_stats_t`** (`litenpu.h:391-401`) — Phase 4 execution placeholders zero `stats_out`
and return `-9 LITENPU_ERR_UNSUPPORTED_OP`; Phase 5 will fill it on every run variant (target
field semantics):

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

`litenpu_model_load_buffer()` validates the package against the selected device core (v6-only;
`preferred_core` or first compatible core for `LITENPU_CORE_ANY`) through
`litenpu_drv_v6_load_for_device()` / `lp_pkg_load_and_validate()` / `lp_pkg_check_admission()`
(`driver/common/litenpu_session.c:428-640`):

1. `dev`/`pkg_blob`/`model_out` non-NULL → else `LITENPU_ERR_NULL_PTR`; `pkg_bytes > 32-bit` →
   `LITENPU_ERR_BOUNDS`.
2. Effective config defaults (`copy_pkg_blob = (host_alloc != NULL)` when `cfg == NULL`).
3. Core selection/device caps: `num_cores != 0`; explicit `preferred_core` in range; each candidate
   core's 7-field `hw_geometry` (`tile_m/n/k`, `simd_k`, `lanes_n`, `dma_bus_width`,
   `onchip_arena_bytes`) and `required_features` must match package pairing.
4. v6 package header/ABI: bad magic → `LITENPU_ERR_BAD_MAGIC`; **only `abi_version == 6` is
   accepted**; v4/v5/unknown/future versions → `LITENPU_ERR_BAD_ABI` before payload parsing;
   short/truncated → `LITENPU_ERR_PKG_TRUNCATED`.
5. Section directory/CRC/hash/plan validation: bounds/overlap/alignment/duplicate/unknown sections,
   exactly one `EXEC_PLAN` (`LITENPU_ERR_PLAN_COUNT` for 0/>1), payload CRC32
   (`LITENPU_ERR_CRC_MISMATCH`), per-section FNV-1a64 hashes, plan schema/plan-cardinality/
   relocation/geometry-hash/feature gates (`LITENPU_ERR_BAD_PACKAGE`/`BAD_PLAN`/`BOUNDS`/
   `HW_CAPS_MISMATCH` as applicable; active `tile_loop.pipe_depth > 0` → `UNSUPPORTED_OP`).
6. Admission: immutable model residency > device memory → `LITENPU_ERR_NO_MEM`; plan on-chip
   requirement > per-core on-chip capacity → `LITENPU_ERR_ARENA_TOO_SMALL`.
7. LCP2 `CONSTANTS` metadata + `V6IoRecord` decoding: `record_count == step_count`, IO count vs
   plan `num_inputs/num_outputs`, directions/dtypes/names/bounds validated (`BAD_PACKAGE`/`BOUNDS`);
   model/IO metadata populated. `copy_pkg_blob` without a host allocator → `LITENPU_ERR_NO_MEM`.
8. Allocate model handle/IO arrays (host heap or static pools) → `LITENPU_ERR_POOL_EXHAUSTED` on
   pool exhaustion; optional package copy (`copy_pkg_blob`).

`litenpu_session_create()` calls `litenpu_runner_create()` (`driver/common/litenpu_runner.c:202-...`),
which repeats the same v6 load/validation/admission for the session's selected core, stores
immutable views/LCP2 metadata and v6-derived IO info and layer accounting (`num_layers`, `hw_layers`,
`cpu_layers`), and allocates no device BOs/context/scheduler/executor in Phase 4. All production
execution APIs return `-9` deterministically; Phase 5 implements the serial executor/context/
scheduler per ADR-0011/0013.

The package ABI and validation contract are shared with firmware and the production PCIe boot ROM — see [§5](#5-package-binary-abi-guarantees).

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

**Phase 4 execution boundary (current tree):** `litenpu_session_create()`/`destroy()` and
session/model metadata APIs work on v6 models. Production inference execution is Phase 5-deferred:
`litenpu_session_run()`, `litenpu_session_run_async()`, `litenpu_session_run_batch()` and
`litenpu_bm_model_run_batch()` validate null/count/flags arguments and then deterministically
return `LITENPU_ERR_UNSUPPORTED_OP` (`-9`), setting `litenpu_session_last_error()` to
`"v6 production executor deferred to Phase 5"` (async handle output is zeroed). `poll()`/`wait()`
operate on async slot bookkeeping and return `LITENPU_ERR_JOB_NOT_FOUND` for unknown handles.
The following legacy/detailed runtime execution behavior is **Phase 5 target/historical**
(not active Phase 4 execution semantics), documented for API continuity:

* `num_in`/`num_out` must equal `litenpu_model_num_inputs/outputs()`, else
  `LITENPU_ERR_INVALID_ARG` with `"Input/output tensor count mismatch"`.
* `litenpu_session_last_error()` returns a session-local message set by the last failing call;
  it is cleared on success.
* (Phase 5 target) `run_async()` opportunistic async/sync behavior, up to 8 arena slots,
  `LITENPU_ERR_BUSY` on exhaustion.
* (Phase 5 target) `poll()` returns `LITENPU_POLL_DONE` / `LITENPU_POLL_PENDING`, or the run's
  error code, or `LITENPU_ERR_JOB_NOT_FOUND` for an unknown/stale handle.
* (Phase 5 target) `wait()` timeout/retry/double-wait and output unpack/write-back semantics.
* (Phase 5 target) `run_batch()` flags (`DMA_COHERENT_IO`, `SPREAD`, `GROUP_WAIT`), in-flight
  window, and aggregated stats. In Phase 4 `run_batch()` rejects invalid `num_items`/flags with
  `LITENPU_ERR_INVALID_ARG` and otherwise returns `-9`.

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

In Phase 4 the delegate loads v6 packages and validates the `ETLT` header/metadata; `litenpu_delegate_execute()` delegates to `litenpu_session_run()` and therefore returns deterministic `-9 LITENPU_ERR_UNSUPPORTED_OP` (with `"Phase 5"` in `litenpu_delegate_last_error()` via the session) until the Phase 5 executor lands. The same Phase 4 deferral applies through the ORT/ExecuTorch adapter execution paths.

---

## 4. Device URIs and Backend Behaviour

Scheme matching is case-insensitive and happens before backend open
(`driver/common/litenpu_bo.c:138-195`).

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

Query/authority parsing: `driver/backends/backend_npu_dev.c:273-366`; `bdf` normalisation uses
`litenpu_linux_normalize_bdf()`. Multiple class entries for the same BDF resolve to the
lexicographically smallest name (`:236-243`).

### 4.2 Removed Linux bring-up schemes

The former Linux bring-up backends and their source files were removed in Phase 1 (ADR-0004);
`litenpu_open_uri()` resolves those removed schemes cleanly to `LITENPU_ERR_NOT_FOUND`. Use `npu://`
over `litenpu_npu.ko` for both RISC-V Linux and PCIe-host deployments.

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

## 5. Package Binary ABI Guarantees

> **Phase 4 runtime note:** Phase 4 C runtime supports v6 package load, model/IO metadata,
> capability/geometry/admission validation, and loader/binding/reloc patching (zero-allocation
> `litenpu_plan_loader.c/.h`). Production inference execution, context/scheduler/BO ownership,
> baking, and runtime prepack staging are Phase 5 work; until then public execution APIs return
> deterministic `LITENPU_ERR_UNSUPPORTED_OP` (`-9`). The C mock backend/default `CommandRing`
> minimal real-`HWTileDesc` 0-ULP probe lives in `test/test_plan_executor_serial.py`.

> **Current tree (Phase 4 v6-only implementation; working tree; independently verified PASS
> `V-STATIC-P4`/`V-SIM-P4`; ready for the Phase 4 commit, no commit hash claimed):** package ABI is **v6-only**
> (`LITENPU_PKG_ABI_VERSION=6`; no `PKG_ABI_VERSION_MIN`). Exactly one immutable `ExecutionPlan`
> is carried in a versioned section directory/TLV; v4/v5/unknown/future versions are rejected
> before payload parsing with deterministic `LITENPU_ERR_BAD_ABI`. The v5 64-byte
> `litenpu_pkg_header_t`/`litenpu_layer_desc_t` table/IO-binding trailer/input-prepack
> `litenpu_pkg_io_binding_t`/`litenpu_pkg_layout64()` acceptance readers and `serialize_package`
> are removed; only clean-reject negative tests for old-version/corrupt blobs remain (no v4/v5
> acceptance fixtures). This section documents the current v6 schema; see
> `spec/plan_contract.json` and `driver/include/internal/litenpu_plan.h` for exact wire fields.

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

> **Phase 4 execution note:** the recipes below show the full intended API flow. In the Phase 4
> tree, v6 package load, model/IO info, session creation, and capability/admission checks succeed,
> but `litenpu_session_run*()` / runner run APIs deterministically return `-9 UNSUPPORTED_OP`
> (`"v6 production executor deferred to Phase 5"`) until the Phase 5 executor/context/scheduler
> lands. On-board demo execution therefore requires the Phase 5 runtime; Phase 4 verification uses
> the host v6 harness, C loader/validator probes, and the C mock CommandRing minimal probe.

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

The bare-metal demo links only `driver/common` + `driver/backends/backend_baremetal.c` (see
`demo/baremetal/Makefile`). `demo/baremetal/main.c` additionally uses the internal, allocator-free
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
dequantised and re-laid-out on the way back. In the Phase 4 tree both adapters load/inspect v6
packages and validate metadata/URIs, while execution paths deterministically surface the Phase 5
deferral (`-9 UNSUPPORTED_OP`).

---

## 8. Threading, Async, Zero-Copy and Timeouts

### 8.1 Concurrency model

> **Target contract (ADR-0007, frozen Phase 2; behavior Phase 5)**: public execution concurrency
> unit is `litenpu_context_t` (execution context; internal names `runner`/slot only). N contexts on
> one immutable model are concurrent-safe; operations within one context are in-order; concurrent
> submit on the same context returns `LITENPU_ERR_BUSY` (no silent queue/implicit lock); no explicit
> stream. Thread-safety matrix: device concurrent-safe (backend lock), model concurrent read-only
> safe, context NOT thread-safe (one per thread), BO sync concurrent-safe but content access not
> guaranteed. `litenpu_session_t` remains stable 1-context sugar. In the Phase 4 tree the public
> session/delegate APIs exist but production execution is Phase 5-deferred (`-9`); Phase 5
> implements the context/scheduler/executor semantics and Phase 6 moves adapters to contexts.

| Scope | Guarantee (current tree; target context semantics per ADR-0007) |
|---|---|
| One session, several threads | Serialised by a per-session mutex when `session_cfg.thread_safe` is true (`litenpu_session.c:939-949`) and the platform hooks provide mutexes. |
| Several sessions, one device | Independent; the device has its own lock for BO/job metadata. |
| Several processes | Kernel backend only: per-fd BO isolation, `per_fd_quota_bytes` sysfs knob, cleanup on exit/`SIGKILL`. |
| Bare-metal | Single context (`baremetal://` open returns `LITENPU_ERR_BUSY` if already open); static pools for models/sessions/delegates are 4 each, async slots 4 without a host allocator, 8 with one (`driver/common/litenpu_session.c:39-61`). |

### 8.2 Async and batching

> **Phase 4 execution deferral:** `run()` / `run_async()` / `run_batch()` / runner run* /
> delegate execute return deterministic `-9 LITENPU_ERR_UNSUPPORTED_OP` after argument validation
> until Phase 5 implements the production v6 serial executor/context/scheduler. The bullets below
> describe Phase 5 target (and historical pre-Phase-4 runtime) semantics, not active Phase 4
> execution behavior.

* (Phase 5 target) `run_async()` gives real overlap only for single-segment pure-HW graphs;
  otherwise it degrades to a synchronous run plus a replayable handle. In Phase 4
  `litenpu_runner_num_arena_slots()` returns `0` and `litenpu_runner_is_pure_hw_single_seg()`
  returns `false` until Phase 5.
* (Phase 5 target) Overlap depth is the model's arena-slot count, capped at 8. Exceeding it returns
  `LITENPU_ERR_BUSY`; treat that as backpressure signal, not an error to abort on.
* (Phase 5 target) `run_batch()` streams work through that same window; it does not need
  `num_items <= 8`.
* (Phase 5 target) Batch flags: `DMA_COHERENT_IO` tells the runtime the buffers are already
  device-coherent (skip per-frame sync); `SPREAD`/`GROUP_WAIT` are accepted and validated but not
  forwarded by the session layer.

### 8.3 Zero-copy rules

| Condition | Requirement |
|---|---|
| `view.bo != NULL` | `bo_offset` 64-byte aligned; `bo_offset + byte span <= litenpu_bo_size(bo)`; no ONCHIP BO; view must be contiguous, non-quantised, no layout transform to stay zero-copy (`litenpu_session.c:1263-1275,1426-1438,2047-2053`). |
| Strided or FP32 view | A host-visible `data` pointer is mandatory (`"Staged/quantized tensor view requires host data pointer"`), so the runtime can pack/quantise into its staging buffer. |
| Output views | Written back through staging when strided, quantised or layout-transformed; contiguous raw views are written in place. |
| `INT4`/`UINT4` views | Only contiguous (all-zero `byte_strides`), byte count must equal `info.byte_size`, and `((elems+1)>>1)` must match it. |

### 8.4 Cache synchronisation

> **Phase 4 note:** cache/BO sync interfaces remain available, but production runtime execution and
> its cache-sync/timing behavior are deferred with the Phase 5 executor; the notes below describe
> the retained backend/BO contract and Phase 5 execution target.

* Device/library path: sync is done by the backend (`mem_sync64`) — call
  `litenpu_bo_sync()` / `litenpu_bo_sync_range()` when you hand memory back and forth yourself.
* Bare-metal backend: `bm_mem_sync64()` (`driver/backends/backend_baremetal.c`) flushes the VexRiscv
  D-Cache and optional L2 at graph boundaries; use BO syncs rather than flushing inside tile loops.
* Never flush inside a tile loop: the runtime batches placement of syncs and reports
  `cache_sync_count` / `cache_sync_cycles` in the stats.
* Native-port DMA bypasses both the VexRiscv D-Cache and the LiteX L2, which is why the L2 flush is
  part of backend sync when `CONFIG_L2_SIZE` exists.

### 8.5 Timeouts and watchdog

> **Phase 4 note:** production execution timeouts/watchdog resets are Phase 5 target behavior;
> Phase 4 execution APIs return `-9 UNSUPPORTED_OP` before dispatch and do not arm watchdogs.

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
| `LITENPU_ERR_HW_CAPS_MISMATCH` (-8) at `model_load`/`session_create` | Package `hw_geometry` (tile/simd/lanes/dma/onchip) differs from the selected core bitstream, a `required_features` bit is missing, or the geometry hash/feature pairing fails. Compare `litenpu_get_device_info()` with the v6 package header/plan. |
| `LITENPU_ERR_BAD_ABI` (-4) at `open` | Bitstream hardware ABI ≠ 3; re-flash a matching bitstream. |
| `LITENPU_ERR_BAD_ABI` (-4) at `model_load` | `.pkg.bin` built for an unsupported package ABI; only v6 is accepted and v4/v5/unknown are cleanly rejected before payload parsing. |
| `LITENPU_ERR_UNSUPPORTED_OP` (-9) at `session_run*`/`runner_run*`/`delegate_execute` | Phase 4 production v6 executor is deferred to Phase 5; load/info/IO/caps/admission work, execution placeholders return `-9` with `"Phase 5"` last error. |
| `LITENPU_ERR_CRC_MISMATCH` (-6) | Truncated/partially uploaded package, or text-mode transfer corruption. Re-upload and compare sizes. |
| `LITENPU_ERR_ARENA_TOO_SMALL` (-7) | Bare-metal arena smaller than `hdr->arena_bytes`. |
| `LITENPU_ERR_ALIGNMENT` (-2) | `bo_offset` not 64-byte aligned, or bare-metal package/arena not 64-byte aligned. |
| `LITENPU_ERR_BOUNDS` (-14) on a view | `shape` product × element size ≠ `info.byte_size`, or offset+size exceeds the BO. |
| `LITENPU_ERR_UNSUPPORTED_DTYPE` (-10) | View dtype is neither the model dtype nor FP32 (for INT8/UINT8 models). |
| `LITENPU_ERR_POOL_EXHAUSTED` (-21) | Static pool full (no host allocator): too many models/sessions/delegates, or too many layers/IO for static arrays. |
| `LITENPU_ERR_BUSY` (-23) | All async arena slots busy, `litenpu_bo_free()` on a BO with `ref_count > 1`, or double-wait on a handle. |
| `LITENPU_ERR_NOT_FOUND` (-22) on a removed Linux bring-up scheme | Use canonical `npu://` over `litenpu_npu.ko`; former bring-up schemes were removed per ADR-0004. |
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

2. **Former Linux bring-up URI wording is obsolete after ADR-0004.**
   The former Linux bring-up backend sources were deleted in Phase 1; historical notes describing
   BAR0/VRAM vtable support or UIO mapping details no longer apply. `npu://` over `litenpu_npu.ko`
   is the sole Linux production backend.

3. **`LITENPU_BATCH_FLAG_SPREAD` / `LITENPU_BATCH_FLAG_GROUP_WAIT` are accepted but inert in the
   session layer.** `litenpu_session_run_batch()` validates all three flags but forwards only
   `LITENPU_RUNNER_FLAG_DMA_COHERENT_IO` (`driver/common/litenpu_session.c:2858-2867`). The kernel
   UAPI does have real `NPU_BATCH_SPREAD` / `NPU_BATCH_GROUP_FENCE` bits
   (`driver/kernel/include/uapi/litenpu.h:68-70`), so the two flag vocabularies are not equivalent
   today even though the names suggest otherwise.

4. **`demo/baremetal/README.md` `litenpu_bo_sync()` call (corrected in Phase 3B docs update).**
   The handshake description now passes the device handle first:
   `litenpu_bo_sync(dev, in_bo, LITENPU_SYNC_FROM_DEV)` /
   `litenpu_bo_sync(dev, out_bo, LITENPU_SYNC_TO_DEV)`, matching
   `int litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir)`
   (`driver/include/litenpu.h:428`, implementation `driver/common/litenpu_bo.c:1405`).

Items that were checked and found **consistent** (no action needed): the `npu://` URI forms in
`driver/README.md` and `demo/README.md` match `backend_npu_dev.c:273-366` exactly (including
`npu://npuN` and `bdf=` forms); `driver/README.md` matches the Makefile's
`${LITENPU_BUILD_DIR:-build}/driver` default; and the `npu://`-only IRQ/MSI claim in
`demo/pcie_linux/README.md` matches `backend_npu_dev.c` using the kernel ops table
(`driver/backends/backend_npu_dev.c:1341`).
