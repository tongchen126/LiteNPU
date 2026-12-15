# LiteNPU Compatibility and Support Matrix

- **Date**: 2026-12-16
- **Branch**: `experimental`
- **Status**: Initial compatibility matrix for the Phase 1 software refactor; reflects the Phase 1 backend/build/legacy decisions.
- **Authoritative inputs**: `doc/ARCHITECTURE.md`, `doc/adr/0001-rtl-freeze-boundary.md`, `doc/adr/0002-runtime-build-profiles.md`, `doc/adr/0003-docs-and-legacy-tracking.md`, `doc/adr/0004-backend-uri-policy.md`, `doc/20261216_litenpu_software_refactor_execution_plan.md`.
- **Legend**: **[current]** implemented and supported in this branch; **[Phase N]** planned/owned by the referenced execution-plan phase, not fully implemented at this point. All paths are repository-relative; no absolute filesystem paths.

---

## 1. Backend URIs and Platform Support

Backend policy is governed by `doc/adr/0004-backend-uri-policy.md`.

| Platform / profile | Backend implementation | Supported URI schemes | Status / notes |
|---|---|---|---|
| Linux host (x86_64 / ARM64) over PCIe | `driver/backends/backend_npu_dev.c` + `driver/backends/linux_platform.c`, `linux_backends_init.c`, `linux_file_io.c`; kernel module `driver/kernel` with `driver/kernel/bus/npu_pci.c` | `npu://`, `npu_dev://`, `npu://<index>`, `npu://<BDF>` | **[current]** Sole Linux production backend. Requires `litenpu_npu.ko` and the kernel NPU character-device interface; explicit unavailable index/BDF returns not-found. |
| RISC-V Linux (LiteX SoC) | Same `driver/backends/backend_npu_dev.c` + Linux platform glue; kernel module with `driver/kernel/bus/npu_platform.c` | `npu://`, `npu_dev://`, `npu://<index>`, `npu://<BDF>` | **[current]** Same production Linux backend; device-tree platform binding replaces the removed UIO path. |
| Bare-metal LiteX SoC (RV32 VexRiscv) | `driver/backends/backend_baremetal.c` + `demo/baremetal/main.c` | Canonical `baremetal://`; aliases `soc://`, `litex://` | **[current]** Retained freestanding backend; aliases converge on the same ops/implementation. No kernel driver or LXSL dependency. |
| Host test / benchmark only | `driver/backends/backend_mock.c` + `driver/backends/mock_tile_exec.c` | `mock://` | **[current]** Test/host-only and **opt-in at build time** via `LITENPU_ENABLE_MOCK_BACKEND=1`; not compiled into or registered by the default production library. Used by host C tests and profiling probes. |
| Legacy Linux bring-up (removed) | Former `driver/backends/backend_linux_uio.c`, `driver/backends/backend_pcie.c` | `uio://`, `linux_uio://`, `devmem://`, `pcie://`, `pcie_linux://` | **[Phase 1: removed]** Source files, registrations, build entries, weak hooks, auto-probe/help entries, and test/profiling/doc references are removed/cleaned per ADR-0004; stale baseline entries were pruned. Migrate to the kernel driver + `npu://`. |

Notes:
- `npu_dev://` is an exact alias of `npu://`; `npu://0` selects the default device, positive/target indices select the corresponding kernel-created device, and BDF forms resolve through the kernel NPU class mapping.
- Scheme registration is explicit and link-time deterministic; the default Linux production build registers only the `npu`/`npu_dev` schemes. Bare-metal builds expose `baremetal`/`soc`/`litex` mapping to the single `backend_baremetal_ops` table. Mock-enabled builds additionally register `mock`.
- Auto-probing (runtime, adapters, demos, `driver/tools/litenpu_diag.c`) uses only supported production schemes; `LITENPU_ALLOW_MOCK_FALLBACK` is test-only and works only when mock support is compiled in.
- Query/URI details such as BDF normalization remain internal to `backend_npu_dev.c`; unsupported/removed schemes must fail cleanly rather than silently falling back.

---

## 2. ABI, Package, and Hardware Compatibility

| Contract | Current version / rule | Compatibility policy | Planned work |
|---|---|---|---|
| Model package ABI (`litenpu_pkg.bin`) | **v5** (`LITENPU_PKG_ABI_VERSION = 5` in `common.py`, `driver/include/internal/litenpu_hw_regs.h`, `software/include/litenpu_abi.h`) | Compiler/packer emits v5. Runtime/tools accept **v4–v5** (`LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED = 4` / `LITENPU_PKG_ABI_VERSION_MIN = 4`). v4 packages have no input prepack metadata (treated as `IO_PREPACK_NONE`) and use the graph CPU PAD fallback where applicable. Magic, ABI range, CRC, and required `HWFeature` mask are validated on load. | **[Phase 3]** Package ABI v6 (constant footer / MF-03) with versioned section directory, validation and v4/v5/v6 compatibility matrix per contract ADR; explicitly not implemented in Phase 1. |
| HW ABI / CSR / descriptor contract | **HW ABI v3** (`LITENPU_HW_ABI_VERSION = 3`, legacy alias `LITENPU_ABI_VERSION`), `CAPS0[31:24]` | Frozen for the software refactor per ADR-0001; TileEngine engine contract, CommandRing descriptor layout, CSR field map, and `soc/integration.py` are read-only. Packages record required `HWFeature` mask; incompatible bitstreams are rejected with capability mismatch (`LITENPU_ERR_HW_CAPS_MISMATCH`). | No RTL/HW ABI changes in this refactor; software-side enabler handoff only. |
| `HWFeature` mask / `hw_manifest.json` / `csr.csv` | Bits: `CORE_BASE=0x00`, `POINTWISE=0x01` (256B LUT, UINT8/asym ZP, HW elemwise, 2D DMA ops), `SPATIAL2D=0x02` (sliding window/im2col/dilated, DWConv, Pool), `TRANSFORMER=0x04` (transpose, dynamic BMM, LayerNorm/RMSNorm/Softmax), `LOWBIT=0x08` (W4A8 INT4/UINT4 group-wise) | Presets: `CORE_BASE=0x00`, `CNN=0x03` (default), `SEQ_TF=0x05`, `VIT=0x07`, `FULL=0x0F`. Bitstream `feature_mask` must cover the package's required features; package/bitstream feature checks are enforced at load. `csr.csv`/`hw_manifest.json` carry tile geometry, DMA/clock/capability metadata. | **[Phase 2]** Single capability/geometry spec or regeneration-diff tests across `common.py`, C headers, UAPI, boot ROM headers, and read-only RTL constants. |
| Job scheduler ABI | **v2** (`LITENPU_JOB_ABI_VERSION = 2`) | Job-table structures/CRC validated by the transitional LXSL/scheduler tooling and runtime-facing job descriptors. | **[Phase 4/7]** Runtime scheduler ownership/context refactor and removal of legacy LXSL job flow after replacement parity. |
| Public C API | `driver/include/litenpu.h` opaque handles (`litenpu_device_t`, `litenpu_bo_t`, `litenpu_model_t`, `litenpu_session_t`, `litenpu_delegate_t`) | C11 API used by adapters/apps/demos; internal headers are not installed. Current header still contains `litenpu_linux_init()` and reserved hook/pool fields. | **[Phase 2]** Self-contained public-header contract, removal/migration of platform entry points and reserved fields, internal header split; ABI snapshot tests. |
| Kernel UAPI | `driver/kernel/include/uapi/litenpu.h` | Shared between kernel module and `backend_npu_dev.c`; kernel validates user descriptors/handles/address ranges in `driver/kernel/core/npu_graph.c`. | **[Phase 2/6]** Version/query, 32/64-bit layout assertions, user/kernel header consistency snapshots, trust-boundary tests. |
| Compiler diagnostics | `CompileDiagnostics` JSON | Compiler/packer metadata and partitioner-facing diagnostics. | **[Phase 2/3]** Schema/versioning and strict-HW diagnostics contract. |

---

## 3. Build Profiles and Build Surface

Profiles are defined in `doc/adr/0002-runtime-build-profiles.md`.

| Profile | Sources / entrypoint | Constraints and platform services | Status |
|---|---|---|---|
| **Bare-metal / static** | `driver/common` + `driver/backends/backend_baremetal.c` + `demo/baremetal/main.c` + `demo/app_common/litenpu_demo_suite.c`, built by `demo/baremetal/Makefile` (RV32 freestanding, `LITENPU_PROFILE_BAREMETAL=1`) | Freestanding C99; no POSIX/Linux headers, no `malloc`/`free`/`getenv`, no dynamic locks, single-thread; explicit static pool/allocator; direct CSR/MMIO/DMA, cache sync, IRQ/WFI; link-time `baremetal://`/`soc://`/`litex://`. | **[current]** Supported; freestanding build checks in tests/profiling. |
| **Hosted / Linux** | `driver/common` + `driver/backends/backend_npu_dev.c` + Linux platform glue (`linux_platform.c`, `linux_backends_init.c`, `linux_file_io.c`), built by `driver/Makefile` (`liblitenpu.a`, `liblitenpu.so`, `litenpu_diag`) | Same OS-free runtime core; allocator/mutex/clock/wait services injected via platform hooks/backend layer; Linux kernel driver supplies BO/MMIO/IRQ. Default production build excludes legacy Linux backends and mock backend. | **[current]** Supported production path; full explicit hook interface/profile enforcement is **[Phase 2/4]** (existing `getenv`/weak-symbol/platform-macro leaks are tracked baseline exceptions to remove). |
| **Kernel shared subset** | `driver/kernel` builds `litenpu_npu.ko`; compiles kernel core/bus plus minimal `driver/common/litenpu_bo.c` + `litenpu_scheduler.c` (not runner/session) | Kernel UAPI + bus ops only; no userspace runtime/session/runner/compiler/adapter dependencies, no libc allocation/stdio. | **[current]** Kernel core/bus contracts hardened in **[Phase 6]**. |
| **Host test / mock (opt-in)** | Test/profiling/host-C builds explicitly compiling `driver/backends/backend_mock.c` + `mock_tile_exec.c` (`make -C driver LITENPU_ENABLE_MOCK_BACKEND=1 ...`) | Host-only emulation (`mock://`); not part of default production `liblitenpu.a/.so` or `litenpu_diag`; no FPGA/MMIO/cache/IRQ cost modeled. | **[current]** Opt-in build only per ADR-0004. |

Source manifest [Phase 1, current]:
- `driver/sources.mk` is the single shared source manifest for the driver/common/backend lists: `LITENPU_DRIVER_COMMON_SRCS` (wildcard over `driver/common/*.c`), `LITENPU_DRIVER_BACKEND_PROD_SRCS` (Linux platform glue + `backend_npu_dev.c` only), `LITENPU_DRIVER_BACKEND_MOCK_SRCS` (mock opt-in), `LITENPU_DRIVER_BACKEND_BAREMETAL_SRCS` (`backend_baremetal.c`), and `LITENPU_DRIVER_KERNEL_SHARED_{SRCS,HDRS}` (minimal kernel shared common subset). Removed legacy backends are not listed.
- Consumers: `driver/Makefile`, `demo/baremetal/Makefile`, and `driver/kernel/Makefile` include `driver/sources.mk`; `demo/pcie_linux/Makefile` tracks it as a driver dependency and delegates library builds to `driver/Makefile` (`demo/riscv_linux/Makefile` likewise delegates). `setup.py` includes `sources.mk` in `litenpu.driver` package data so installed Makefile builds find the manifest. `driver/Makefile` uses separate `obj`/`obj_mock` object directories and a mode stamp, so toggling `LITENPU_ENABLE_MOCK_BACKEND` in the same `OUT_DIR` without `clean` relinks matching `liblitenpu.a`/`liblitenpu.so`. Test/profiling C build helpers still keep explicit test-only source lists and are migrated in later phases.

Packaging/build boundaries:
- `setup.py` packages production Python packages and resources (including `litenpu.driver` `sources.mk`); it no longer packages `litenpu.test.baremetal_lxsl` or the legacy scheduler firmware sources (`firmware/legacy_lxsl/firmware/`). Because `setup.py` packages `litenpu.deploy`, the `deploy/legacy_lxsl.py` Python build-helper module **is** installed, but the firmware source directory it points to is repository-only and is **not** packaged (see Section 4).
- Host POST (`demo/app_common/post_host_main.c`) defaults to the production `npu://` URI; `mock://` requires an explicit `--uri mock://` and an opt-in `LITENPU_ENABLE_MOCK_BACKEND=1` library build.
- `software/pcie_boot_rom/` remains a production build artifact (freestanding RISC-V PCIe boot ROM) and keeps its dependency on `software/include/litenpu_abi.h` and `software/include/litenpu_hal.h`. Its directory location decision is deferred to a future ADR **[Phase 2/7]**; it is not legacy.

---

## 4. Legacy LXSL Transitional Status

Legacy LXSL (the old scheduler/runtime stack parallel to `driver/common`) is **frozen, isolated, and deprecated; not yet deleted** until replacement parity for test/harness tiers is verified. See `doc/adr/0003-docs-and-legacy-tracking.md` and the Phase 1/4 plan.

| Legacy asset | Phase 1 state | Notes / removal gate |
|---|---|---|
| Persistent LXSL scheduler firmware (`main.c`, `linker.ld`, `Makefile`, producing `litenpu_scheduler_fw.bin/.elf`) | **Isolated** under `firmware/legacy_lxsl/` (firmware sources in `firmware/legacy_lxsl/firmware/`, moved out of `test/baremetal_lxsl/firmware/`; old `test/baremetal_lxsl/` removed). | Marked LEGACY/DEPRECATED in firmware/helper comments; builds out-of-tree into relative build output; consumes deprecated `software/src` + `software/include`. Kept only for explicit transitional hardware verification; not packaged into production Python packages. |
| Firmware/build helper (`build_scheduler_firmware`, `get_firmware_dir`) | **Moved** to `deploy/legacy_lxsl.py` (no longer exported from production `software/__init__.py`; `firmware/legacy_lxsl/__init__.py` is a thin legacy helper shim). | Marked LEGACY/DEPRECATED; deploy/bench/test transitional paths call it explicitly. Production `setup.py` packages `litenpu.deploy` (so `legacy_lxsl.py` is installed as a Python module) but no longer packages `litenpu.test.baremetal_lxsl` or the `firmware/legacy_lxsl/firmware/` sources. |
| Legacy `software/src` source list helpers (`software/__init__.py`) | **Deprecated**; `get_include_dir`/`get_src_dir`/`get_host_sources`/`get_litex_sources` remain for transitional test/harness/LXSL firmware use only. | Production packaging no longer depends on `test/baremetal_lxsl` firmware; `software/__init__.py` exports no firmware builder. Removal after Phase 4 migration. |
| Old runtime/scheduler C sources in `software/src/` (`litenpu_runtime.c`, `litenpu_ops_cpu.c`, `litenpu_loader.c`, `litenpu_scheduler.c`, `litenpu_hw_dispatch.c`, `litenpu_hal_litex.c`, `litenpu_hal_sw.c`, `litenpu_runtime_internal.h`) | **Deprecated**; retained in tree and marked deprecated. | Still compiled by legacy LXSL firmware and by `c_sw`/`migen_sim`/`xsim` harness + `bench/runners/runner.py`. Must be migrated to mock/driver-common or a minimal `test/reference_runtime/` with parity proven before removal **[Phase 4]**, final cleanup **[Phase 7]**. Do not add production dependencies on these sources. |
| `software/include/` headers | Retained; shared by deprecated `software/src`, `firmware/legacy_lxsl/`, harness tiers, and production `software/pcie_boot_rom/`. | Do not delete with legacy cleanup; ABI/CSR header deduplication with driver/UAPI is tracked for **[Phase 2/6]**. |
| `software/pcie_boot_rom/` | **Retained production asset** (not legacy). | Freestanding PCIe boot ROM; depends on `software/include/litenpu_abi.h` + `litenpu_hal.h`. Any relocation (e.g. under `firmware/`) requires a separate ADR and reference updates. |

Transitional deploy / bench / harness legacy paths (explicitly documented so they are not mistaken for production runtime):
- `deploy/build_hw.py`: builds board bitstream/BIOS/manifest and, for transitional hardware verification, emits `litenpu_scheduler_fw.bin/.elf` through `deploy/legacy_lxsl.py` / `firmware/legacy_lxsl/firmware/`. The legacy firmware is not required by the production Linux (`npu://`) runtime or bare-metal `demo/baremetal/main.c` path.
- `deploy/bundle.py`: consumes/builds the legacy LXSL scheduler firmware (`boot.bin`/bundle firmware slot) via the legacy helper when producing LXSL-based deployment bundles; explicit `--firmware`/`--hw-dir` firmware inputs remain supported for transition. A production replacement bundle/flow is **[Phase 4/6/7]** as the refactored production hardware path is finalized.
- `deploy/transport.py` and `deploy/__init__.py`: host-side UART/JTAG/SFL transport and `LXSLClient` frame/status helpers used by transitional board flows.
- `bench/run_hw_test.py`: downloads a deployment bundle, parses scheduler serial logs, executes live LXSL job operations, and verifies 0-ULP hardware results.
- `bench/analyze_bottlenecks.py` and `bench/runners/runner.py`: build/use LXSL scheduler firmware and `LXSLClient` for legacy hardware/CommandRing analysis; `bench/runners/runner.py` also compiles `software/src` for the host `c_sw` tier.
- `test/harness/backends.py`, `test/harness/cli.py`, `test/harness/__init__.py`: `fpga` tier rebuilds/uses the legacy scheduler firmware; `c_sw`, `migen_sim`, and `xsim` tiers compile `software/src` (host SW HAL vs LiteX HAL). Replacement/parity work is **[Phase 4]**; final acceptance must exercise the production path **[Phase 7 / V-HW-FINAL]**.
- `test/profiling/`: `c_sw` probing still uses `software/src` host sources; other profiling probes compile `driver/common` + mock backend (host-only).

Removal/deprecation gates:
- `software/src` is removed only after `c_sw`, `migen_sim`/`xsim` harness, and `bench/runners/runner.py` migrate off it and parity is verified **[Phase 4]**; final cleanup of shims/obsolete scripts **[Phase 7]**.
- Legacy LXSL firmware/helper (`firmware/legacy_lxsl/`, `deploy/legacy_lxsl.py`) and LXSL client/deploy paths are removed or reduced once the refactored production board verification path replaces them **[Phase 4/6/7]**.

---

## 5. Planned Compatibility Work (By Phase)

- **[Phase 2]**: Public API/internal header split and ABI/version policy; complete `litenpu_backend_ops_t` and explicit registry; package/ABI/UAPI/capability single-source spec; `test/test_abi_compat.py` and `test_capability_matrix.py`; directory decision ADR for `software/pcie_boot_rom` vs `firmware/` if relocation is desired.
- **[Phase 3]**: Package ABI v6 (constant footer/section directory, validation, v4/v5/v6 compatibility matrix, old-reader rejection rules); compiler pass pipeline/capability/diagnostics contracts.
- **[Phase 4]**: Runtime core context/pool/profile split; hosted hook injection and removal of `getenv`/weak-symbol/platform-macro leaks; migrate `c_sw`/`migen_sim`/`xsim`/`bench/runners` off `software/src`, then remove deprecated `software/src` after parity.
- **[Phase 6]**: Kernel UAPI layout/version snapshots and user/kernel consistency; backend/bare-metal range-sync/cache/IRQ contracts; update this matrix with kernel UAPI versions and board coverage.
- **[Phase 7]**: Final cleanup of legacy shims/paths, archived reports/index, offline install/import verification, final compatibility matrix updated with verified hardware records.

---

## 6. Verification References

- Architecture/backend boundary lint: `tools/check_layers.py`, `test/test_architecture_boundaries.py`.
- Public/package/ABI checks: `test/test_common_abi.py`, `test/test_hw_features_and_gating.py`, `test/test_v4_driver_linux_and_runner.py`, `test/test_v4_kernel_graph_and_uapi.py`; dedicated `test/test_abi_compat.py` and `test/test_capability_matrix.py` are **[Phase 2]**.
- Backend policy enforcement (Phase 1): `test/test_phase1_guardrails.py` verifies default production builds exclude mock/legacy backend objects and schemes, opt-in mock builds switch modes in the same `OUT_DIR` without `clean` (including `liblitenpu.a`/`liblitenpu.so` and `linux_backends_init.o` symbol checks), packaged driver resources include `sources.mk`, the bare-metal Makefile statically consumes the shared manifest selecting `backend_baremetal.c` (no actual RV32 build/link), and removed URI schemes fail cleanly.
- Legacy boundary checks: production source/build tree has no LXSL/`software/src`/legacy backend references outside explicitly isolated legacy/test/deploy transition paths; `tools/check_layers.py` passes with zero non-baselined findings and only live narrow baseline exceptions.
- Correctness: 0-ULP against `GoldenTileEmulator` across `ir`, `emulator`, `c_sw` (fast software sweep; no large/multi-sample `migen_sim`), single-sample directed `xsim` where needed, and final board verification via the production path (`V-HW-FINAL`, volatile `--load` only).
- All logs/artifacts belong under relative `build/` (for example `build/refactor/verify/P1/...`); generated files are not committed.
