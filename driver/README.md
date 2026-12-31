# LiteNPU Driver and C Runtime

`driver/` provides the public C11 API, a portable inference/runtime library, host and bare-metal hardware backends, diagnostics, and a Linux kernel driver. The public API is [`include/litenpu.h`](include/litenpu.h); applications normally use opaque device, model, session, tensor-view, and buffer-object handles rather than accessing hardware CSRs directly.

## Components

| Path | Purpose |
|---|---|
| `include/litenpu.h` | Public C ABI for device discovery, buffer objects, model loading, sessions, async/batch runs, delegates, and statistics. |
| `common/` | Shared C model/runtime, package validation, command-ring submission, CPU fallback, command generation, and ABI support. |
| `backends/backend_baremetal.c` | Bare-metal backend used by the soft-core demo (`baremetal://`). |
| `backends/backend_npu_dev.c` | Sole Linux production backend: NPU character-device backend (`npu://`). |
| `backends/backend_mock.c` | Optional host software backend for tests and development without an FPGA (`mock://`); excluded from the default production library. |
| `kernel/` | `litenpu_npu.ko`, shared device/BO/job management, PCI and platform bus glue, UAPI. |
| `tools/litenpu_diag.c` | Device enumeration, capability display, and diagnostic/memory checks. |
| `sources.mk` | Unified source manifest shared by driver, kernel, bare-metal, and test/bench builds. |
| `Makefile` | Builds static/shared libraries, diagnostic tool, and available adapter artifacts. |

## Build

Build the portable library and diagnostic utility:

```sh
source env.sh
make -C driver all
```

Outputs go under `${LITENPU_BUILD_DIR:-build}/driver` by default. Use `OUT_DIR=...`, `CC=...`, and `AR=...` to choose a cross compiler/output directory. The default production library contains only the Linux NPU character-device backend; opt into the host/test `mock://` backend explicitly with `make -C driver LITENPU_ENABLE_MOCK_BACKEND=1 all`. Backend mode toggles in the same `OUT_DIR` without `clean` use per-mode object directories and relink `liblitenpu.a`/`liblitenpu.so` for the selected mode.

Build the Linux kernel module against the running kernel headers:

```sh
make -C driver/kernel KDIR="<kernel-build-dir>" \
  OUT_DIR="${LITENPU_BUILD_DIR:-build}/kernel_npu"
```

The module supports PCI and device-tree platform attachment when the corresponding kernel bus configuration is enabled. The board target/device tree must describe the CSR range, interrupts, memory, and DMA address translation consistently with the built bitstream.

## Inference lifecycle

Typical applications use this sequence:

1. Initialize Linux backend defaults and open a URI with `litenpu_open_uri()`.
2. Optionally query hardware features, memory, and clocks using `litenpu_get_device_info()` and `litenpu_get_hw_info()` (check `LITENPU_HW_INFO_FLAG_CLOCKS_VALID` before using `npu_clk_hz`/`sys_clk_hz`).
3. Load a `.pkg.bin` with `litenpu_model_load_file()` or `litenpu_model_load_buffer()`.
4. Inspect IO metadata, create a session, and bind one or more `litenpu_tensor_view_t` values.
5. Call `litenpu_session_run()`, `litenpu_session_run_async()` + poll/wait, or `litenpu_session_run_batch()`.
6. Destroy session/model and close device; free any application-owned memory/BOs.

Minimal API shape:

```c
litenpu_device_t *dev = NULL;
litenpu_model_t *model = NULL;
litenpu_session_t *session = NULL;
litenpu_device_cfg_t dc;
litenpu_model_cfg_t mc;
litenpu_session_cfg_t sc;

litenpu_device_cfg_init_default(&dc);
int rc = litenpu_open_uri("npu://0", &dc, &dev);
if (rc == LITENPU_OK) {
    litenpu_model_cfg_init_default(&mc);
    mc.fallback_policy = LITENPU_FALLBACK_AUTO_CPU;
    rc = litenpu_model_load_file(dev, "model.pkg.bin", &mc, &model);
}
if (rc == LITENPU_OK) {
    litenpu_session_cfg_init_default(&sc);
    rc = litenpu_session_create(model, &sc, &session);
}
/* Bind input/output tensor views from package IO metadata, then: */
/* rc = litenpu_session_run(session, inputs, num_in, outputs, num_out, &stats); */
if (session) litenpu_session_destroy(session);
if (model) litenpu_model_destroy(model);
if (dev) litenpu_close(dev);
```

See `software/demo_linux/demo_linux_main.c`, `software/post_linux/post_linux_main.c`, and `software/` for complete buffer binding, batching, accuracy checking, and statistics examples. Detailed function declarations and struct layouts are in `include/litenpu.h`.

## Device URI schemes

| URI | Backend |
|---|---|
| `npu://` | Kernel-managed Linux NPU character device (`backend_npu_dev.c`). Bare `npu://` selects the default NPU character device with first-available fallback. |
| `npu://0`, `npu://1` | Kernel-managed Linux device by explicit index (or an explicit device-node URI suffix). Explicit indices return not-found when absent. |
| `npu://0000:1f:00.0` | Linux kernel device selected by PCI bus/device/function address. |
| `baremetal://`, `baremetal://0` | Bare-metal LiteX device (`backend_baremetal.c`). |
| `mock://` | Optional host software emulator backend (`backend_mock.c`), built only with `LITENPU_ENABLE_MOCK_BACKEND=1` for tests/development; not present in the default production library. |

Only the canonical schemes in this table are registered; the Phase 3B clean build removed the former URI aliases. `LITENPU_DEVICE_URI` can select a device for the framework adapters. Linux NPU character-device node creation depends on the kernel module and matching PCI/device-tree binding. Linux production builds expose only `npu://`; `baremetal://` is linked only by bare-metal builds.

> **Clean-build note (Phase 3B):** bitstreams and `.pkg.bin` packages from the pre-3B tree are not compatible with the cleaned tree; rebuild hardware and models from this tree. Production `software/` assets retained are `software/include/litenpu_abi.h`, `software/include/litenpu_hal.h`, and `software/pcie_boot_rom/`.

## Buffers, layout, and fallback

- Use `litenpu_bo_alloc()` for DMA-capable buffer objects and `litenpu_bo_sync()`/`litenpu_bo_sync_range()` at CPU/device ownership changes. `litenpu_bo_host_ptr()` supplies the host mapping; the driver manages device addresses.
- `litenpu_tensor_view_init()` defaults to raw package-native layout. ONNX Runtime/ExecuTorch adapters can select logical layout so supported quantization and NCHW/NHWC or NCL/NLC conversions are handled at the API boundary.
- The default model policy permits automatic CPU fallback for layers not handled by the bitstream. `LITENPU_FALLBACK_DISABLED` is useful for checking that the model's required features are available. Inspect `litenpu_model_info_t` and `litenpu_run_stats_t` to distinguish hardware and fallback layers.
- Package loading validates magic, ABI, CRC and hardware capability requirements. A model that requires absent feature bits fails capability validation rather than being run against an incompatible engine.

## Framework integrations

- **ONNX Runtime:** `adapters/onnxruntime/` partitions eligible ONNX regions into LiteNPU custom operations/EP-managed subgraphs. Build the plugin with `make -C driver ort_plugin`; the C++ runner may require an installed ONNX Runtime SDK.
- **ExecuTorch:** `adapters/executorch/` contains the AOT partitioner and LiteNPU backend. It packages supported regions while portable kernels handle eligible CPU regions. The ExecuTorch source/toolchain and C++ runtime are optional prerequisites.

The adapters do not make every framework operator available on the tile. Their partitioners preserve unsupported operators for the framework CPU path where the export/runtime configuration permits it.

## Driver integration references

The PCIe Linux reference deployment shows host DMA, MSI, kernel attachment, multi-card selection and userspace sessions. The RISC-V Linux reference deployment shows platform driver binding, reserved memory and cache maintenance. The AXI reference deployment builds a static library for processor/FPGA integration. These guides show particular integration examples; adapt their memory, interrupt, and platform configuration to the target system. Start at [`../deploy/README.md`](../deploy/README.md).
