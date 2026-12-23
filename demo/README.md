# LiteNPU Deployment Demos (`demo/`)

Before jumping into any demo, make sure your Python/LiteX environment is set up by following [Getting started](../README.md#getting-started).

These demos walk through four ways to run LiteNPU: over PCIe from a Linux host, inside RISC-V Linux on the FPGA, in a bare-metal Wishbone system, or exported as standalone AXI IP. Pass `--target` for your board (or `--reuse-soc-dir` if you already have a build), and check the [target guide](../targets/README.md) for supported hardware examples and dependencies. All Linux demos share the [`liblitenpu`](../driver/include/litenpu.h) C ABI and the [`litenpu_npu.ko`](../driver/kernel/Makefile) kernel driver where supported.

## Platform Matrix

| Demo | System | Driver / HAL | Build entry point | Model integration |
|---|---|---|---|---|
| [PCIe Linux](pcie_linux/README.md) | Linux host + PCIe FPGA endpoint | `litenpu_npu.ko` (`npu://`) | [`build.sh`](pcie_linux/build.sh), [`Makefile`](pcie_linux/Makefile) | Native C, ONNX Runtime, ExecuTorch |
| [RISC-V Linux](riscv_linux/README.md) | LiteX SoC running Linux on a RISC-V soft core | `litenpu_npu.ko` (`npu://`) | [`build.sh`](riscv_linux/build.sh), [`Makefile`](riscv_linux/Makefile) | Native C, ONNX Runtime custom-op runner, ExecuTorch |
| [Bare metal](baremetal/README.md) | LiteX soft core + optional Wishbone batch feeder | Freestanding `backend_baremetal.c` | [`build.sh`](baremetal/build.sh), [`Makefile`](baremetal/Makefile) | Compile quantized ONNX to a payload via `--onnx` |
| [AXI export](zynq_linux/README.md) | Standalone AXI4 RTL for Zynq or custom SoCs | AXI-Lite control, AXI4 DMA, Linux userspace lib | [`build.sh`](zynq_linux/build.sh) | Cross-compile shared `app_common` userspace for your processor |

## Shared Userspace Programs (`demo/app_common/`)

All Linux userspace program sources live under `demo/app_common/<program>/`; platform directories (`riscv_linux/`, `pcie_linux/`, `zynq_linux/`) keep only build scripts, board assets, and docs:

| Program directory | Source | Built binaries / platforms |
|---|---|---|
| [`app_common/demo_linux/`](app_common/demo_linux/demo_linux_main.c) | `demo_linux_main.c` | `demo_riscv_linux`, `demo_pcie_linux` (and future `demo_zynq_linux`) |
| [`app_common/post_linux/`](app_common/post_linux/post_linux_main.c) | `post_linux_main.c` | `demo_post` on RISC-V Linux, `post_linux` on PCIe Linux (dynamic `liblitenpu.so`) |
| [`app_common/post_host/`](app_common/post_host/post_host_main.c) | `post_host_main.c` | `demo_post` static/BIOS-style host POST (Zynq, optional legacy PCIe) |

Shared support code remains in `demo/app_common/`: `litenpu_demo_suite.{c,h}` (POST workload suite) and `gen_demo_models.py` (build-time `generated_demo_pkgs.h` generator). The bare-metal firmware entry (`demo/baremetal/main.c`) stays under `demo/baremetal/` because it is a freestanding non-Linux image.

### Python Video Inference & Tiny LLM Demos (`demo/app_common/inference/`)

Host-side Python demos run compact quantized vision models (classification, object detection, semantic segmentation) on video frames through **ONNX Runtime** (`inference/onnx/`) or **ExecuTorch** (`inference/et/`), render overlays to output AVI files, and provide an optional Tkinter dual-pane GUI (original video left, prediction right). A tiny character-level Transformer LLM text-generation demo is included for both backends.

```sh
source env.sh
python3 demo/app_common/inference/onnx/run_detection.py --gui
python3 demo/app_common/inference/et/run_detection.py --gui
python3 demo/app_common/inference/onnx/run_llm.py --prompt "lite npu demo:"
```

See [`app_common/inference/README.md`](app_common/inference/README.md) for the full directory layout, model/output contracts, CLI reference, GUI controls, and verification commands.

## Shared Userspace ABI, Device URIs & Framework Adapters

- **Device URIs (`litenpu_open_uri`)**:
  - `npu://`, `npu://0`, `npu://1`, ... (optionally with an explicit device-node URI suffix): Connects to the kernel driver (`litenpu_npu.ko`) via NPU character devices (`backend_npu_dev.c`, the sole Linux production backend). Explicit card indices (`npu://1`) and PCIe BDFs (`npu://0000:1f:00.0`, `npu://1f:00.0`, `npu://?bdf=...`) are strict—if the device isn't there, they return `LITENPU_ERR_NOT_FOUND` instead of silently falling back.
  - `baremetal://`: Bare-metal LiteX backend (`backend_baremetal.c`, used by `demo/baremetal`).
  - `mock://`: Opt-in host-side software tile emulator (`backend_mock.c`) for developing and testing without FPGA hardware. It is excluded from the default production library and enabled only with `LITENPU_ENABLE_MOCK_BACKEND=1` in test/bench builds.
  - Only these canonical schemes are accepted; Phase 3B removed the former URI aliases. Clean-build bitstreams and `.pkg.bin` packages must be rebuilt from the current tree (no pre-3B compatibility). Production boot ROM assets remain under `software/pcie_boot_rom/` (`litenpu.software.get_boot_rom_dir()`).
- **Tensor layouts (`litenpu_tensor_view_t.layout`)**:
  - `litenpu_tensor_view_init()` defaults to `LITENPU_IO_LAYOUT_RAW`, keeping raw NHWC/native buffers zero-copy in `demo_pcie_linux`, `demo_riscv_linux`, `post_linux`, and bare-metal firmware.
  - The ONNX Runtime (`adapters/onnxruntime/`) and ExecuTorch (`adapters/executorch/`) adapters set `LITENPU_IO_LAYOUT_LOGICAL`, so `litenpu_session` handles quantization/dequantization and `NCHW <-> NHWC` / `NCL <-> NLC` transposes automatically from each v6 `.pkg.bin`'s 64-byte IO records in the LCP2 `CONSTANTS` section.
- **Keep the repo clean**: Always `source env.sh` from the repository root so build outputs go under `${LITENPU_BUILD_DIR:-build}/`.
