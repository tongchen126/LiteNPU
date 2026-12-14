# LiteNPU Deployment Demos (`demo/`)

Before running any demo, prepare the Python/LiteX environment as described in [Prepare the environment](../README.md#1-prepare-the-environment).

These demos show LiteNPU deployment over PCIe, on RISC-V Linux, in a bare-metal Wishbone system, and as standalone AXI IP. Select a compatible target with `--target` or reuse an existing build with `--reuse-soc-dir`. The [target guide](../targets/README.md) lists concrete hardware examples and their dependencies. Linux demos use the [`liblitenpu`](../driver/include/litenpu.h) C ABI and can use the shared [`litenpu_npu.ko`](../driver/kernel/Makefile) driver where the target supports it.

---

## Platform Matrix

| Demo | System | Driver / HAL | Build entry point | Model integration |
|---|---|---|---|---|
| [PCIe Linux](pcie_linux/README.md) | Linux host and compatible PCIe FPGA endpoint | `litenpu_npu.ko` (`npu://`); `pcie://` for CSR diagnostics | [`build.sh`](pcie_linux/build.sh), [`Makefile`](pcie_linux/Makefile) | Native C, ONNX Runtime, ExecuTorch |
| [RISC-V Linux](riscv_linux/README.md) | LiteX SoC running Linux on a RISC-V soft core | `litenpu_npu.ko` (`npu://`) or UIO (`uio://`) | [`build.sh`](riscv_linux/build.sh), [`Makefile`](riscv_linux/Makefile) | Native C, ONNX Runtime custom-op runner, ExecuTorch |
| [Bare metal](baremetal/README.md) | LiteX soft core with an optional Wishbone batch feeder | Freestanding `backend_baremetal.c` | [`build.sh`](baremetal/build.sh), [`Makefile`](baremetal/Makefile) | Compile quantized ONNX to a model payload with `--onnx` |
| [AXI export example](../targets/README.md#build-examples) | Standalone AXI4 RTL for integration into a processor/FPGA system, such as Zynq | AXI-Lite control, AXI4 DMA, and Linux userspace library | [`build.sh`](zynq_linux/build.sh) | Cross-compile userspace for the selected processor |

---

## Shared Userspace ABI, Device Addressing & Framework Adapters

- **Device URIs (`litenpu_open_uri`)**:
  - `npu://`, `npu://0`, `npu://1`, ..., `npu:///dev/npu0`: Resident kernel driver (`litenpu_npu.ko`) via `/dev/npu*` ioctl/mmap/poll. Explicit indices (`npu://1`) and PCIe BDFs (`npu://0000:1f:00.0`, `npu://1f:00.0`, `npu://?bdf=...`) are **strict** and return `LITENPU_ERR_NOT_FOUND` rather than falling back.
  - `uio://`: Legacy UIO + `/dev/mem` backend (`backend_linux_uio.c`) for OpenFirmware platform targets.
  - `pcie://`: Direct sysfs `resource0` BAR0 debug fallback (`backend_pcie.c`).
  - `mock://`: Host software tile emulator (`backend_mock.c`) for offline verification without FPGA hardware.
- **Tensor Layout Semantics (`litenpu_tensor_view_t.layout`)**:
  - `litenpu_tensor_view_init()` defaults `layout` to `LITENPU_IO_LAYOUT_RAW`, preserving zero-copy raw NHWC/native buffers in `demo_pcie_linux`, `demo_riscv_linux`, `post_linux`, and bare-metal firmware.
  - The ONNX Runtime (`adapters/onnxruntime/`) and ExecuTorch (`adapters/executorch/`) adapters set `LITENPU_IO_LAYOUT_LOGICAL`, causing `litenpu_session` to perform transparent quantization/dequantization and `NCHW <-> NHWC` / `NCL <-> NLC` transposes using each `.pkg.bin` package's 64-byte `PackageIOBinding` metadata.
- **Shared Build Hygiene**: Always `source env.sh` from the repository root so outputs default under `${LITENPU_BUILD_DIR:-build}/`.
