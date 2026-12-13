# LiteNPU Deployment Demos (`demo/`)

This directory contains the reference platform deployments for **LiteNPU**, spanning PCIe host-accelerated Linux, soft-core RISC-V Linux, bare-metal RTL Wishbone integration, and Zynq PS/PL AXI4 IP export. All Linux platforms share the unified [`litenpu_npu.ko`](../driver/kernel/Makefile) kernel driver (`/dev/npu*`), the [`liblitenpu.so`](../driver/include/litenpu.h) userspace C11 ABI, and the [`adapters/`](../adapters/__init__.py) framework integrations.

---

## Platform Matrix

| Demo | Reference SoC Target | Host / CPU | Kernel Driver / HAL | Build Entrypoint | ONNX Runtime & ExecuTorch | Guide |
|---|---|---|---|---|---|---|
| [`demo/pcie_linux`](pcie_linux/README.md) | [`targets/xc7k70t_litenpu_pcie.py`](../targets/xc7k70t_litenpu_pcie.py) | Linux host (`x86_64` / `aarch64`) + cacheless VexRiscv Boot ROM | `litenpu_npu.ko` (`/dev/npu*`, `npu://` default; `pcie://` fallback) | [`demo/pcie_linux/build.sh`](pcie_linux/build.sh) & [`Makefile`](pcie_linux/Makefile) | Full: `liblitenpu_ort.so`, `ort_runner`, `run_ort_litenpu.py`, `liblitenpu_et.a`, `et_runner` | [pcie_linux/README.md](pcie_linux/README.md) |
| [`demo/riscv_linux`](riscv_linux/README.md) | [`targets/xc7k70t_litenpu_riscv_linux.py`](../targets/xc7k70t_litenpu_riscv_linux.py) | On-chip `VexRiscv-SMP` (`rv32ima` + Sv32 MMU, Linux 6.6 LTS) | `litenpu_npu.ko` (`--npu-driver npu`, `npu://` default) or `uio_pdrv_genirq.ko` (`uio://`) | [`demo/riscv_linux/build.sh`](riscv_linux/build.sh) & [`Makefile`](riscv_linux/Makefile) | Full: `liblitenpu_ort.so`, `ort_plugin_runner_c`, `liblitenpu_et.a`, `et_runner_rv32` | [riscv_linux/README.md](riscv_linux/README.md) |
| [`demo/baremetal`](baremetal/README.md) | [`targets/xc7k70t_litenpu_baremetal.py`](../targets/xc7k70t_litenpu_baremetal.py) | On-chip bare-metal `VexRiscv` + `FPGAImageBatchFeeder` Wishbone master | Freestanding `backend_baremetal.c` + `litenpu_runner` (no OS) | [`demo/baremetal/build.sh`](baremetal/build.sh) & [`Makefile`](baremetal/Makefile) | Offline compile only: `.onnx` -> `.pkg.bin` / `model_payload.bin` (`--onnx`) | [baremetal/README.md](baremetal/README.md) |
| `demo/zynq_linux` | [`targets/zynq_litenpu_axi.py`](../targets/zynq_litenpu_axi.py) | Zynq-7000 / ZynqMP ARM PS (`S_AXI_HP` / `S_AXI_HPC` + `IRQ_F2P`) | Standalone AXI4 Verilog IP + `liblitenpu.a` (`npu://` via `npu_platform.c`, `uio://`, `mock://`) | [`demo/zynq_linux/build.sh`](zynq_linux/build.sh) | Cross-compile `driver/` & `adapters/` via `CROSS_CC=aarch64-linux-gnu-gcc` or `arm-linux-gnueabihf-gcc` | See [`demo/zynq_linux/build.sh`](zynq_linux/build.sh) & [`targets/zynq_litenpu_axi.py`](../targets/zynq_litenpu_axi.py) |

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
