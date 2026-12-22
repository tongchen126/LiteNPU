# LiteNPU Zynq / ZynqMP AXI Export Demo (`demo/zynq_linux`)

This directory keeps only the Zynq/ZynqMP AXI4 export build script. It does not
carry platform-local userspace C sources: all Linux userspace programs live under
[`demo/app_common/`](../app_common/):

- [`demo/app_common/post_host/post_host_main.c`](../app_common/post_host/post_host_main.c) —
  static/BIOS-style `demo_post` built by `build.sh` with
  [`demo/app_common/litenpu_demo_suite.c`](../app_common/litenpu_demo_suite.c) and
  [`demo/app_common/gen_demo_models.py`](../app_common/gen_demo_models.py).
- [`demo/app_common/demo_linux/demo_linux_main.c`](../app_common/demo_linux/demo_linux_main.c) —
  portable inference/performance app for a future Zynq Linux rootfs (for example
  built as `demo_zynq_linux`, matching RISC-V/PCIe platform output naming).
- [`demo/app_common/post_linux/post_linux_main.c`](../app_common/post_linux/post_linux_main.c) —
  dynamic `liblitenpu.so` POST for a future Zynq Linux rootfs.

See [`demo/README.md`](../README.md) for the shared program layout and
[`build.sh`](build.sh) for the current AXI export/POST build entry point.
