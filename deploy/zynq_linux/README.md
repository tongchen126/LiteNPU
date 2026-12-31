# LiteNPU Zynq / ZynqMP AXI Export Demo (`deploy/zynq_linux`)

This directory keeps only the Zynq/ZynqMP AXI4 export build script. It does not
carry platform-local userspace C sources: all Linux userspace programs live under
[`software/`](../../software/):

- [`software/post_host/post_host_main.c`](../../software/post_host/post_host_main.c) —
  static/BIOS-style `demo_post` built by `build.sh` with
  [`software/litenpu_demo_suite.c`](../../software/litenpu_demo_suite.c) and
  [`software/gen_demo_models.py`](../../software/gen_demo_models.py).
- [`software/demo_linux/demo_linux_main.c`](../../software/demo_linux/demo_linux_main.c) —
  portable inference/performance app for a future Zynq Linux rootfs (for example
  built as `litenpu_demo`, matching RISC-V/PCIe platform output naming).
- [`software/post_linux/post_linux_main.c`](../../software/post_linux/post_linux_main.c) —
  dynamic `liblitenpu.so` POST (`litenpu_post`) for a future Zynq Linux rootfs.
- [`software/monitor/litenpu_monitor_main.c`](../../software/monitor/litenpu_monitor_main.c) —
  live telemetry monitor (`litenpu_monitor`) for a future Zynq Linux rootfs.

See [`deploy/README.md`](../README.md) for the shared program layout and
[`build.sh`](build.sh) for the current AXI export/POST build entry point.
