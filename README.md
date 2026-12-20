# <img src="docs/icon.jpeg" width="100" height="100" alt="LiteNPU icon" align="absmiddle"> LiteNPU

**A configurable, quantized neural-network accelerator and deployment stack for LiteX FPGA systems.**

LiteNPU gives you a reusable Migen/LiteX tile engine, an ONNX model compiler, a C inference runtime, and ready-to-run integrations for bare-metal, RISC-V Linux, PCIe, and AXI-based designs.

Instead of re-synthesizing a new FPGA bitstream every time you tweak a model or retrain weights, you build the hardware once for a chosen tile size and feature set. From there, deploying a different network means compiling a new LiteNPU package image (standalone `.pkg.bin`, or package bytes embedded by a framework adapter) and loading it at runtime—with automatic CPU fallbacks for any supported graph ops left out of your bitstream.

**Where to start:**
- **Pick a demo for your setup:** [Pick your deployment style](#pick-your-deployment-style)
- **Bring LiteNPU up on your board:** [Porting to a new board](#porting-to-a-new-board)
- **Check supported models & verified ops:** [`docs/feature_compatibility_matrix.md`](docs/feature_compatibility_matrix.md)
- **Integrate LiteNPU into your existing FPGA design:** [`docs/api_fpga.md`](docs/api_fpga.md)
- **Call LiteNPU directly from Linux (if you prefer this rather than ONNX Runtime or ExecuTorch):** [`docs/api_software.md`](docs/api_software.md)

## Architecture

<img src="docs/arch.jpeg" alt="System architecture" width="800">

1. **Compile:** The compiler lowers a quantized ONNX graph into a package image containing the execution schedule, packed weights, I/O metadata, and required hardware capability mask. For the direct runtimes this is a standalone `.pkg.bin` (or an embedded byte array/payload in bare-metal firmware); for framework adapters, eligible subgraphs are compiled individually and the package bytes are embedded in the partitioned ONNX model or ExecuTorch `.pte`/blob.
2. **Package and deliver:** Standalone packages are loaded directly by the C runtime; partitioned ONNX models carry package bytes on `LiteNPUSubgraph` nodes for `liblitenpu_ort.so`; ExecuTorch delegate blobs carry `ETLT`-framed package bytes. Unsupported operators remain on the framework CPU path.
3. **Choose your runtime:** Run the **Bare-Metal** C99 runtime directly on the SoC (with optional RTL Wishbone feeder), use **Linux** (`liblitenpu` over `litenpu_npu.ko` on RISC-V Linux or PCIe host systems) with optional CPU fallback, run ONNX Runtime or ExecuTorch with the LiteNPU adapter, or develop locally without an FPGA using the test-only opt-in `mock://` backend (`LITENPU_ENABLE_MOCK_BACKEND=1`).
4. **Reuse one bitstream:** The LiteNPU tile engine streams tensors between DDR/AXI RAM (or the on-chip scratchpad) and its SIMD compute pipeline via `CommandRing`, with modular `--features` blocks synthesized only when needed.


## Why LiteNPU

- **Build the bitstream once, swap models in seconds.** The compiler packs the execution schedule, weights, IO metadata, and hardware capability requirements into a verified package image (`litenpu_pkg.bin` when written as a standalone file). Bare-metal/Linux runtimes load that package directly, while the ONNX Runtime and ExecuTorch adapters compile and embed a package per supported/delegated subgraph. When a package loads, the runtime checks it against the bitstream's recorded hardware capabilities so incompatible combinations fail fast.
- **Fits naturally into LiteX.** `add_litenpu(soc, ...)` wires the engine into your SoC over LiteDRAM NativePort, Wishbone, or AXI. Porting to a new board mostly comes down to a target script and memory/interrupt wiring.
- **Pay only for the logic you need.** Use `--features` to toggle pointwise, spatial 2D, transformer, and low-bit blocks, and tune tile dimensions, SIMD width, output lanes, scratchpad size, and clock frequency to fit your FPGA.
- **Works with real ML frameworks.** Compile quantized ONNX graphs with the standalone compiler, call the C library from bare-metal or Linux, or use the ONNX Runtime and ExecuTorch adapters to offload supported subgraphs while keeping the rest on the CPU.
- **Deploy anywhere—or test without a board.** Reference setups cover bare-metal soft-core SoCs, RISC-V Linux, PCIe-attached accelerators, and standalone AXI IP export, plus a test-only opt-in `mock://` backend (`LITENPU_ENABLE_MOCK_BACKEND=1`) for host-side development.
- **Bit-exact across the whole stack.** Results match bit-for-bit from the Python `GoldenTileEmulator` through the C runtime, RTL simulations, and real hardware.

> **Integer-only dataflow:** LiteNPU targets statically quantized ONNX graphs—specifically INT8/UINT8 (QDQ and QLinear) and W4A8 INT4/UINT4 weight patterns like `MatMulNBits`. The tile engine executes INT8/UINT8 activations with INT8 or packed INT4/UINT4 weights, not general FP32/FP16. `INT32` outputs are supported for selected ops, and framework adapters handle any boundary quantization/conversion based on the package metadata. Check the [feature compatibility matrix](docs/feature_compatibility_matrix.md) and test your exact ONNX export early.

## Pick your deployment style

Each demo includes a `build.sh` that runs the full flow—bitstream, model package, and boot artifacts—for one target architecture:

| Scenario | Demo | Best when... | What's inside |
|---|---|---|---|
| **Bare-metal FPGA SoC** | [`demo/baremetal`](demo/baremetal/README.md) | Your FPGA logic (camera/ISP/DMA) feeds the NPU directly with no host OS in the loop. | `FPGAImageBatchFeeder` streams frames into DDR, rings `NPUBatchBridgeCSR` (`npu_bridge`), and checks results via an RTL rolling checksum. Firmware runs a 0-ULP POST across all cores and services the doorbell with D-cache sync. |
| **RISC-V Linux on FPGA** | [`demo/riscv_linux`](demo/riscv_linux/README.md) | Linux runs on the FPGA's RISC-V soft core and userspace apps call the NPU. | VexRiscv-SMP booting Linux 6.6 via OpenSBI, `liteuart`/PLIC, device tree with a `litex,npu` node and a `no-map` DMA pool, `litenpu_npu.ko`, plus `liblitenpu.so` and a boot POST in rootfs. |
| **Linux host over PCIe** | [`demo/pcie_linux`](demo/pcie_linux/README.md) | A host x86/ARM machine drives the FPGA board over PCIe. | LitePCIe DMA + MSI with `VRAMDMABridge` to LiteDRAM NativePort, a cacheless boot ROM (`0x4c4e5052` handshake), and a host driver mapping the 64 KiB BAR0 window, device BOs, and NPU character-device nodes. |
| **Zynq w/o PL RAM(TBD)** | [`demo/zynq_linux/build.sh`](demo/zynq_linux/build.sh) | TBD | TBD |
| **No FPGA yet** | [`bench/`](bench/README.md) | You're developing software or checking accuracy on your host machine. | The retained emulator backend runs v6 packages locally against the clean-room golden emulator/roofline; the C `mock://` backend (`LITENPU_ENABLE_MOCK_BACKEND=1`) is opt-in for host C/loader/mock-ring tests and exercises the production C runtime/runner/context paths (sync/async/batch, bounded kernel-batch group submission in Phase 7). |

See [`demo/README.md`](demo/README.md) for a map of drivers, HALs, and framework adapters, [`docs/deployment_workflow.md`](docs/deployment_workflow.md) for flags like `--no-compile-gateware` and `--uart-name`, and [`targets/README.md`](targets/README.md) (or `python3 "$TARGET" --help`) for board-specific clock, memory, and UART options.

## Getting started

### 1. System packages (Debian/Ubuntu)

LiteNPU needs Python 3.10+, RISC-V GCC (for BIOS/firmware), `dtc` (for Linux device trees), and standard build tools. For FPGA bitstreams, you'll also need your vendor toolchain (e.g. Vivado) on `PATH` or configured via `env.sh`.

```sh
sudo apt-get update
sudo apt-get install -y \
  build-essential git python3-venv python3-dev pkg-config \
  libssl-dev libffi-dev libreadline-dev libgmp-dev libmpfr-dev libmpc-dev \
  zlib1g-dev libelf-dev libncurses-dev device-tree-compiler bison flex bc \
  cpio rsync unzip curl wget xz-utils \
  gcc-riscv64-unknown-elf gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
  qemu-user-static
```

*(On other distros, install the equivalent packages. `qemu-user-static` is handy for running RISC-V userspace binaries on your host.)*

### 2. Clone and set up a Python venv

Modern Debian/Ubuntu block global `pip install` (PEP 668), so use a virtual environment:

```sh
git clone https://github.com/tongchen126/LiteNPU.git
cd LiteNPU
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
source env.sh
```

### 3. Install the LiteX ecosystem and LiteNPU

FPGA targets rely on packages (`litedsp`, `pythondata-cpu-vexriscv-smp`, and newer `litex-boards` platforms) that aren't all up to date on PyPI. Clone and install the LiteX ecosystem in editable mode **before** installing LiteNPU so `pip` doesn't pull stale PyPI wheels:

```sh
mkdir -p litex_source
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litex.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litedram.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litepcie.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/liteeth.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/liteiclink.git
git -C litex_source clone --depth 1 https://github.com/litex-hub/litespi.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litesdcard.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litescope.git
git -C litex_source clone --depth 1 https://github.com/enjoy-digital/litedsp.git
git -C litex_source clone --depth 1 https://github.com/litex-hub/litex-boards.git
git -C litex_source clone --depth 1 --recursive https://github.com/litex-hub/pythondata-cpu-vexriscv.git
git -C litex_source clone --depth 1 --recursive https://github.com/litex-hub/pythondata-cpu-vexriscv-smp.git
git -C litex_source clone --depth 1 --recursive https://github.com/litex-hub/pythondata-software-picolibc.git
git -C litex_source clone --depth 1 https://github.com/litex-hub/pythondata-software-compiler_rt.git

python3 -m pip install "migen==0.10.0" \
  pyyaml pyelftools requests packaging pyserial
for pkg in litex litedram litepcie liteeth liteiclink litespi litesdcard litescope litedsp litex-boards; do
  python3 -m pip install -e "litex_source/${pkg}"
done
python3 -m pip install -e .
for pkg in pythondata-cpu-vexriscv pythondata-cpu-vexriscv-smp \
           pythondata-software-picolibc pythondata-software-compiler_rt; do
  python3 -m pip install -e "litex_source/${pkg}"
done
python3 -m pip install meson ninja
```

> **A few quick notes:**
> - `migen==0.10.0` is the known-good pin for this tree.
> - Keep `--recursive` on the `pythondata-*` clones so `picolibc` and VexRiscv submodules are populated.
> - If your board platform lives outside `litex-boards`, install it the same way and check the note in [`targets/README.md`](targets/README.md).
> - Keep generated models, logs, and bitstreams under `build/` (or set `LITENPU_BUILD_DIR`) to keep the repo clean.

### 4. Run a demo

Once the environment is ready, jump into whichever [`demo/`](demo/README.md) matches your setup (`demo/baremetal`, `demo/riscv_linux`, `demo/pcie_linux`, or `demo/zynq_linux`) and run its `build.sh`.

## Hardware features & model compatibility

`--features` is baked into the bitstream at synthesis time. Every build includes `CORE_BASE` (the INT8 output-stationary GEMM/Conv array, INT32 accumulator, requantize/activation epilogue, and `CommandRing`), and you can mix in four optional blocks:

- `POINTWISE` (`0x01`): 256-byte LUT activations, elementwise Add/Mul, 2D copy/slice/pad/resize/gather
- `SPATIAL2D` (`0x02`): sliding-window and depthwise Conv, pooling
- `TRANSFORMER` (`0x04`): transpose, dynamic BMM, LayerNorm/RMSNorm, row Softmax
- `LOWBIT` (`0x08`): INT4/UINT4 unpack with per-channel or group scales

Common presets compose these bits—`CNN` (`0x03`, default), `SEQ_TF` (`0x05`), `VIT` (`0x07`), `CNN+LOWBIT` (`0x0B`), `FULL` (`0x0F`)—and expressions like `CNN+LOWBIT` or `FULL-TRANSFORMER` work too.

If you try to load a package that needs a block your bitstream doesn't have, the runtime rejects it cleanly with `LITENPU_ERR_HW_CAPS_MISMATCH` rather than silently misbehaving.

- Want to know which feature mask a model needs and which models are verified bit-exact? See [`docs/feature_compatibility_matrix.md`](docs/feature_compatibility_matrix.md).
- Want exact ONNX operator mappings and shape limits? See [`docs/operator_support.md`](docs/operator_support.md).

Keep in mind that model family tables are a guide, not a blanket guarantee for every checkpoint—things like bilinear resize, dynamic shapes, or out-of-range window sizes may need graph tweaks or CPU fallbacks. Always check your specific `.onnx` file against `compiler/onnx_frontend/` and inspect the compiler's per-layer flags.

## Resource usage & tile efficiency (XC7K70T example)

On a full-SoC XC7K70T build at 100 MHz (`16×16×16` tile, `SIMD_K=8`, `LANES_N=8`), resource usage scales from roughly **13.3k–35.1k Slice LUTs** (32.5–85.5%) and **116–227 DSP48E1s** (48.3–94.6%) as you go from `CORE_BASE` to `FULL` (including CPU, DDR controller/PHY, and SoC glue).

A useful rule of thumb when profiling: **tile efficiency** matters a lot. For a single GEMM layer, useful work vs. padded MAC slots is roughly:

`(M×N×K) / (ceil(M/TM)·TM × ceil(N/TN)·TN × ceil(K/TK)·TK)`

For example, a `13×10×11` GEMM on a `16×16×16` tile only hits ~35% tile efficiency before memory or dispatch even enter the picture, whereas aligned batches get close to 100%. At 100 MHz, the reference array peaks at **12.8 GOPS (INT8)** and **25.6 GOPS (W4A8)**, with measured silicon reaching **85–91% (W8A8)** and **54–56% (W4A8)** of array peak.

Full per-preset tables, GOPS conventions (1 MAC = 2 ops), and throughput/FPS models live in [`docs/api_fpga.md`](docs/api_fpga.md#8-reference-resource--throughput) and [`docs/performance_estimation.md`](docs/performance_estimation.md).

## Integration APIs

- **SoC integration:** `litenpu.soc.add_litenpu(soc, ...)` attaches the engine to a LiteX SoC and returns `LiteNPUCore` (`mode="auto"` picks AXI, LiteDRAM NativePort, or Wishbone). Details on CSRs, `CommandRing`, clock domains, and `csr.csv` constants are in [`docs/api_fpga.md`](docs/api_fpga.md) and [`soc/README.md`](soc/README.md).
- **Linux C runtime:** Building the driver produces `liblitenpu.so` and `liblitenpu.a` behind [`driver/include/litenpu.h`](driver/include/litenpu.h). The flow is straightforward: open a device URI (`npu://`, with `baremetal://` for freestanding firmware, and test-only opt-in `mock://` builds enabled with `LITENPU_ENABLE_MOCK_BACKEND=1`), load a v6 `.pkg.bin`, query model/IO metadata, create a session or execution context, bind tensor views or BOs, run (sync, async, or batched), and destroy. Current Phase 7 working tree: production load uses loader Option A full-config template validation (structural-only validation selected by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`), execution runs through the serial execution-plan executor with direct-IO zero-copy/cached kernel graph handles and W=4 kernel batch group submission (warm heap/BO alloc 0), and `-9 LITENPU_ERR_UNSUPPORTED_OP` is reserved for genuine capability/contract gates. Full API docs and recipes are in [`docs/api_software.md`](docs/api_software.md) and [`driver/README.md`](driver/README.md).

## Porting to a new board

Board-specific SoCs live in [`targets/`](targets/README.md). To bring up a new board, copy the closest reference target (`xc7k70t_*` or `rk_xcku5p_*`) for your deployment style:

- **Bare-metal (`targets/<board>_litenpu_baremetal.py`):** Initialize your LiteX platform, clocks, UART, and DDR/SDRAM, then call `add_litenpu(self, mode="auto", ...)` (preferring `LiteDRAMNativePort` for tensor DMA). Export board metadata with `add_litenpu_jtag_cable()` and (if using XADC/SYSMON) `add_litenpu_sysmon_constants()`.
- **RISC-V Linux (`targets/<board>_litenpu_riscv_linux.py`):** Start from a Linux-capable `VexRiscv-SMP` SoC with PLIC interrupts, LiteUART, and DDR, attach LiteNPU with completion IRQ enabled, and export `soc.json` for device-tree generation (a single combined `litex,npu` node plus `no-map` DMA pool).
- **PCIe (`targets/<board>_litenpu_pcie.py`):** Use `csr_map = litenpu_pcie_csr_map(...)` so BAR0 offsets match `driver/kernel/bus/npu_pci.c`, connect `VRAMDMABridge` to LiteDRAM NativePort, and ensure your PHY's PCIe Device ID is listed in `npu_pci_ids[]`.

Validate your new target against the repository contract (elaborates with `--no-compile`, no Vivado required):

```sh
python3 -m unittest test.test_targets_contract -v
```

See [`targets/README.md`](targets/README.md#adding-a-new-board) for the full board-porting checklist.

## Repository layout

| Directory | What's in it |
|---|---|
| `compiler/` | ONNX frontend, graph IR, feature-aware lowering, package writer, emulator, and CLI. |
| [`core/`](core/README.md) | Migen/LiteX tile datapath, optional compute engines, `CommandRing`, and CSRs. |
| `frontend/` | Strided `TensorDMA` interfaces and bus adapters. |
| [`soc/`](soc/README.md) | LiteX integration helper, accelerator wrapper, and PCIe memory/interrupt bridges. |
| [`targets/`](targets/README.md) | Board-specific LiteX SoC scripts, AXI export, and porting guide. |
| `software/` | Retained production ABI/HAL headers (`get_include_dir()`) and PCIe boot ROM (`get_boot_rom_dir()`). |
| [`driver/`](driver/README.md) | Public C library, Linux backends, kernel module, diagnostics, and build files. |
| `adapters/` | ONNX Runtime custom-op/partitioning and ExecuTorch AOT/runtime integrations. |
| `demo/` | End-to-end bare-metal, RISC-V Linux, PCIe Linux, and AXI examples. |
| `deploy/` | Hardware artifact collection, model bundling, UART transport, and PCIe reload helper. |
| `bench/` | Workloads, cross-backend runners, hardware tests, and profiler. |
| `test/` | Unit/regression tests, v6 multi-tier (`ir`/`emulator`/`mockplan`) verification harness, golden corpus, model matrix, and C ABI/loader probes. |
| `docs/` | User guides: FPGA/software APIs, deployment workflow, compatibility matrices, and performance modeling. |

## Verification & benchmarking

> **Current Phase 7 working-tree status (independently verified PASS — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md` and split reports under `build/refactor/verify/P7/static/`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md` and split reports under `build/refactor/verify/P7/sim/`: 169 fresh test-runs (51 contract + 64 kernel-uapi + 32 runtime-cache + 22 baremetal-queue), 0 failures/errors/executed skips, 4 reused-with-hash suites in `.contract`; host-only verification — no board/hardware test performed in Phase 7 verification, ORCH post-P7 hardware test pending/separate, board timing/verification remains Phase 8 `V-HW-FINAL`; no Phase 7 commit hash claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 5 is committed at `0e4b5da` and independently verified PASS (`V-STATIC-P5`/`V-SIM-P5` reports under `build/refactor/verify/P5/`); Phase 6 was independently verified PASS at its exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`; `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips). The package format remains v6-only (`LITENPU_PKG_ABI_VERSION=6`; v4/v5/unknown reject `LITENPU_ERR_BAD_ABI`), hardware ABI remains v3, and kernel UAPI is v3. Phase 7 implementation present in the tree adds generator structural invariants/dynamic capability features (`align_semantics: metadata_only`; hardcoded `_HWD_FEATURE_NAMES` removed; templates/golden unchanged), loader Option A context/full-config validation, compiler emitter `check_config` self-check (`EMITTED_DESCRIPTOR_CONTRACT`), read-only boot-ROM contract parity, kernel table-driven generated full-config validator with legacy lint exemption removed (`_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty; 107-case/307-row Python/C/kernel/mock parity matrix), UAPI ABI v3 graph-create v2 address-free TILE/OP_SET_BASE/OP_NOP_FENCE structural-reloc binding, `NPU_BATCH_SPREAD` removed/reserved-rejected (`-EOPNOTSUPP`) with `GROUP_WAIT` mapped to `NPU_BATCH_GROUP_FENCE`, kernel graph handle cache/lifecycle, MF-22 kernel queue range sync/IRQ + W=4 runtime batch group submission (one `submit_batch_ext`/one group wait per chunk, workspace root grow keeps 3 roots, warm heap/BO alloc 0, 5-item 4+1 chunks, bounded staged cold allocations 3 calls/1280 B), MF-23 backend scratch reuse (warm alloc 0)/hash BO lookup/zero-size BO_SYNC skip/runtime rollback, MF-24 baremetal range-aware cache with full-flush fallback on current LiteX VexRiscv, and MF-25 demo/baremetal fixes. Measured host/mock §5.7 targets: pure 3-run 13 ioctl-class (baseline 15), hybrid 39 (baseline 45), 3-item batch cold core 9 / warm 8; real-backend cold total 19 discloses one-time workspace grow (+10 ioctls, 3 mmap; warm <=9) and cold also shows one-time backend heap allocations (`backend_heap_alloc=6`: pre-P7.S1 historical 5 `graph_create` temp arrays + 1 batch scratch (P7.S1 removed graph-create temp arrays); warm 0); 3 shared model BOs (delta 0), 3 workspace roots/context, 0 leaks, explicit-range BO_SYNC (0 full-BO/zero-size sentinel). The tree has **116 root `test/test_*.py` files** including 13 Phase 7 host-only suites, 11 later performance/hardening suites, and 2 Phase 2 validator/loader suites; `test/test_v4_mf01_runner_baking.py` has a minimal test-only correction for direct-BO binding-setup `OP_SET_BASE` mock cycles (0-ULP/stats assertions preserved; fresh PASS in `V-SIM-P7` runtime-cache, superseding the earlier W6 log). Split-verification evidence registry: `build/refactor/P7/EVIDENCE_REGISTRY.md`. Board timing/verification remains Phase 8 `V-HW-FINAL`; no board/hardware test was performed in Phase 7 verification (ORCH post-P7 hardware test pending/separate); per user directive `doc/` was left untouched/excluded from this docs pass.

The easiest way to isolate bugs is to step through the stack in order: Python compiler/emulator → native C runtime/mock CommandRing minimal probe → production C runtime (`mock://` opt-in via `LITENPU_ENABLE_MOCK_BACKEND=1`) → Migen sim → Vivado `xsim` → FPGA board.

```sh
# Offline Python unit + simulation suite
python3 -m unittest discover -s test -v
```

For multi-tier 0-ULP checks across configurations, use `test/verify_harness.py` (see [`test/README.md`](test/README.md)). For hardware runs and bottleneck analysis, use `bench/run_hw_test.py` and `bench/analyze_bottlenecks.py`.

Ownership/complexity static gates (P5.S2–P5.S4 / P6.S1 / P6.S2 / P6.S3 / P6.S4 / P7.S1 / P7.S2 / P7.S3): `tools/check_layers.py` enforces `OWNERSHIP_RULES` (`ownership_private_field_access`, `ownership_include_direction`, `session_shell_ownership`, `single_error_diag_owner_failures`, `runtime_probe_direct_field_access`, `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, `graph_handle_owner_violation`; never baselined) and `tools/ownership_metrics.py --stage P5.S2`/`P5.S3`/`P5.S4`/`P5`/`P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6`/`P7.S1`/`P7.S2`/`P7.S3`/`P7` emits the deterministic stage JSON gate (`--stage P5.S4`/`P5` activates `single_error_diag_owner_failures=0`, `last_error_storage_declarations==1`, `call_chain_max_hops<=3` (baseline `call_chain_hop_baseline=3`), `direct_bypass_calls=0`, complete representative chains, plus the P5.S2/P5.S3 metrics; `--stage P5.S2` two metrics and `--stage P5.S3` `session_shell_violations=0` remain unchanged; `--stage P6.S1 --out build/refactor/swstack2/P6/S1/static/ownership_metrics.json` keeps those P5 metrics active and adds runner split include-direction/restricted-header edges; `--stage P6.S2 --out build/refactor/swstack2/P6/S2/static/ownership_metrics.json` keeps the same active metric keys/thresholds while activating `runtime`/`runner`/`executor`/`liveness`/`layout`/`plan_cache`/`bo`/`backend`/`cmd_builder`/`cpu_fallback`/`diag_*` owner-group field thresholds (P5-active `entry`/`core`/`model_api` remain active; P7.S2 activates scheduler/kernel_core/kernel_bus groups and clears the former scheduler `pending_legacy`) and reporting informational `metrics.runtime_caller_allocated_contract_failures`; `--stage P6.S3 --out build/refactor/swstack2/P6/S3/static/ownership_metrics.json` adds active `runtime_probe_direct_field_accesses=0`, verifying every embedded-C test/profiling probe uses the runtime accessors/mutators instead of direct workspace/model/sync field access while full-type stack/static allocation and `wcfg.sync_state` remain allowed; `--stage P6.S4 --out build/refactor/swstack2/P6/S4/static/ownership_metrics.json` and `--stage P6` enforce the same 9-key P6 set including the representative call-chain audit (`max_public_to_leaf_hops<=3`, `direct_bypass_calls=0`, all 12 representative `call_chains[].complete=true`, no representative `unresolved_calls`; representative-chain unresolved symbols fail `call_chain_incomplete:<entry>` while auxiliary unknown symbols remain informational); representative public `litenpu_context_*`/`litenpu_session_*` entries resolve through Tier1 core into Tier2 runner/executor/scheduler/runtime helpers and a Tier3 `backend_ops`/backend leaf, header-defined helpers/calls in conditions/indirect function pointers are handled without spurious unresolved entries, no unallowlisted forwarding-only wrapper is present on representative chains (`ownership_forwarding_only_wrapper_findings()`), and kernel graph-handle ownership is unified in the runner (`litenpu_runner_kernel_graph_bind_request`/`commit_prepared`/`invalidate_active`; core/entry never dereference `prepared_graph`/`kernel_graph_handle` directly)). P5.S4 checks the single per-core `last_error[]` owner in `litenpu_exec_error_internal.h` (`struct litenpu_exec_error_state`, which also holds internal `ctx_last_error[]`/`err_spin`; no global/static/by-value owner state or non-core pointer fields), no public `litenpu_load_diag_t` state fields/copies, runtime `rt_model.load_diag`/`rt_workspace.diag` internal owner fields with const getters, and the single pure converter `litenpu_exec_error_load_diag_convert` in `litenpu_exec_error.c`; session shell exact allowlist/field whitelist/macro/loop/direct-call/LOC/context-storage checks remain active. P6.S1 splits the single `runner` owner group into `litenpu_runner.c` (lifecycle/init/destroy, host/device helpers, introspection), `litenpu_runner_io.c` (IO/prepack/cache/direct-IO/pinning/copies plus hot IO stats/workspace-sync helpers), `litenpu_runner_templates.c` (templates/reloc/baking), `litenpu_runner_kg.c` (kernel graph cache/CRC/bindings), `litenpu_runner_async.c` (synchronous/async/batch execution orchestration, scratch layout/async slots/batch, hot execution helpers/flag validation), and retained `litenpu_runner_rows.c`; declaration-only `litenpu_runner_internal.h` is allowed for runner modules plus existing core callers `litenpu_exec_{core,io,async}.c`, and owner-only declaration-only type-layout `litenpu_runner_private.h` allows named layout types via an explicit `allowed_headers` edge to `internal.h` while rejecting function bodies/static inline/mutable globals; all runner `.c`/`.h` plus prefix `litenpu_runner_` are in kernel forbidden basename/prefix sets. P6.S2 activates runner/runtime private-field thresholds and documents the caller-allocated runtime contract: `litenpu_rt_sync_state_t`/`litenpu_rt_model_t`/`litenpu_rt_workspace_t` remain complete types in shared internal `litenpu_runtime.h` (caller stack/static allocation, `litenpu_rt_workspace_cfg_t::sync_state` pointer API, zero heap/static pool/RV32 unchanged; no opaque creation API) with narrow accessor/mutator declarations/definitions in `litenpu_runtime.h`/`litenpu_runtime.c` (`runtime_caller_allocated` manifest, 88 required accessors/mutators, accessor-backed readonly views vs owner-private mutable fields); non-owner direct field access (direct/alias/cast/chain/accessor-return) is rejected by the module-level binder while `litenpu_runtime.h` stays include-allowed. Runner scratch layout has a single offset/capacity definition (`litenpu_runner_scratch_layout_calc()` plus compile-time worst-case/static-scratch budget assertions), kernel batch state has a dedicated explicit `batch_state` substructure with independent lifecycle (not an implicit `kg_cache` tail), and static-profile capacity behavior is explicit/tested. P6.S3 completes the runtime/workspace/model/sync test-probe migration to narrow accessors (the full `litenpu_rt_*_t` definitions remain for stack/static allocation and `wcfg.sync_state`; `runtime_probe_direct_field_access` scans embedded C harness strings in `test/test_*.py`/`test/profiling/**/*.py`, exempting only the guard fixture `test/test_ownership_rules.py`). P6.S4 completed the forwarding-wrapper/call-chain convergence and final call-chain audit (`--stage P6.S4`/`--stage P6`); `tools/check_layers.py` exposes `ownership_forwarding_only_wrapper_findings()` with the `call_chain_forwarding_wrapper_allowlist` manifest for the existing same-tier adapter wrappers. **P7.S1 shared reloc/binding authority:** the freestanding `driver/common/litenpu_reloc_binding.c` + `driver/include/internal/litenpu_reloc_binding.h` helper (kernel shared subset via `driver/sources.mk` `LITENPU_DRIVER_KERNEL_SHARED_SRCS`, `check_layers.py` owner group `reloc_binding`/shared-header/known-source registration and manifest `reloc_binding_helper`) is the single relocation/binding semantic implementation for width32 TILE fields/field-space mapping, width64 `OP_SET_BASE` resolution/payload-zero checks, value/bias/template patching, bounds/span/address-fit checks, table validation, and per-space READ/WRITE/NO_SYNC derivation. `npu_graph.c` still independently validates every user descriptor/reloc and derives `space_access_flags`; `npu_queue.c` derives binding sync flags from validated descriptor access; `backend_npu_dev.c` forwards raw canonical UAPI relocs plus BO handle/offset only (no runtime->v2 translation or flag synthesis); validator, loader, runtime, scheduler, baremetal, and mock share the same helper; Kernel-mode plan graph production (`litenpu_executor.c` graph builder + runner-owned canonical reloc scratch in `litenpu_runner_kg.c`, bounded `template_count * 24 B` for kernel-ops width64 plans) populates canonical raw width64 UAPI relocations for every `OP_SET_BASE` descriptor with plan `ABS_BASE`/`BASE_PLUS_OFFSET` kind/delta preserved and strips the template address payload to address-free zero before graph-key CRC computation (stable warm cached handles for non-cacheable caller static descriptor buffers); runtime-relocated width32 TILE fields are not re-emitted (no double translation), base-reg/no-reloc plans carry zero relocations, and legacy scheduler `graph->relocs` is still rejected by the kernel backend. Exact-capacity caller `static_desc_buf` (`static_desc_cap == desc_need`) allocates a dedicated bounded create-time host reloc scratch for kernel width64 plans (create-time host bytes + `template_count * 24 B`, warm allocation 0, caller buffer never overflowed); `litenpu_cmd_graph_reset` clears both `uapi_relocs` and `num_uapi_relocs`. UAPI/v6 schema/descriptor/reloc bytes/RTL are unchanged. P7.S1 adds no new ownership metric keys (`--stage P7.S1` keeps the 9-key P6 active set, rc=0, `threshold_failures=[]`; P7.S2 activates scheduler/kernel_core/kernel_bus field/include rules with `pending_legacy=[]` while keeping the same active set/thresholds; P7.S3 activates `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` (12-key P7.S3/P7 active set) and P8.S4/P8/P10 fail closed), and P7.S1 contract/static-authority/kernel-parity tests extend existing root suites (116 root `test/test_*.py` files unchanged). Current tree counts: 38 `driver/common/*.c` modules; literal stride/STRIDED/PAD64 grep informational 23/38; profiling source-pattern audit 27 patterns across 9 files; `tools/architecture_baseline.json` 24 entries and `check_layers.py` PASS findings=100 baselined=100 non_baselined=0; 116 root `test/test_*.py` files. Synthetic positive/negative coverage lives in `test/test_ownership_rules.py`.

**P7.S2 kernel/userspace scheduler boundary:** `driver/kernel/core/npu_queue.c` no longer includes `litenpu_internal.h` or dereferences userspace scheduler/device state (`ldev->cores`/`deferred_queue`/`job_slots`/`reserved`/`retired_*`); kernel core uses the narrow scheduler lifecycle APIs (`litenpu_sched_default_timeout_ms`, `litenpu_sched_watchdog_poll`, `litenpu_sched_release_begin`/`release_fence_locked`/`release_finish`) plus `litenpu_get_core_caps`/`litenpu_get_num_cores`. Kernel-shared build inputs are explicit in `driver/sources.mk`: `LITENPU_DRIVER_KERNEL_SHARED_SRCS` (bo, reloc_binding, scheduler, scheduler_wait), `LITENPU_DRIVER_KERNEL_SHARED_HDRS` (`litenpu_internal.h`), and `LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS` (19 explicit internal headers staged by `driver/kernel/Makefile`; no wildcard); `check_layers.py` `kernel_shared` manifest validates those lists, kernel core/bus direct includes use an explicit allowed-header list (forbidding `litenpu_internal.h`, scheduler-private, runner/session/context/exec/model headers), and `litenpu_scheduler_internal.h` is restricted to scheduler owner files. The ownership manifest registers kernel-restricted scheduler/device/core-state/deferred/job-slot and session/context handle fields with pointer edges (`npu_dev.ldev -> litenpu_device_t`) and activates `scheduler`/`kernel_core`/`kernel_bus` at P7.S2; `tools/architecture_baseline.json` is narrowed to 24 entries (legacy `kernel_core_userspace_include` exception removed; `check_layers.py` PASS findings=100 baselined=100 non_baselined=0). `tools/ownership_metrics.py --stage P7.S2` keeps the fixed 9-key P6 active metric set/thresholds unchanged, enforces kernel/scheduler private-field/include zero via the activated groups, and reports `pending_legacy=[]` (scheduler-owned pending cleared); `--stage P7.S1`/`--stage P7.S2` active semantics are unchanged (9-key set; P7 metrics populated informationally); P7.S3/P7 activate the 12-key set with `prepared_graph_cross_layer_ptrs=0`/`session_executor_direct_kops=0`/`graph_handle_owner_violations=0` and `pending_legacy=[]`. **P7.S3 kernel batch/fence/graph-handle single-owner boundary:** scheduler thin APIs `litenpu_sched_is_kernel_backend`, `litenpu_sched_kernel_batch_supported`, `litenpu_sched_submit_batch_ext`, and `litenpu_sched_wait_fence_ext` carry kernel batch/fence delegation (alongside `litenpu_sched_ensure_kernel_graph`/`litenpu_sched_kernel_graph_release`/`litenpu_sched_kernel_graph_release_handle`); `litenpu_exec_core.c` batch orchestration and `litenpu_session.c`/`litenpu_executor.c` contain no direct `litenpu_kernel_backend_ops_t`/`kops` references and no `prepared_graph`/`prepared_bindings`/`kernel_graph_handle` internal pointer use. The runner kg cache is the single graph-handle owner: `litenpu_kernel_graph_key_t`/`litenpu_kernel_graph_entry_t`/`kg_cache` live only in runner-owned `litenpu_runner.h`/`litenpu_runner_private.h`/`litenpu_runner*.c`; `litenpu_runner_kernel_graph_cache_prepare`/`litenpu_runner_kernel_graph_cache_commit`/`litenpu_runner_kernel_graph_cache_release_uncached` plus `bind_request`/`commit_prepared`/`invalidate_active` centralize cache/commit/invalidate/release (stateless executor uses `litenpu_runner_t *graph_cache_owner`, `litenpu_exec_build_hw_graph_cached` takes no caller handle, and `litenpu_runner_async_t` request fields remain runner-owned internal/test boundary only). `driver/backends/backend_npu_dev.c` dropped the residual `litenpu_runner.h` include and `driver/backends/linux_file_io.c` uses public `litenpu.h` instead of `litenpu_session.h`; backend include-direction rules are active at P7.S3 with baseline still 24 entries (`check_layers.py` PASS findings=100 baselined=100 non_baselined=0). `check_layers.py` registers rules `prepared_graph_cross_layer_ptr`, `session_executor_direct_kops`, and `graph_handle_owner_violation` in `OWNERSHIP_RULES`/`RULE_NAMES` (never baselined) plus manifest `kernel_graph_boundary` (activation P7.S3, owner runner); `tools/ownership_metrics.py --stage P7.S3`/`--stage P7` activates the 12-key metric set (9 P6 keys + `prepared_graph_cross_layer_ptrs=0`, `session_executor_direct_kops=0`, `graph_handle_owner_violations=0`, real scanner counts, no `null`), P7.S1/P7.S2 keep the 9-key active set with P7 counts populated informationally, and P8.S4/P8/P10 remain fail-closed for their unimplemented validator/operator/mirror scanners (`pending_legacy=[]`, 12/12 representative chains complete, `call_chain_max_hops<=3`, `direct_bypass_calls=0`). `test/test_ownership_rules.py` adds P7.S3 activation/manifest/scanner positive-negative/CLI-rc1-JSON tests, `test_architecture_boundaries.py` updates the exact `RULE_NAMES` set, and `test_p3a_boundary_rules.py` adds baseline-disjoint synthetic rule triggers. **P8 handoff:** Phase 8 (compiler-runtime contract de-mirroring: shared descriptor layout helper, generated op/wire constants, validator ownership submodule split, `spec/ops.json` operator metadata registry) is next; P8/P10 metrics stay fail-closed until their scanners land. P7.S3 changes no RTL/UAPI/v6 schema/descriptor/plan bytes. Current counts: 38 `driver/common/*.c` modules; literal stride/STRIDED/PAD64 grep informational 23/38; profiling source-pattern audit 27 patterns across 9 files; `tools/architecture_baseline.json` 24 entries; `check_layers.py` PASS findings=100 baselined=100 non_baselined=0; 116 root `test/test_*.py` files.

When evaluating a model, check both **correctness** (including CPU fallback counts—a passing run with fallbacks doesn't mean every layer ran in hardware) and **end-to-end performance** (tile utilization, DMA stalls, cache sync, and actual synthesized area/timing). When reporting GOPS, always note the workload shape and whether the number is padded, logical, tile-only, or end-to-end.

## Contributing & conventions

- **Keep board code out of core layers:** Board wiring and clocks belong in `targets/` and platforms. Compiler, driver, runtime, bundler, and benchmark code should only consume build metadata (`csr.csv` / manifests).
- **Versioning:** `setup.py` is currently at package version `0.2.0`, `common.py` defines hardware ABI v3, the kernel UAPI is ABI v3 (graph-create v2/v1 structures versioned; `NPU_BATCH_SPREAD` removed/reserved-rejected, only `NPU_BATCH_GROUP_FENCE` in `NPU_BATCH_FLAG_MASK`), and the package format uses package ABI v6 only (`LITENPU_PKG_ABI_VERSION=6`: 128-byte `lp_pkg_v6_header_t`, versioned section directory, single `ExecutionPlan`, LCP2 `CONSTANTS` with `V6IoRecord`/`OpRecord`; v4/v5/unknown versions are rejected with `LITENPU_ERR_BAD_ABI`; no `PackageHeader`/v5 trailer). Keep Python, C, kernel, and RTL in sync when touching ABIs.
- **Keep the tree clean:** Put all generated `.onnx`, `.bin`, logs, and bitstreams under `build/`.
- **PRs and issues:** Please include your target, `--features` mask, tile geometry, toolchain version, whether fallback was enabled, and synthesis/timing results for hardware changes.

## Related projects

- [LiteX](https://github.com/enjoy-digital/litex) & [LiteX-Boards](https://github.com/litex-hub/litex-boards) — the SoC builder, interconnect, and board platforms underneath LiteNPU.
- [FINN](https://github.com/Xilinx/finn) — an open FPGA inference project focused on network-customized streaming dataflow; LiteNPU takes the opposite "fixed reusable tile + runtime model package" approach.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) & [ExecuTorch](https://github.com/pytorch/executorch) — supported framework integration points.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `error: externally-managed-environment` | PEP 668 system Python | Create and activate a `.venv` as shown in Getting Started. |
| Missing `pythondata_cpu_*` / libc data during BIOS build | Missing package or uninitialized git submodule | Install the package or run `git submodule update --init --recursive`. |
| `meson: command not found` / `ninja: command not found` | BIOS build tools missing | `python3 -m pip install meson ninja` |
| `dtc: command not found` | Device-tree compiler missing | `sudo apt-get install device-tree-compiler` |
| `riscv64-unknown-elf-gcc: command not found` | RISC-V toolchain missing | Install `gcc-riscv64-unknown-elf` (and `gcc-riscv64-linux-gnu` for Linux userspace). |
| UART not found / no console output | Host opened a UART the SoC doesn't expose | Check your target's exposed UART, pass `--uart-name` where supported, and match the host serial device. |

## License

BSD 2-Clause. See [`LICENSE`](LICENSE).
